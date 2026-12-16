//! Exact 3D Euclidean Distance Transform (SES Connolly / SAS / vdW) molecular surface generator,
//! Shrake-Rupley SASA analyzer, watertight Surface Nets mesher, and binary `MeshChunk` encoder.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::time::Instant;

use kite_proto::{
    encode_mesh_chunk_frame, MolecularSurfaceRequest, SurfaceCarveMode, SurfaceMode,
    SurfaceSasaMetrics, SurfaceScope,
};

use crate::{analysis, CoreError, ParsedAtom, ParsedComplex, StudioCore};

const INF_DIST2: f32 = 1.0e9;
const SHRAKE_RUPLEY_POINTS: usize = 92;
const SPATIAL_CELL_ANGSTROM: f32 = 6.0;

/// Returns Bondi/Mantina van der Waals radius (Å) for common biological elements.
#[inline]
pub fn vdw_radius(elem: &str) -> f32 {
    match elem.trim().to_ascii_uppercase().as_str() {
        "H" | "D" => 1.20,
        "C" => 1.70,
        "N" => 1.55,
        "O" => 1.52,
        "F" => 1.47,
        "P" => 1.80,
        "S" => 1.80,
        "CL" => 1.75,
        "BR" => 1.85,
        "I" => 1.98,
        "ZN" => 1.39,
        "MG" => 1.73,
        "FE" => 1.56,
        "CA" => 1.97,
        "MN" => 1.61,
        _ => 1.70,
    }
}

/// Returns `true` if `elem` is treated as a polar heavy atom (`N` or `O`) in SASA decomposition.
#[inline]
pub fn is_polar_element(elem: &str) -> bool {
    matches!(elem.trim().to_ascii_uppercase().as_str(), "N" | "O")
}

/// Maps chemical element identity into a `[0, 1]` polarity scalar (`0` acceptor O -> `0.5` neutral C -> `1` donor N).
#[inline]
fn ligand_atom_polarity_scalar(elem: &str) -> f32 {
    match elem.trim().to_ascii_uppercase().as_str() {
        "O" => 0.06,
        "F" | "CL" | "BR" | "I" => 0.26,
        "C" | "H" | "D" => 0.50,
        "S" | "P" | "SE" | "B" => 0.70,
        "N" => 0.94,
        _ => 0.98,
    }
}

/// Computes smooth Gaussian surface-distance weighted polarity scalar at mesh vertex `(px, py, pz)`.
fn compute_ligand_vertex_polarity(
    lig_atoms: &[ParsedAtom],
    lig_spheres: &[AtomSphere],
    px: f32,
    py: f32,
    pz: f32,
) -> f32 {
    let mut w_sum = 0.0_f32;
    let mut val_sum = 0.0_f32;
    let mut best_idx = 0usize;
    let mut best_d = f32::INFINITY;

    for (i, (atom, sphere)) in lig_atoms.iter().zip(lig_spheres.iter()).enumerate() {
        let dx = px - sphere.x;
        let dy = py - sphere.y;
        let dz = pz - sphere.z;
        let d = (dx * dx + dy * dy + dz * dz).sqrt() - sphere.r;
        if d < best_d {
            best_d = d;
            best_idx = i;
        }
        let k = d / 0.75_f32;
        let w = (-(k * k)).exp();
        w_sum += w;
        val_sum += w * ligand_atom_polarity_scalar(&atom.elem);
    }

    if w_sum > 1e-6 {
        (val_sum / w_sum).clamp(0.0, 1.0)
    } else if let Some(nearest) = lig_atoms.get(best_idx) {
        ligand_atom_polarity_scalar(&nearest.elem).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

#[derive(Clone, Copy)]
struct AtomSphere {
    x: f32,
    y: f32,
    z: f32,
    r: f32,
    polar: bool,
}

impl From<&ParsedAtom> for AtomSphere {
    fn from(a: &ParsedAtom) -> Self {
        Self {
            x: a.x,
            y: a.y,
            z: a.z,
            r: vdw_radius(&a.elem),
            polar: is_polar_element(&a.elem),
        }
    }
}

struct SpatialGrid {
    inv_cell: f32,
    cells: HashMap<(i32, i32, i32), std::ops::Range<usize>>,
    atom_indices: Vec<usize>,
}

impl SpatialGrid {
    fn build(atoms: &[AtomSphere], cell_size: f32) -> Self {
        let inv_cell = 1.0 / cell_size.max(1.0);
        let mut buckets: BTreeMap<(i32, i32, i32), Vec<usize>> = BTreeMap::new();
        for (i, a) in atoms.iter().enumerate() {
            let key = (
                (a.x * inv_cell).floor() as i32,
                (a.y * inv_cell).floor() as i32,
                (a.z * inv_cell).floor() as i32,
            );
            buckets.entry(key).or_default().push(i);
        }
        let mut cells = HashMap::with_capacity(buckets.len());
        let mut atom_indices = Vec::with_capacity(atoms.len());
        for (key, list) in buckets {
            let start = atom_indices.len();
            atom_indices.extend(list);
            let end = atom_indices.len();
            cells.insert(key, start..end);
        }
        Self {
            inv_cell,
            cells,
            atom_indices,
        }
    }

    fn collect_within(&self, x: f32, y: f32, z: f32, radius: f32, out: &mut Vec<usize>) {
        out.clear();
        let x0 = ((x - radius) * self.inv_cell).floor() as i32;
        let x1 = ((x + radius) * self.inv_cell).floor() as i32;
        let y0 = ((y - radius) * self.inv_cell).floor() as i32;
        let y1 = ((y + radius) * self.inv_cell).floor() as i32;
        let z0 = ((z - radius) * self.inv_cell).floor() as i32;
        let z1 = ((z + radius) * self.inv_cell).floor() as i32;
        for cz in z0..=z1 {
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    if let Some(range) = self.cells.get(&(cx, cy, cz)) {
                        out.extend_from_slice(&self.atom_indices[range.clone()]);
                    }
                }
            }
        }
    }

    fn nearest_atom(&self, atoms: &[AtomSphere], x: f32, y: f32, z: f32) -> usize {
        if atoms.is_empty() {
            return 0;
        }
        let mut best_idx = 0usize;
        let mut best_d2 = f32::INFINITY;
        let mut candidates = Vec::with_capacity(32);
        for radius in [4.0_f32, 8.0_f32, 16.0_f32] {
            self.collect_within(x, y, z, radius, &mut candidates);
            if !candidates.is_empty() {
                for &idx in &candidates {
                    let a = atoms[idx];
                    let dx = a.x - x;
                    let dy = a.y - y;
                    let dz = a.z - z;
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = idx;
                    }
                }
                return best_idx;
            }
        }
        for (idx, a) in atoms.iter().enumerate() {
            let dx = a.x - x;
            let dy = a.y - y;
            let dz = a.z - z;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = idx;
            }
        }
        best_idx
    }
}

fn fibonacci_sphere_points(n_pts: usize) -> Vec<[f32; 3]> {
    let mut pts = Vec::with_capacity(n_pts);
    let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
    for k in 0..n_pts {
        let y = 1.0 - ((k as f64 + 0.5) / n_pts as f64) * 2.0;
        let r_xy = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * (k as f64);
        pts.push([
            (theta.cos() * r_xy) as f32,
            y as f32,
            (theta.sin() * r_xy) as f32,
        ]);
    }
    pts
}

struct SasaResult {
    atom_exposure: Vec<f32>,
    total_sasa: f32,
    polar_sasa: f32,
    apolar_sasa: f32,
    buried_sasa: f32,
}

fn compute_shrake_rupley_sasa(
    protein: &[AtomSphere],
    ligand: &[AtomSphere],
    probe: f32,
) -> SasaResult {
    if protein.is_empty() {
        return SasaResult {
            atom_exposure: Vec::new(),
            total_sasa: 0.0,
            polar_sasa: 0.0,
            apolar_sasa: 0.0,
            buried_sasa: 0.0,
        };
    }

    let prot_grid = SpatialGrid::build(protein, SPATIAL_CELL_ANGSTROM);
    let lig_grid = (!ligand.is_empty()).then(|| SpatialGrid::build(ligand, SPATIAL_CELL_ANGSTROM));
    let unit_pts = fibonacci_sphere_points(SHRAKE_RUPLEY_POINTS);
    let max_prot_r = protein.iter().map(|a| a.r).fold(1.7_f32, f32::max);
    let max_lig_r = ligand.iter().map(|a| a.r).fold(1.7_f32, f32::max);

    let mut atom_exposure = vec![0.0_f32; protein.len()];
    let mut total_sasa = 0.0_f64;
    let mut polar_sasa = 0.0_f64;
    let mut apolar_sasa = 0.0_f64;
    let mut holo_sasa = 0.0_f64;

    let mut prot_nbrs = Vec::with_capacity(64);
    let mut lig_nbrs = Vec::with_capacity(32);

    for (i, a) in protein.iter().enumerate() {
        let ri = a.r + probe;
        let query_r = ri + max_prot_r + probe + 0.05;
        prot_grid.collect_within(a.x, a.y, a.z, query_r, &mut prot_nbrs);
        prot_nbrs.retain(|&j| {
            if j == i {
                return false;
            }
            let b = protein[j];
            let sum_r = ri + b.r + probe;
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let dz = b.z - a.z;
            dx * dx + dy * dy + dz * dz < sum_r * sum_r
        });

        lig_nbrs.clear();
        if let Some(ref lg) = lig_grid {
            let lig_query = ri + max_lig_r + probe + 0.05;
            lg.collect_within(a.x, a.y, a.z, lig_query, &mut lig_nbrs);
            lig_nbrs.retain(|&lj| {
                let b = ligand[lj];
                let sum_r = ri + b.r + probe;
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let dz = b.z - a.z;
                dx * dx + dy * dy + dz * dz < sum_r * sum_r
            });
        }

        let mut apo_exposed_pts = 0usize;
        let mut holo_exposed_pts = 0usize;

        for p in &unit_pts {
            let sx = a.x + ri * p[0];
            let sy = a.y + ri * p[1];
            let sz = a.z + ri * p[2];

            let mut occluded = false;
            for &j in &prot_nbrs {
                let b = protein[j];
                let rj = b.r + probe;
                let dx = sx - b.x;
                let dy = sy - b.y;
                let dz = sz - b.z;
                if dx * dx + dy * dy + dz * dz < rj * rj - 1.0e-5 {
                    occluded = true;
                    break;
                }
            }
            if !occluded {
                apo_exposed_pts += 1;
                if !lig_nbrs.is_empty() {
                    let mut lig_occluded = false;
                    for &lj in &lig_nbrs {
                        let b = ligand[lj];
                        let rl = b.r + probe;
                        let dx = sx - b.x;
                        let dy = sy - b.y;
                        let dz = sz - b.z;
                        if dx * dx + dy * dy + dz * dz < rl * rl - 1.0e-5 {
                            lig_occluded = true;
                            break;
                        }
                    }
                    if !lig_occluded {
                        holo_exposed_pts += 1;
                    }
                } else {
                    holo_exposed_pts += 1;
                }
            }
        }

        let full_area = 4.0 * PI * f64::from(ri) * f64::from(ri);
        let frac = apo_exposed_pts as f64 / SHRAKE_RUPLEY_POINTS as f64;
        let area_apo = full_area * frac;
        let area_holo = full_area * (holo_exposed_pts as f64 / SHRAKE_RUPLEY_POINTS as f64);

        atom_exposure[i] = frac as f32;
        total_sasa += area_apo;
        holo_sasa += area_holo;
        if a.polar {
            polar_sasa += area_apo;
        } else {
            apolar_sasa += area_apo;
        }
    }

    let buried_sasa = if ligand.is_empty() {
        0.0
    } else {
        (total_sasa - holo_sasa).max(0.0) as f32
    };

    SasaResult {
        atom_exposure,
        total_sasa: total_sasa as f32,
        polar_sasa: polar_sasa as f32,
        apolar_sasa: apolar_sasa as f32,
        buried_sasa,
    }
}

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)
/// recording argmin indices for nearest-solvent coordinate recovery.
#[allow(clippy::needless_range_loop)]
fn edt1d_with_argmin(
    f: &[f64],
    n: usize,
    out: &mut [f64],
    argmin: &mut [u16],
    v: &mut [usize],
    z: &mut [f64],
) {
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let qq = (q * q) as f64;
        let mut s;
        loop {
            let r = v[k];
            let rr = (r * r) as f64;
            s = ((f[q] + qq) - (f[r] + rr)) / (2.0 * ((q - r) as f64));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let r = v[k];
        let d = (q as f64) - (r as f64);
        out[q] = d * d + f[r];
        argmin[q] = r as u16;
    }
}

struct ScalarGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    min_x: f32,
    min_y: f32,
    min_z: f32,
    h: f32,
    phi: Vec<f32>,
}

impl ScalarGrid {
    #[inline]
    fn idx(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    #[inline]
    fn sample_trilinear(&self, x: f32, y: f32, z: f32) -> f32 {
        let fx = (x - self.min_x) / self.h;
        let fy = (y - self.min_y) / self.h;
        let fz = (z - self.min_z) / self.h;
        if fx < 0.0
            || fy < 0.0
            || fz < 0.0
            || fx >= (self.nx - 1) as f32
            || fy >= (self.ny - 1) as f32
            || fz >= (self.nz - 1) as f32
        {
            return 10.0;
        }
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let z0 = fz.floor() as usize;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let tz = fz - z0 as f32;

        let c00 = self.phi[self.idx(x0, y0, z0)] * (1.0 - tx)
            + self.phi[self.idx(x0 + 1, y0, z0)] * tx;
        let c10 = self.phi[self.idx(x0, y0 + 1, z0)] * (1.0 - tx)
            + self.phi[self.idx(x0 + 1, y0 + 1, z0)] * tx;
        let c01 = self.phi[self.idx(x0, y0, z0 + 1)] * (1.0 - tx)
            + self.phi[self.idx(x0 + 1, y0, z0 + 1)] * tx;
        let c11 = self.phi[self.idx(x0, y0 + 1, z0 + 1)] * (1.0 - tx)
            + self.phi[self.idx(x0 + 1, y0 + 1, z0 + 1)] * tx;

        (c00 * (1.0 - ty) + c10 * ty) * (1.0 - tz) + (c01 * (1.0 - ty) + c11 * ty) * tz
    }

    #[inline]
    fn sample_gradient_trilinear(&self, x: f32, y: f32, z: f32) -> [f32; 3] {
        let eps = 0.5 * self.h;
        let gx = self.sample_trilinear(x + eps, y, z) - self.sample_trilinear(x - eps, y, z);
        let gy = self.sample_trilinear(x, y + eps, z) - self.sample_trilinear(x, y - eps, z);
        let gz = self.sample_trilinear(x, y, z + eps) - self.sample_trilinear(x, y, z - eps);
        [gx, gy, gz]
    }
}

fn smooth_scalar_field_3d(
    field: &mut [f32],
    scratch: &mut [f32],
    nx: usize,
    ny: usize,
    nz: usize,
    passes: u8,
) {
    if nx < 3 || ny < 3 || nz < 3 || passes == 0 {
        return;
    }
    let slice = nx * ny;
    // Curvature-preserving Taubin scalar smoothing using the 26-neighbor B-spline
    // Laplacian (G[f] - f, where G = [0.25, 0.5, 0.25]^3). Alternating +lambda
    // and -mu damps integer-EDT staircase ripples while preserving convex sphere
    // volume and ligand pocket clearance.
    const LAMBDA: f32 = 0.85;
    const MU: f32 = 0.87;
    let taubin_step = |src: &[f32], dst: &mut [f32], weight: f32| {
        let center_w = 1.0 - 0.875 * weight;
        let face_w = 0.0625 * weight;
        let edge_w = 0.03125 * weight;
        let corner_w = 0.015625 * weight;
        for iz in 1..(nz - 1) {
            let z0 = iz * slice;
            let zm = z0 - slice;
            let zp = z0 + slice;
            for iy in 1..(ny - 1) {
                let row0 = z0 + iy * nx;
                let rowm = zm + iy * nx;
                let rowp = zp + iy * nx;
                for ix in 1..(nx - 1) {
                    let c = row0 + ix;
                    let c_zm = rowm + ix;
                    let c_zp = rowp + ix;
                    let faces = src[c - 1]
                        + src[c + 1]
                        + src[c - nx]
                        + src[c + nx]
                        + src[c_zm]
                        + src[c_zp];
                    let edges = src[c - nx - 1]
                        + src[c - nx + 1]
                        + src[c + nx - 1]
                        + src[c + nx + 1]
                        + src[c_zm - 1]
                        + src[c_zm + 1]
                        + src[c_zm - nx]
                        + src[c_zm + nx]
                        + src[c_zp - 1]
                        + src[c_zp + 1]
                        + src[c_zp - nx]
                        + src[c_zp + nx];
                    let corners = src[c_zm - nx - 1]
                        + src[c_zm - nx + 1]
                        + src[c_zm + nx - 1]
                        + src[c_zm + nx + 1]
                        + src[c_zp - nx - 1]
                        + src[c_zp - nx + 1]
                        + src[c_zp + nx - 1]
                        + src[c_zp + nx + 1];
                    dst[c] =
                        center_w * src[c] + face_w * faces + edge_w * edges + corner_w * corners;
                }
            }
        }
    };
    scratch.copy_from_slice(field);
    for _ in 0..passes {
        taubin_step(field, scratch, LAMBDA);
        taubin_step(scratch, field, -MU);
    }
}

#[derive(Debug, Clone, Copy)]
struct SurfaceSliceSpec<'a> {
    mode: &'a str,
    normal: [f32; 3],
    center: [f32; 3],
    offset: f32,
    thickness: f32,
    invert: bool,
}

#[allow(clippy::too_many_arguments)]
fn build_molecular_sdf_grid(
    atoms: &[AtomSphere],
    mode: SurfaceMode,
    mesh_probe: f32,
    requested_h: f32,
    complex_id: &str,
    carve_mode: SurfaceCarveMode,
    smooth_passes: u8,
    preset_center: [f32; 3],
    slice: Option<&SurfaceSliceSpec<'_>>,
) -> ScalarGrid {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut min_z = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut max_z = f32::NEG_INFINITY;
    let mut max_r = 1.7_f32;
    for a in atoms {
        min_x = min_x.min(a.x);
        min_y = min_y.min(a.y);
        min_z = min_z.min(a.z);
        max_x = max_x.max(a.x);
        max_y = max_y.max(a.y);
        max_z = max_z.max(a.z);
        max_r = max_r.max(a.r);
    }

    let base_h = requested_h.clamp(0.20, 1.0);
    let raw_span = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
    let pad_est = max_r + mesh_probe + 3.0;
    let max_grid_dim = if base_h <= 0.24 {
        260.0
    } else if base_h <= 0.30 {
        220.0
    } else if base_h <= 0.40 {
        200.0
    } else {
        156.0
    };
    let h = base_h.max((raw_span + 2.0 * pad_est) / max_grid_dim);
    let pad = max_r + mesh_probe + 3.5 * h;

    min_x -= pad;
    min_y -= pad;
    min_z -= pad;
    max_x += pad;
    max_y += pad;
    max_z += pad;

    let nx = ((max_x - min_x) / h).ceil() as usize + 1;
    let ny = ((max_y - min_y) / h).ceil() as usize + 1;
    let nz = ((max_z - min_z) / h).ceil() as usize + 1;
    let n_tot = nx * ny * nz;

    let mut phi = vec![INF_DIST2; n_tot];

    if matches!(mode, SurfaceMode::Vdw | SurfaceMode::Sas) {
        let add_probe = if matches!(mode, SurfaceMode::Sas) {
            mesh_probe
        } else {
            0.0
        };
        for a in atoms {
            let rad = a.r + add_probe;
            let cut = rad + 2.5 * h;
            let x0 = (((a.x - cut - min_x) / h).floor() as isize).clamp(0, (nx - 1) as isize)
                as usize;
            let x1 =
                (((a.x + cut - min_x) / h).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
            let y0 = (((a.y - cut - min_y) / h).floor() as isize).clamp(0, (ny - 1) as isize)
                as usize;
            let y1 =
                (((a.y + cut - min_y) / h).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
            let z0 = (((a.z - cut - min_z) / h).floor() as isize).clamp(0, (nz - 1) as isize)
                as usize;
            let z1 =
                (((a.z + cut - min_z) / h).ceil() as isize).clamp(0, (nz - 1) as isize) as usize;

            for iz in z0..=z1 {
                let dz = min_z + (iz as f32) * h - a.z;
                let dz2 = dz * dz;
                let z_off = iz * nx * ny;
                for iy in y0..=y1 {
                    let dy = min_y + (iy as f32) * h - a.y;
                    let dyz2 = dz2 + dy * dy;
                    let yz_off = z_off + iy * nx;
                    for ix in x0..=x1 {
                        let dx = min_x + (ix as f32) * h - a.x;
                        let d = (dyz2 + dx * dx).sqrt() - rad;
                        let idx = yz_off + ix;
                        if d < phi[idx] {
                            phi[idx] = d;
                        }
                    }
                }
            }
        }
        // Clamp unvisited outer-box voxels to strictly positive clearance.
        let fallback_pos = mesh_probe + 2.5 * h;
        for v in &mut phi {
            if *v > 1.0e8 {
                *v = fallback_pos;
            }
        }
    } else {
        // SES Connolly surface via sub-voxel 3D Euclidean Distance Transform of SAS complement
        let mut sas_sdf = vec![INF_DIST2; n_tot];
        let mut vdw_sdf = vec![INF_DIST2; n_tot];

        for a in atoms {
            let rs = a.r + mesh_probe;
            let cut = rs + 2.2 * h;
            let x0 = (((a.x - cut - min_x) / h).floor() as isize).clamp(0, (nx - 1) as isize)
                as usize;
            let x1 =
                (((a.x + cut - min_x) / h).ceil() as isize).clamp(0, (nx - 1) as isize) as usize;
            let y0 = (((a.y - cut - min_y) / h).floor() as isize).clamp(0, (ny - 1) as isize)
                as usize;
            let y1 =
                (((a.y + cut - min_y) / h).ceil() as isize).clamp(0, (ny - 1) as isize) as usize;
            let z0 = (((a.z - cut - min_z) / h).floor() as isize).clamp(0, (nz - 1) as isize)
                as usize;
            let z1 =
                (((a.z + cut - min_z) / h).ceil() as isize).clamp(0, (nz - 1) as isize) as usize;

            for iz in z0..=z1 {
                let dz = min_z + (iz as f32) * h - a.z;
                let dz2 = dz * dz;
                let z_off = iz * nx * ny;
                for iy in y0..=y1 {
                    let dy = min_y + (iy as f32) * h - a.y;
                    let dyz2 = dz2 + dy * dy;
                    let yz_off = z_off + iy * nx;
                    for ix in x0..=x1 {
                        let dx = min_x + (ix as f32) * h - a.x;
                        let d = (dyz2 + dx * dx).sqrt();
                        let idx = yz_off + ix;
                        let sd = d - rs;
                        if sd < sas_sdf[idx] {
                            sas_sdf[idx] = sd;
                        }
                        let vd = d - a.r;
                        if vd < vdw_sdf[idx] {
                            vdw_sdf[idx] = vd;
                        }
                    }
                }
            }
        }

        let mut dist2 = vec![0.0_f32; n_tot];
        for (i, &sd) in sas_sdf.iter().enumerate() {
            dist2[i] = if sd > 0.0 { 0.0 } else { INF_DIST2 };
        }
        let mut near_x = vec![0u16; n_tot];
        let mut near_y = vec![0u16; n_tot];
        let mut near_z = vec![0u16; n_tot];

        let max_n = nx.max(ny).max(nz);
        let mut f = vec![0.0_f64; max_n];
        let mut out = vec![0.0_f64; max_n];
        let mut arg = vec![0u16; max_n];
        let mut v = vec![0usize; max_n];
        let mut z = vec![0.0_f64; max_n + 1];

        // Pass 1: X
        for iz in 0..nz {
            let z_off = iz * nx * ny;
            for iy in 0..ny {
                let off = z_off + iy * nx;
                for ix in 0..nx {
                    f[ix] = f64::from(dist2[off + ix]);
                }
                edt1d_with_argmin(&f, nx, &mut out, &mut arg, &mut v, &mut z);
                for ix in 0..nx {
                    dist2[off + ix] = out[ix] as f32;
                    near_x[off + ix] = arg[ix];
                }
            }
        }

        // Pass 2: Y
        for iz in 0..nz {
            let z_off = iz * nx * ny;
            for ix in 0..nx {
                for iy in 0..ny {
                    f[iy] = f64::from(dist2[z_off + iy * nx + ix]);
                }
                edt1d_with_argmin(&f, ny, &mut out, &mut arg, &mut v, &mut z);
                for iy in 0..ny {
                    dist2[z_off + iy * nx + ix] = out[iy] as f32;
                    near_y[z_off + iy * nx + ix] = arg[iy];
                }
            }
        }

        // Pass 3: Z
        for iy in 0..ny {
            for ix in 0..nx {
                let xy_off = iy * nx + ix;
                for iz in 0..nz {
                    f[iz] = f64::from(dist2[iz * nx * ny + xy_off]);
                }
                edt1d_with_argmin(&f, nz, &mut out, &mut arg, &mut v, &mut z);
                for iz in 0..nz {
                    let idx = iz * nx * ny + xy_off;
                    dist2[idx] = out[iz] as f32;
                    near_z[idx] = arg[iz];
                }
            }
        }

        let outer_clamp = mesh_probe + 2.5 * h;
        for iz in 0..nz {
            let z_off = iz * nx * ny;
            for iy in 0..ny {
                let yz_off = z_off + iy * nx;
                for ix in 0..nx {
                    let idx = yz_off + ix;
                    let sd = sas_sdf[idx];
                    if sd > 0.0 {
                        let clamped = if sd > 1.0e8 { outer_clamp } else { sd };
                        phi[idx] = (mesh_probe + clamped).min(outer_clamp);
                    } else {
                        let uz = near_z[idx] as usize;
                        let uy = near_y[(uz * ny + iy) * nx + ix] as usize;
                        let ux = near_x[(uz * ny + uy) * nx + ix] as usize;
                        let u_idx = (uz * ny + uy) * nx + ux;
                        let d_u = dist2[idx].max(0.0).sqrt() * h;
                        let raw_cu = sas_sdf[u_idx];
                        let c_u = if raw_cu < 1.0e8 {
                            raw_cu.clamp(0.0, 2.0 * h)
                        } else {
                            0.0
                        };
                        let d_sas = (d_u - c_u).max(0.0);
                        phi[idx] = mesh_probe - d_sas;
                    }
                }
            }
        }
        let ses_blur = if smooth_passes > 0 {
            smooth_passes.div_ceil(2).min(4)
        } else {
            0
        };
        if ses_blur > 0 {
            smooth_scalar_field_3d(&mut phi, &mut sas_sdf, nx, ny, nz, ses_blur);
        }
        for i in 0..n_tot {
            phi[i] = phi[i].min(vdw_sdf[i]);
        }
    }

    if smooth_passes >= 4 {
        let phi_blur = if smooth_passes >= 8 { 2 } else { 1 };
        let mut blur_scratch = vec![0.0_f32; n_tot];
        smooth_scalar_field_3d(&mut phi, &mut blur_scratch, nx, ny, nz, phi_blur);
    }

    // Apply optional watertight CSG preset carving using smooth-max (`smax`) so cutaway rims are smoothly beveled
    #[inline]
    fn smooth_max(a: f32, b: f32, k: f32) -> f32 {
        let h = (0.5 + 0.5 * (a - b) / k).clamp(0.0, 1.0);
        b + (a - b) * h + k * h * (1.0 - h)
    }

    if let Some(sl) = slice {
        let len = (sl.normal[0] * sl.normal[0]
            + sl.normal[1] * sl.normal[1]
            + sl.normal[2] * sl.normal[2])
            .sqrt();
        let (nx_v, ny_v, nz_v) = if len > 1e-6 {
            (sl.normal[0] / len, sl.normal[1] / len, sl.normal[2] / len)
        } else {
            (0.0_f32, 0.0_f32, 1.0_f32)
        };
        let [cx, cy, cz] = sl.center;
        let offset = if sl.offset.is_finite() {
            sl.offset.clamp(-120.0, 120.0)
        } else {
            0.0
        };
        let thickness = if sl.thickness.is_finite() {
            sl.thickness.clamp(1.0, 160.0)
        } else {
            14.0
        };
        if sl.mode.eq_ignore_ascii_case("plane") {
            for iz in 1..(nz - 1) {
                let dz = (min_z + (iz as f32) * h - cz) * nz_v;
                let z_off = iz * nx * ny;
                for iy in 1..(ny - 1) {
                    let dyz = dz + (min_y + (iy as f32) * h - cy) * ny_v;
                    let yz_off = z_off + iy * nx;
                    for ix in 1..(nx - 1) {
                        let raw_d = dyz + (min_x + (ix as f32) * h - cx) * nx_v - offset;
                        let cut_phi = if sl.invert { -raw_d } else { raw_d };
                        let idx = yz_off + ix;
                        phi[idx] = smooth_max(phi[idx], cut_phi, 0.45);
                    }
                }
            }
        } else if sl.mode.eq_ignore_ascii_case("slab") {
            let half_t = 0.5 * thickness.max(1.0);
            for iz in 1..(nz - 1) {
                let dz = (min_z + (iz as f32) * h - cz) * nz_v;
                let z_off = iz * nx * ny;
                for iy in 1..(ny - 1) {
                    let dyz = dz + (min_y + (iy as f32) * h - cy) * ny_v;
                    let yz_off = z_off + iy * nx;
                    for ix in 1..(nx - 1) {
                        let d = dyz + (min_x + (ix as f32) * h - cx) * nx_v - offset;
                        let cut_phi = if sl.invert {
                            half_t - d.abs()
                        } else {
                            d.abs() - half_t
                        };
                        let idx = yz_off + ix;
                        phi[idx] = smooth_max(phi[idx], cut_phi, 0.45);
                    }
                }
            }
        } else if sl.mode.eq_ignore_ascii_case("sphere") {
            let r = thickness.max(2.0);
            let sc = [
                cx + nx_v * offset,
                cy + ny_v * offset,
                cz + nz_v * offset,
            ];
            for iz in 1..(nz - 1) {
                let wz = min_z + (iz as f32) * h - sc[2];
                let dz2 = wz * wz;
                let z_off = iz * nx * ny;
                for iy in 1..(ny - 1) {
                    let wy = min_y + (iy as f32) * h - sc[1];
                    let dyz2 = dz2 + wy * wy;
                    let yz_off = z_off + iy * nx;
                    for ix in 1..(nx - 1) {
                        let wx = min_x + (ix as f32) * h - sc[0];
                        let dist = (dyz2 + wx * wx).sqrt();
                        let cut_phi = if sl.invert { dist - r } else { r - dist };
                        let idx = yz_off + ix;
                        phi[idx] = smooth_max(phi[idx], cut_phi, 0.45);
                    }
                }
            }
        }
    } else if carve_mode == SurfaceCarveMode::Preset {
        let cid_upper = complex_id.trim().to_ascii_uppercase();
        if cid_upper != "3HTB" {
            let carve_radius = 9.5_f32;
            let [cx, cy, cz] = preset_center;
            for iz in 1..(nz - 1) {
                let wz = min_z + (iz as f32) * h - cz;
                let dz2 = wz * wz;
                let z_off = iz * nx * ny;
                for iy in 1..(ny - 1) {
                    let wy = min_y + (iy as f32) * h - cy;
                    let dyz2 = dz2 + wy * wy;
                    let yz_off = z_off + iy * nx;
                    for ix in 1..(nx - 1) {
                        let wx = min_x + (ix as f32) * h - cx;
                        let dist = (dyz2 + wx * wx).sqrt();
                        let cut_phi = carve_radius - dist;
                        let idx = yz_off + ix;
                        phi[idx] = smooth_max(phi[idx], cut_phi, 1.25);
                    }
                }
            }
        }
    }

    ScalarGrid {
        nx,
        ny,
        nz,
        min_x,
        min_y,
        min_z,
        h,
        phi,
    }
}

struct ExtractedMesh {
    positions: Vec<f32>,
    normals: Vec<f32>,
    indices: Vec<u32>,
    mesh_area: f32,
}

fn extract_marching_tetrahedra(grid: &ScalarGrid, smooth_passes: u8) -> ExtractedMesh {
    const CORNER_OFFSETS: [(usize, usize, usize); 8] = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ];
    const KUHN_TETS: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 7, 5],
        [0, 2, 6, 7],
        [0, 2, 7, 3],
        [0, 4, 5, 7],
        [0, 4, 7, 6],
    ];

    let nx = grid.nx;
    let ny = grid.ny;
    let nz = grid.nz;
    let cx_n = nx - 1;
    let cy_n = ny - 1;
    let cz_n = nz - 1;

    let mut positions: Vec<f32> = Vec::with_capacity(65536 * 3);
    let mut indices: Vec<u32> = Vec::with_capacity(131072 * 3);
    let mut edge_to_vert: HashMap<u64, u32> = HashMap::with_capacity(65536);

    let node_pos = |ix: usize, iy: usize, iz: usize| -> [f32; 3] {
        [
            grid.min_x + (ix as f32) * grid.h,
            grid.min_y + (iy as f32) * grid.h,
            grid.min_z + (iz as f32) * grid.h,
        ]
    };

    let mut corner_ids = [0usize; 8];
    let mut corner_phis = [0.0_f32; 8];
    let mut corner_pts = [[0.0_f32; 3]; 8];

    let get_or_insert_edge_vert = |edge_to_vert: &mut HashMap<u64, u32>,
                                   positions: &mut Vec<f32>,
                                   id_a: usize,
                                   phi_a: f32,
                                   pos_a: [f32; 3],
                                   id_b: usize,
                                   phi_b: f32,
                                   pos_b: [f32; 3]|
     -> u32 {
        let key = if id_a < id_b {
            ((id_a as u64) << 32) | (id_b as u64)
        } else {
            ((id_b as u64) << 32) | (id_a as u64)
        };
        if let Some(&v) = edge_to_vert.get(&key) {
            return v;
        }
        let denom = phi_a - phi_b;
        let t = if denom.abs() > 1.0e-7 {
            (phi_a / denom).clamp(0.01, 0.99)
        } else {
            0.5
        };
        let v = (positions.len() / 3) as u32;
        positions.push(pos_a[0] + (pos_b[0] - pos_a[0]) * t);
        positions.push(pos_a[1] + (pos_b[1] - pos_a[1]) * t);
        positions.push(pos_a[2] + (pos_b[2] - pos_a[2]) * t);
        edge_to_vert.insert(key, v);
        v
    };

    let dot_tri_out = |positions: &[f32], a: u32, b: u32, c: u32, out_dir: [f32; 3]| -> f32 {
        let pa = (a as usize) * 3;
        let pb = (b as usize) * 3;
        let pc = (c as usize) * 3;
        let e1x = positions[pb] - positions[pa];
        let e1y = positions[pb + 1] - positions[pa + 1];
        let e1z = positions[pb + 2] - positions[pa + 2];
        let e2x = positions[pc] - positions[pa];
        let e2y = positions[pc + 1] - positions[pa + 1];
        let e2z = positions[pc + 2] - positions[pa + 2];
        let cx = e1y * e2z - e1z * e2y;
        let cy = e1z * e2x - e1x * e2z;
        let cz = e1x * e2y - e1y * e2x;
        cx * out_dir[0] + cy * out_dir[1] + cz * out_dir[2]
    };

    for cz in 0..cz_n {
        for cy in 0..cy_n {
            for cx in 0..cx_n {
                let mut neg_count = 0usize;
                for c in 0..8 {
                    let (dx, dy, dz) = CORNER_OFFSETS[c];
                    let ix = cx + dx;
                    let iy = cy + dy;
                    let iz = cz + dz;
                    let id = grid.idx(ix, iy, iz);
                    let phi = grid.phi[id];
                    corner_ids[c] = id;
                    corner_phis[c] = phi;
                    if phi < 0.0 {
                        neg_count += 1;
                    }
                    corner_pts[c] = node_pos(ix, iy, iz);
                }
                if neg_count == 0 || neg_count == 8 {
                    continue;
                }

                for tet in &KUHN_TETS {
                    let mut inside = [0usize; 4];
                    let mut outside = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;
                    for &c in tet {
                        if corner_phis[c] < 0.0 {
                            inside[n_in] = c;
                            n_in += 1;
                        } else {
                            outside[n_out] = c;
                            n_out += 1;
                        }
                    }
                    if n_in == 0 || n_in == 4 {
                        continue;
                    }

                    let mut ev = |ci: usize, cj: usize| -> u32 {
                        get_or_insert_edge_vert(
                            &mut edge_to_vert,
                            &mut positions,
                            corner_ids[ci],
                            corner_phis[ci],
                            corner_pts[ci],
                            corner_ids[cj],
                            corner_phis[cj],
                            corner_pts[cj],
                        )
                    };

                    if n_in == 1 {
                        let i0 = inside[0];
                        let e0 = ev(i0, outside[0]);
                        let e1 = ev(i0, outside[1]);
                        let e2 = ev(i0, outside[2]);
                        let out_dir = [
                            corner_pts[outside[0]][0] - corner_pts[i0][0],
                            corner_pts[outside[0]][1] - corner_pts[i0][1],
                            corner_pts[outside[0]][2] - corner_pts[i0][2],
                        ];
                        if dot_tri_out(&positions, e0, e1, e2, out_dir) >= 0.0 {
                            indices.extend_from_slice(&[e0, e1, e2]);
                        } else {
                            indices.extend_from_slice(&[e0, e2, e1]);
                        }
                    } else if n_in == 3 {
                        let o0 = outside[0];
                        let e0 = ev(inside[0], o0);
                        let e1 = ev(inside[1], o0);
                        let e2 = ev(inside[2], o0);
                        let out_dir = [
                            corner_pts[o0][0] - corner_pts[inside[0]][0],
                            corner_pts[o0][1] - corner_pts[inside[0]][1],
                            corner_pts[o0][2] - corner_pts[inside[0]][2],
                        ];
                        if dot_tri_out(&positions, e0, e1, e2, out_dir) >= 0.0 {
                            indices.extend_from_slice(&[e0, e1, e2]);
                        } else {
                            indices.extend_from_slice(&[e0, e2, e1]);
                        }
                    } else {
                        // n_in == 2, n_out == 2
                        let i0 = inside[0];
                        let i1 = inside[1];
                        let o0 = outside[0];
                        let o1 = outside[1];
                        let a = ev(i0, o0);
                        let b = ev(i0, o1);
                        let c = ev(i1, o1);
                        let d = ev(i1, o0);
                        let out_dir = [
                            (corner_pts[o0][0] + corner_pts[o1][0])
                                - (corner_pts[i0][0] + corner_pts[i1][0]),
                            (corner_pts[o0][1] + corner_pts[o1][1])
                                - (corner_pts[i0][1] + corner_pts[i1][1]),
                            (corner_pts[o0][2] + corner_pts[o1][2])
                                - (corner_pts[i0][2] + corner_pts[i1][2]),
                        ];
                        if dot_tri_out(&positions, a, b, c, out_dir) >= 0.0 {
                            indices.extend_from_slice(&[a, b, c, a, c, d]);
                        } else {
                            indices.extend_from_slice(&[a, c, b, a, d, c]);
                        }
                    }
                }
            }
        }
    }

    // Displacement-clamped Taubin (lambda = 0.50, mu = -0.52) volume-preserving smoothing
    let vert_count = positions.len() / 3;
    let passes = smooth_passes.min(10);
    let adj: Option<Vec<Vec<u32>>> = if passes > 0 && vert_count > 0 && !indices.is_empty() {
        let mut build_adj: Vec<Vec<u32>> = vec![Vec::new(); vert_count];
        for tri in indices.as_chunks::<3>().0 {
            let (a, b, c) = (tri[0], tri[1], tri[2]);
            build_adj[a as usize].push(b);
            build_adj[a as usize].push(c);
            build_adj[b as usize].push(a);
            build_adj[b as usize].push(c);
            build_adj[c as usize].push(a);
            build_adj[c as usize].push(b);
        }
        for nbrs in &mut build_adj {
            nbrs.sort_unstable();
            nbrs.dedup();
        }
        Some(build_adj)
    } else {
        None
    };

    if let Some(ref nbr_adj) = adj {
        let orig_positions = positions.clone();
        let mut scratch = positions.clone();
        let max_disp = (0.30 + 0.055 * f32::from(passes)).min(0.85) * grid.h;
        let max_disp2 = max_disp * max_disp;
        let taubin_step = |src: &[f32], dst: &mut [f32], factor: f32, adj_list: &[Vec<u32>]| {
            for (vi, nbrs) in adj_list.iter().enumerate() {
                let v3 = vi * 3;
                if nbrs.is_empty() {
                    dst[v3] = src[v3];
                    dst[v3 + 1] = src[v3 + 1];
                    dst[v3 + 2] = src[v3 + 2];
                    continue;
                }
                let mut ax = 0.0_f32;
                let mut ay = 0.0_f32;
                let mut az = 0.0_f32;
                for &ni in nbrs {
                    let n3 = (ni as usize) * 3;
                    ax += src[n3];
                    ay += src[n3 + 1];
                    az += src[n3 + 2];
                }
                let inv_k = 1.0 / (nbrs.len() as f32);
                let mut nx_p = src[v3] + factor * (ax * inv_k - src[v3]);
                let mut ny_p = src[v3 + 1] + factor * (ay * inv_k - src[v3 + 1]);
                let mut nz_p = src[v3 + 2] + factor * (az * inv_k - src[v3 + 2]);
                let dx = nx_p - orig_positions[v3];
                let dy = ny_p - orig_positions[v3 + 1];
                let dz = nz_p - orig_positions[v3 + 2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 > max_disp2 {
                    let scale = max_disp / d2.sqrt();
                    nx_p = orig_positions[v3] + dx * scale;
                    ny_p = orig_positions[v3 + 1] + dy * scale;
                    nz_p = orig_positions[v3 + 2] + dz * scale;
                }
                dst[v3] = nx_p;
                dst[v3 + 1] = ny_p;
                dst[v3 + 2] = nz_p;
            }
        };
        for _ in 0..passes {
            taubin_step(&positions, &mut scratch, 0.50, nbr_adj);
            taubin_step(&scratch, &mut positions, -0.52, nbr_adj);
        }
    }

    // Smooth area-weighted outward normals & surface area
    let mut normals = vec![0.0_f32; positions.len()];
    let mut area_sum = 0.0_f64;
    for tri in indices.as_chunks::<3>().0 {
        let i0 = (tri[0] as usize) * 3;
        let i1 = (tri[1] as usize) * 3;
        let i2 = (tri[2] as usize) * 3;
        let e1x = positions[i1] - positions[i0];
        let e1y = positions[i1 + 1] - positions[i0 + 1];
        let e1z = positions[i1 + 2] - positions[i0 + 2];
        let e2x = positions[i2] - positions[i0];
        let e2y = positions[i2 + 1] - positions[i0 + 1];
        let e2z = positions[i2 + 2] - positions[i0 + 2];
        let cx = e1y * e2z - e1z * e2y;
        let cy = e1z * e2x - e1x * e2z;
        let cz = e1x * e2y - e1y * e2x;
        let area2 = (cx * cx + cy * cy + cz * cz).sqrt();
        area_sum += 0.5 * f64::from(area2);
        for &idx3 in &[i0, i1, i2] {
            normals[idx3] += cx;
            normals[idx3 + 1] += cy;
            normals[idx3 + 2] += cz;
        }
    }
    for n in normals.as_chunks_mut::<3>().0 {
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len > 1.0e-8 {
            n[0] /= len;
            n[1] /= len;
            n[2] /= len;
        } else {
            n[0] = 0.0;
            n[1] = 1.0;
            n[2] = 0.0;
        }
    }

    // Blend outward normals with trilinear scalar-field gradient & run neighbor smoothing
    if passes >= 2 {
        for vi in 0..vert_count {
            let v3 = vi * 3;
            let [gx, gy, gz] =
                grid.sample_gradient_trilinear(positions[v3], positions[v3 + 1], positions[v3 + 2]);
            let glen = (gx * gx + gy * gy + gz * gz).sqrt();
            if glen > 1.0e-4 {
                let gnx = gx / glen;
                let gny = gy / glen;
                let gnz = gz / glen;
                let nx_m = normals[v3];
                let ny_m = normals[v3 + 1];
                let nz_m = normals[v3 + 2];
                if gnx * nx_m + gny * ny_m + gnz * nz_m > 0.2 {
                    let bx = 0.75 * gnx + 0.25 * nx_m;
                    let by = 0.75 * gny + 0.25 * ny_m;
                    let bz = 0.75 * gnz + 0.25 * nz_m;
                    let blen = (bx * bx + by * by + bz * bz).sqrt();
                    if blen > 1.0e-8 {
                        normals[v3] = bx / blen;
                        normals[v3 + 1] = by / blen;
                        normals[v3 + 2] = bz / blen;
                    }
                }
            }
        }
    }

    // Neighbor normal smoothing passes for artifact-free path-traced reflections
    if let Some(ref nbr_adj) = adj {
        let smooth_normal_pass = |src: &[f32], dst: &mut [f32], adj_list: &[Vec<u32>]| {
            for (vi, nbrs) in adj_list.iter().enumerate() {
                let v3 = vi * 3;
                let (mut bx, mut by, mut bz) = (src[v3], src[v3 + 1], src[v3 + 2]);
                if !nbrs.is_empty() {
                    let (mut ax, mut ay, mut az) = (0.0_f32, 0.0_f32, 0.0_f32);
                    for &ni in nbrs {
                        let n3 = (ni as usize) * 3;
                        ax += src[n3];
                        ay += src[n3 + 1];
                        az += src[n3 + 2];
                    }
                    let inv_k = 1.0 / (nbrs.len() as f32);
                    bx = 0.55 * src[v3] + 0.45 * (ax * inv_k);
                    by = 0.55 * src[v3 + 1] + 0.45 * (ay * inv_k);
                    bz = 0.55 * src[v3 + 2] + 0.45 * (az * inv_k);
                }
                let len = (bx * bx + by * by + bz * bz).sqrt();
                if len > 1.0e-8 {
                    dst[v3] = bx / len;
                    dst[v3 + 1] = by / len;
                    dst[v3 + 2] = bz / len;
                } else {
                    dst[v3] = src[v3];
                    dst[v3 + 1] = src[v3 + 1];
                    dst[v3 + 2] = src[v3 + 2];
                }
            }
        };
        let norm_passes = (passes / 3).clamp(1, 3);
        let mut n_scratch = normals.clone();
        for _ in 0..norm_passes {
            smooth_normal_pass(&normals, &mut n_scratch, nbr_adj);
            normals.copy_from_slice(&n_scratch);
        }
    }

    ExtractedMesh {
        positions,
        normals,
        indices,
        mesh_area: area_sum as f32,
    }
}

/// Computes an exact pure-Rust molecular surface (`SES` / `SAS` / `vdW`), Shrake-Rupley SASA metrics,
/// and ligand pocket clearance from a parsed complex + request configuration.
pub fn compute_molecular_surface_for_core(
    core: &StudioCore,
    req: &MolecularSurfaceRequest,
    request_id: u64,
) -> Result<(Vec<u8>, SurfaceSasaMetrics), CoreError> {
    let t0 = Instant::now();
    let complex: ParsedComplex = core.load_complex(&req.complex_id)?;

    let flat_lig_coords: Option<Vec<f32>> = req
        .centered_ligand_coords
        .as_ref()
        .map(|coords| coords.iter().flat_map(|c| c.iter().copied()).collect());
    let active_lig_atoms = analysis::resolve_active_ligand(
        core,
        &complex,
        req.ligand_id.as_deref(),
        flat_lig_coords.as_deref(),
    )?;

    let raw_probe = if req.probe_radius.is_finite() {
        req.probe_radius.clamp(0.0, 3.0)
    } else {
        1.4
    };
    let sasa_probe = if raw_probe <= 0.05 || matches!(req.mode, SurfaceMode::Vdw) {
        1.4
    } else {
        raw_probe
    };
    let mesh_probe = if matches!(req.mode, SurfaceMode::Vdw) {
        0.0
    } else {
        raw_probe
    };

    let (sasa_res, grid, mesh, vertex_sasa, min_clearance, clash_count) =
        if req.scope == SurfaceScope::Ligand {
            if active_lig_atoms.is_empty() {
                return Err(CoreError::NoLigandAtoms(format!(
                    "no active ligand atoms for {}",
                    complex.summary.id
                )));
            }
            let lig_spheres: Vec<AtomSphere> =
                active_lig_atoms.iter().map(AtomSphere::from).collect();
            let lig_res = if req.resolution.is_finite() {
                req.resolution.clamp(0.20, 0.40)
            } else {
                0.22
            };
            let sasa_res = compute_shrake_rupley_sasa(&lig_spheres, &[], sasa_probe);
            let grid = build_molecular_sdf_grid(
                &lig_spheres,
                req.mode,
                mesh_probe,
                lig_res,
                &complex.summary.id,
                SurfaceCarveMode::None,
                req.smooth_passes,
                [0.0, 0.0, 0.0],
                None,
            );
            let mesh = extract_marching_tetrahedra(&grid, req.smooth_passes);
            let mut vertex_sasa = Vec::with_capacity(mesh.positions.len() / 3);
            for p in mesh.positions.as_chunks::<3>().0 {
                vertex_sasa.push(compute_ligand_vertex_polarity(
                    &active_lig_atoms,
                    &lig_spheres,
                    p[0],
                    p[1],
                    p[2],
                ));
            }
            (sasa_res, grid, mesh, vertex_sasa, None, 0u32)
        } else {
            let lig_center = if active_lig_atoms.is_empty() {
                [0.0_f32, 0.0_f32, 0.0_f32]
            } else {
                let inv_n = 1.0_f32 / (active_lig_atoms.len() as f32);
                let sum = active_lig_atoms.iter().fold([0.0_f32; 3], |acc, a| {
                    [acc[0] + a.x, acc[1] + a.y, acc[2] + a.z]
                });
                [sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n]
            };

            let slice_mode_raw = req
                .slice_mode
                .as_deref()
                .map(|s| s.trim())
                .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"));
            let slice_spec = slice_mode_raw.map(|mode_str| SurfaceSliceSpec {
                mode: mode_str,
                normal: req.slice_normal.unwrap_or([0.0, 0.0, 1.0]),
                center: req.slice_center.unwrap_or(lig_center),
                offset: req.slice_offset,
                thickness: req.slice_thickness,
                invert: req.slice_invert,
            });

            let cid_upper = complex.summary.id.trim().to_ascii_uppercase();
            let effective_chains: Option<Vec<String>> = match &req.chains {
                Some(list) if !list.is_empty() => {
                    Some(list.iter().map(|s| s.trim().to_string()).collect())
                }
                _ => None,
            };

            struct Preset3HtbFilter {
                excluded: HashSet<(String, i32, char)>,
                ligand_center: [f32; 3],
                cam_dir: [f32; 3],
            }

            let preset_3htb_filter: Option<Preset3HtbFilter> =
                if slice_spec.is_none()
                    && req.carve_mode == SurfaceCarveMode::Preset
                    && cid_upper == "3HTB"
                {
                    let (lx, ly, lz) = if active_lig_atoms.is_empty() {
                        (0.0_f32, 0.0_f32, 0.0_f32)
                    } else {
                        let inv_n = 1.0_f32 / (active_lig_atoms.len() as f32);
                        let sum = active_lig_atoms.iter().fold([0.0_f32; 3], |acc, a| {
                            [acc[0] + a.x, acc[1] + a.y, acc[2] + a.z]
                        });
                        (sum[0] * inv_n, sum[1] * inv_n, sum[2] * inv_n)
                    };
                    let cam_raw = [0.82_f32, -0.25, 0.52];
                    let cam_len = (cam_raw[0] * cam_raw[0]
                        + cam_raw[1] * cam_raw[1]
                        + cam_raw[2] * cam_raw[2])
                        .sqrt();
                    let (ux, uy, uz) = (
                        cam_raw[0] / cam_len,
                        cam_raw[1] / cam_len,
                        cam_raw[2] / cam_len,
                    );
                    let pocket_r2 = 4.6_f32 * 4.6_f32;
                    let win_perp2 = 7.2_f32 * 7.2_f32;
                    let mut excluded = HashSet::new();
                    for a in &complex.protein_atoms {
                        let in_pocket = active_lig_atoms.iter().any(|la| {
                            let dx = a.x - la.x;
                            let dy = a.y - la.y;
                            let dz = a.z - la.z;
                            dx * dx + dy * dy + dz * dz <= pocket_r2
                        });
                        let in_front_window = if !in_pocket {
                            let dx = a.x - lx;
                            let dy = a.y - ly;
                            let dz = a.z - lz;
                            let dot = dx * ux + dy * uy + dz * uz;
                            if dot > 2.0_f32 {
                                let perp2 = (dx * dx + dy * dy + dz * dz - dot * dot).max(0.0);
                                perp2 < win_perp2
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        if in_pocket || in_front_window {
                            excluded.insert((
                                a.id.chain.to_ascii_uppercase(),
                                a.id.res_seq,
                                a.id.ins_code,
                            ));
                        }
                    }
                    Some(Preset3HtbFilter {
                        excluded,
                        ligand_center: [lx, ly, lz],
                        cam_dir: [ux, uy, uz],
                    })
                } else {
                    None
                };

            let excluded_residue_keys: HashSet<String> = req
                .exclude_residues
                .iter()
                .map(|k| k.trim().to_ascii_uppercase())
                .filter(|k| !k.is_empty())
                .collect();

            let filtered_protein: Vec<AtomSphere> = complex
                .protein_atoms
                .iter()
                .filter(|a| match &effective_chains {
                    Some(ch) => ch.iter().any(|c| c.eq_ignore_ascii_case(&a.id.chain)),
                    None => true,
                })
                .filter(|a| {
                    if excluded_residue_keys.is_empty() {
                        return true;
                    }
                    let base_key = format!("{}:{}", a.id.chain.trim().to_ascii_uppercase(), a.id.res_seq);
                    if excluded_residue_keys.contains(&base_key) {
                        return false;
                    }
                    if a.id.ins_code != ' ' {
                        let ins_key = format!("{base_key}{}", a.id.ins_code.to_ascii_uppercase());
                        if excluded_residue_keys.contains(&ins_key) {
                            return false;
                        }
                    }
                    true
                })
                .filter(|a| {
                    let Some(filter) = &preset_3htb_filter else {
                        return true;
                    };
                    if filter.excluded.is_empty() {
                        return true;
                    }
                    let [lx, ly, lz] = filter.ligand_center;
                    let [ux, uy, uz] = filter.cam_dir;
                    let dot = (a.x - lx) * ux + (a.y - ly) * uy + (a.z - lz) * uz;
                    if dot < -5.4_f32 {
                        return true;
                    }
                    !filter.excluded.contains(&(
                        a.id.chain.to_ascii_uppercase(),
                        a.id.res_seq,
                        a.id.ins_code,
                    ))
                })
                .map(AtomSphere::from)
                .collect();

            if filtered_protein.is_empty() {
                return Err(CoreError::NoLigandAtoms(format!(
                    "no receptor atoms matched surface selection for {}",
                    complex.summary.id
                )));
            }

            let lig_spheres: Vec<AtomSphere> =
                active_lig_atoms.iter().map(AtomSphere::from).collect();

            let sasa_res = compute_shrake_rupley_sasa(&filtered_protein, &lig_spheres, sasa_probe);

            let grid = build_molecular_sdf_grid(
                &filtered_protein,
                req.mode,
                mesh_probe,
                req.resolution,
                &complex.summary.id,
                req.carve_mode,
                req.smooth_passes,
                lig_center,
                slice_spec.as_ref(),
            );

            let (min_clearance, clash_count) = if lig_spheres.is_empty() {
                (None, 0u32)
            } else {
                let mut min_phi = f32::INFINITY;
                let mut clashes = 0u32;
                for la in &lig_spheres {
                    let phi_val = grid.sample_trilinear(la.x, la.y, la.z);
                    if phi_val < min_phi {
                        min_phi = phi_val;
                    }
                    if phi_val < 0.0 {
                        clashes += 1;
                    }
                }
                (Some(min_phi), clashes)
            };

            let mesh = extract_marching_tetrahedra(&grid, req.smooth_passes);
            let vert_count = mesh.positions.len() / 3;
            let prot_grid = SpatialGrid::build(&filtered_protein, SPATIAL_CELL_ANGSTROM);
            let mut vertex_sasa = Vec::with_capacity(vert_count);
            for p in mesh.positions.as_chunks::<3>().0 {
                let nearest = prot_grid.nearest_atom(&filtered_protein, p[0], p[1], p[2]);
                vertex_sasa.push(sasa_res.atom_exposure.get(nearest).copied().unwrap_or(0.5));
            }
            (sasa_res, grid, mesh, vertex_sasa, min_clearance, clash_count)
        };

    let vert_count = mesh.positions.len() / 3;
    let tri_count = mesh.indices.len() / 3;

    let metrics = SurfaceSasaMetrics {
        mode: req.mode,
        probe_radius_angstrom: mesh_probe,
        grid_spacing_angstrom: grid.h,
        total_sasa_angstrom2: sasa_res.total_sasa,
        polar_sasa_angstrom2: sasa_res.polar_sasa,
        apolar_sasa_angstrom2: sasa_res.apolar_sasa,
        buried_sasa_angstrom2: sasa_res.buried_sasa,
        mesh_area_angstrom2: mesh.mesh_area,
        vertex_count: vert_count as u32,
        triangle_count: tri_count as u32,
        min_ligand_clearance_angstrom: min_clearance,
        clashing_ligand_atoms: clash_count,
        compute_ms: t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32,
    };

    let frame_bytes = encode_mesh_chunk_frame(
        request_id,
        &metrics,
        &mesh.positions,
        &mesh.normals,
        &vertex_sasa,
        &mesh.indices,
    )
    .map_err(|e| CoreError::Io {
        path: format!("mesh-chunk:{}", complex.summary.id),
        source: std::io::Error::other(e.to_string()),
    })?;

    Ok((frame_bytes, metrics))
}

/// Pure helper computing exact Shrake-Rupley SASA + watertight SES/SAS/vdW mesh directly from raw atom spheres (used in analytical unit tests).
pub fn compute_surface_for_spheres_for_test(
    atoms: &[(f32, f32, f32, &str)],
    mode: SurfaceMode,
    probe_radius: f32,
    resolution: f32,
    smooth_passes: u8,
) -> (Vec<f32>, Vec<f32>, Vec<u32>, SurfaceSasaMetrics) {
    let spheres: Vec<AtomSphere> = atoms
        .iter()
        .map(|&(x, y, z, elem)| AtomSphere {
            x,
            y,
            z,
            r: vdw_radius(elem),
            polar: is_polar_element(elem),
        })
        .collect();
    let sasa = compute_shrake_rupley_sasa(&spheres, &[], probe_radius);
    let mesh_probe = if matches!(mode, SurfaceMode::Vdw) {
        0.0
    } else {
        probe_radius
    };
    let grid = build_molecular_sdf_grid(
        &spheres,
        mode,
        mesh_probe,
        resolution,
        "SYNTH",
        SurfaceCarveMode::None,
        smooth_passes,
        [0.0, 0.0, 0.0],
        None,
    );
    let mesh = extract_marching_tetrahedra(&grid, smooth_passes);
    let metrics = SurfaceSasaMetrics {
        mode,
        probe_radius_angstrom: mesh_probe,
        grid_spacing_angstrom: grid.h,
        total_sasa_angstrom2: sasa.total_sasa,
        polar_sasa_angstrom2: sasa.polar_sasa,
        apolar_sasa_angstrom2: sasa.apolar_sasa,
        buried_sasa_angstrom2: 0.0,
        mesh_area_angstrom2: mesh.mesh_area,
        vertex_count: (mesh.positions.len() / 3) as u32,
        triangle_count: (mesh.indices.len() / 3) as u32,
        min_ligand_clearance_angstrom: None,
        clashing_ligand_atoms: 0,
        compute_ms: 0,
    };
    (mesh.positions, mesh.normals, mesh.indices, metrics)
}
