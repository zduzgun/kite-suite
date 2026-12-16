use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::sync::OnceLock;
use std::time::Instant;

use kite_proto::{
    MdAlignMode, MdAnalysisReport, MdAnalyzeRequest, MdExportKind, MdFrameMetricPoint,
    MdHBondOccupancy, MdMetalCoordinationSeries, MdMetalDonorOccupancy, MdRmsfPoint,
};

use crate::error::MdError;
use crate::topology::{AtomRole, MdTopology};
use crate::trajectory::TrajectoryIndex;

const SHRAKE_RUPLEY_POINTS: usize = 92;
const SPATIAL_CELL_ANGSTROM: f32 = 6.0;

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

fn invert_3x3(m: &[f32; 9]) -> Option<[[f64; 3]; 3]> {
    let a = [
        [f64::from(m[0]), f64::from(m[1]), f64::from(m[2])],
        [f64::from(m[3]), f64::from(m[4]), f64::from(m[5])],
        [f64::from(m[6]), f64::from(m[7]), f64::from(m[8])],
    ];
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if det.abs() < 1.0e-6 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [
            c00 * inv_det,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_det,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_det,
        ],
        [
            c01 * inv_det,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_det,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_det,
        ],
        [
            c02 * inv_det,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_det,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_det,
        ],
    ])
}

#[inline]
fn min_image_shift(diff: [f64; 3], box_mat: &[f32; 9], inv: &[[f64; 3]; 3]) -> [f64; 3] {
    // Rows of box_mat are lattice vectors a, b, c; fractional coords f = diff * inv
    let f0 = diff[0] * inv[0][0] + diff[1] * inv[1][0] + diff[2] * inv[2][0];
    let f1 = diff[0] * inv[0][1] + diff[1] * inv[1][1] + diff[2] * inv[2][1];
    let f2 = diff[0] * inv[0][2] + diff[1] * inv[1][2] + diff[2] * inv[2][2];
    let s0 = f0.round();
    let s1 = f1.round();
    let s2 = f2.round();
    if s0 == 0.0 && s1 == 0.0 && s2 == 0.0 {
        return [0.0, 0.0, 0.0];
    }
    [
        -(s0 * f64::from(box_mat[0]) + s1 * f64::from(box_mat[3]) + s2 * f64::from(box_mat[6])),
        -(s0 * f64::from(box_mat[1]) + s1 * f64::from(box_mat[4]) + s2 * f64::from(box_mat[7])),
        -(s0 * f64::from(box_mat[2]) + s1 * f64::from(box_mat[5]) + s2 * f64::from(box_mat[8])),
    ]
}

/// Unwraps contiguous chains/ligands across periodic box boundaries and centers molecules around the receptor anchor.
pub fn unwrap_pbc_solute_coords(
    topo: &MdTopology,
    coords: &mut [f32],
    box_mat: Option<[f32; 9]>,
) {
    let Some(bm) = box_mat else {
        return;
    };
    let Some(inv) = invert_3x3(&bm) else {
        return;
    };
    if topo.solute_atoms.is_empty() {
        return;
    }

    // Group solute indices by molecule identity: protein/nucleic by chain, ligand by res, metals individually
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut group_map: BTreeMap<(u8, String, i32), usize> = BTreeMap::new();
    for (idx, a) in topo.solute_atoms.iter().enumerate() {
        let key = match a.role {
            AtomRole::Protein | AtomRole::Nucleic => (0, a.chain.clone(), 0),
            AtomRole::Ligand => (1, format!("{}:{}", a.chain, a.res_name), a.res_seq),
            AtomRole::Metal => (2, a.chain.clone(), idx as i32),
            AtomRole::Solvent => (3, a.chain.clone(), a.res_seq),
        };
        if let Some(&gid) = group_map.get(&key) {
            groups[gid].push(idx);
        } else {
            let gid = groups.len();
            group_map.insert(key, gid);
            groups.push(vec![idx]);
        }
    }

    // 1. Sequential intra-molecular unwrap
    for g in &groups {
        for pair in g.windows(2) {
            let prev = pair[0];
            let curr = pair[1];
            let diff = [
                f64::from(coords[curr * 3] - coords[prev * 3]),
                f64::from(coords[curr * 3 + 1] - coords[prev * 3 + 1]),
                f64::from(coords[curr * 3 + 2] - coords[prev * 3 + 2]),
            ];
            let shift = min_image_shift(diff, &bm, &inv);
            if shift[0] != 0.0 || shift[1] != 0.0 || shift[2] != 0.0 {
                coords[curr * 3] = (f64::from(coords[curr * 3]) + shift[0]) as f32;
                coords[curr * 3 + 1] = (f64::from(coords[curr * 3 + 1]) + shift[1]) as f32;
                coords[curr * 3 + 2] = (f64::from(coords[curr * 3 + 2]) + shift[2]) as f32;
            }
        }
    }

    // 2. Shift whole groups to nearest periodic image of the protein anchor
    let anchor_idx = topo
        .ca_indices
        .first()
        .copied()
        .or_else(|| topo.protein_indices.first().copied())
        .unwrap_or(0);
    let anchor = [
        f64::from(coords[anchor_idx * 3]),
        f64::from(coords[anchor_idx * 3 + 1]),
        f64::from(coords[anchor_idx * 3 + 2]),
    ];

    for g in &groups {
        if g.is_empty() {
            continue;
        }
        let mut c = [0.0f64; 3];
        for &idx in g {
            c[0] += f64::from(coords[idx * 3]);
            c[1] += f64::from(coords[idx * 3 + 1]);
            c[2] += f64::from(coords[idx * 3 + 2]);
        }
        let n = g.len() as f64;
        c[0] /= n;
        c[1] /= n;
        c[2] /= n;
        let diff = [c[0] - anchor[0], c[1] - anchor[1], c[2] - anchor[2]];
        let shift = min_image_shift(diff, &bm, &inv);
        if shift[0] != 0.0 || shift[1] != 0.0 || shift[2] != 0.0 {
            for &idx in g {
                coords[idx * 3] = (f64::from(coords[idx * 3]) + shift[0]) as f32;
                coords[idx * 3 + 1] = (f64::from(coords[idx * 3 + 1]) + shift[1]) as f32;
                coords[idx * 3 + 2] = (f64::from(coords[idx * 3 + 2]) + shift[2]) as f32;
            }
        }
    }
}

fn solve_symmetric_4x4_max_eigenvector(mut a: [[f64; 4]; 4]) -> [f64; 4] {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        for (p, row) in a.iter().enumerate().take(3) {
            for &val in row.iter().skip(p + 1) {
                max_off = max_off.max(val.abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..3 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..4 {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r][p] = new_rp;
                        a[p][r] = new_rp;
                        a[r][q] = new_rq;
                        a[q][r] = new_rq;
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut best_col = 0usize;
    let mut best_val = a[0][0];
    for (c, row) in a.iter().enumerate().skip(1) {
        if row[c] > best_val {
            best_val = row[c];
            best_col = c;
        }
    }
    [v[0][best_col], v[1][best_col], v[2][best_col], v[3][best_col]]
}

/// Solves exact proper Horn quaternion Kabsch rotation mapping `coords[fit_indices]` onto `ref_coords[fit_indices]`.
pub fn kabsch_transform_in_place(
    ref_coords: &[f32],
    coords: &mut [f32],
    fit_indices: &[usize],
) -> bool {
    if fit_indices.len() < 3 {
        return false;
    }
    let n = fit_indices.len() as f64;
    let mut rc = [0.0f64; 3];
    let mut mc = [0.0f64; 3];
    for &idx in fit_indices {
        let o = idx * 3;
        rc[0] += f64::from(ref_coords[o]);
        rc[1] += f64::from(ref_coords[o + 1]);
        rc[2] += f64::from(ref_coords[o + 2]);
        mc[0] += f64::from(coords[o]);
        mc[1] += f64::from(coords[o + 1]);
        mc[2] += f64::from(coords[o + 2]);
    }
    rc[0] /= n;
    rc[1] /= n;
    rc[2] /= n;
    mc[0] /= n;
    mc[1] /= n;
    mc[2] /= n;

    let mut h = [[0.0f64; 3]; 3];
    for &idx in fit_indices {
        let o = idx * 3;
        let mx = f64::from(coords[o]) - mc[0];
        let my = f64::from(coords[o + 1]) - mc[1];
        let mz = f64::from(coords[o + 2]) - mc[2];
        let rx = f64::from(ref_coords[o]) - rc[0];
        let ry = f64::from(ref_coords[o + 1]) - rc[1];
        let rz = f64::from(ref_coords[o + 2]) - rc[2];

        h[0][0] += mx * rx;
        h[0][1] += mx * ry;
        h[0][2] += mx * rz;
        h[1][0] += my * rx;
        h[1][1] += my * ry;
        h[1][2] += my * rz;
        h[2][0] += mz * rx;
        h[2][1] += mz * ry;
        h[2][2] += mz * rz;
    }

    let sxx = h[0][0];
    let sxy = h[0][1];
    let sxz = h[0][2];
    let syx = h[1][0];
    let syy = h[1][1];
    let syz = h[1][2];
    let szx = h[2][0];
    let szy = h[2][1];
    let szz = h[2][2];

    let k = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    let q = solve_symmetric_4x4_max_eigenvector(k);
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if norm <= 1e-12 {
        return false;
    }
    let w = q[0] / norm;
    let x = q[1] / norm;
    let y = q[2] / norm;
    let z = q[3] / norm;

    let r = [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ];

    let t = [
        rc[0] - (r[0][0] * mc[0] + r[0][1] * mc[1] + r[0][2] * mc[2]),
        rc[1] - (r[1][0] * mc[0] + r[1][1] * mc[1] + r[1][2] * mc[2]),
        rc[2] - (r[2][0] * mc[0] + r[2][1] * mc[1] + r[2][2] * mc[2]),
    ];

    for p in coords.as_chunks_mut::<3>().0 {
        let px = f64::from(p[0]);
        let py = f64::from(p[1]);
        let pz = f64::from(p[2]);
        p[0] = (r[0][0] * px + r[0][1] * py + r[0][2] * pz + t[0]) as f32;
        p[1] = (r[1][0] * px + r[1][1] * py + r[1][2] * pz + t[1]) as f32;
        p[2] = (r[2][0] * px + r[2][1] * py + r[2][2] * pz + t[2]) as f32;
    }

    true
}

pub fn align_indices_for_mode(topo: &MdTopology, mode: MdAlignMode) -> &[usize] {
    match mode {
        MdAlignMode::None => &[],
        MdAlignMode::Ca => {
            if topo.ca_indices.len() >= 3 {
                &topo.ca_indices
            } else if topo.backbone_indices.len() >= 3 {
                &topo.backbone_indices
            } else {
                &topo.protein_indices
            }
        }
        MdAlignMode::Backbone => {
            if topo.backbone_indices.len() >= 3 {
                &topo.backbone_indices
            } else if topo.ca_indices.len() >= 3 {
                &topo.ca_indices
            } else {
                &topo.protein_indices
            }
        }
    }
}

pub fn compute_rmsd_subset(a: &[f32], b: &[f32], indices: &[usize]) -> Option<f32> {
    if indices.is_empty() {
        return None;
    }
    let mut sum_sq = 0.0f64;
    for &idx in indices {
        let o = idx * 3;
        let dx = f64::from(a[o] - b[o]);
        let dy = f64::from(a[o + 1] - b[o + 1]);
        let dz = f64::from(a[o + 2] - b[o + 2]);
        sum_sq += dx * dx + dy * dy + dz * dz;
    }
    Some((sum_sq / (indices.len() as f64)).sqrt() as f32)
}

pub fn atomic_mass_amu(elem: &str) -> f64 {
    match elem.trim().to_ascii_uppercase().as_str() {
        "H" | "D" => 1.008,
        "C" => 12.011,
        "N" => 14.007,
        "O" => 15.999,
        "F" => 18.998,
        "NA" => 22.990,
        "MG" => 24.305,
        "P" => 30.974,
        "S" => 32.060,
        "CL" => 35.450,
        "K" => 39.098,
        "CA" => 40.078,
        "MN" => 54.938,
        "FE" => 55.845,
        "CO" => 58.933,
        "NI" => 58.693,
        "CU" => 63.546,
        "ZN" => 65.380,
        "SE" => 78.971,
        "BR" => 79.904,
        "I" => 126.904,
        _ => 12.011,
    }
}

/// Computes mass-weighted radius of gyration matching `gmx gyrate` / `MDAnalysis.radius_of_gyration()`.
pub fn compute_mass_weighted_rg_subset(coords: &[f32], indices: &[usize], masses: &[f64]) -> f32 {
    if indices.is_empty() {
        return 0.0;
    }
    let mut com = [0.0f64; 3];
    let mut total_mass = 0.0f64;
    for &idx in indices {
        let m = masses.get(idx).copied().unwrap_or(12.011).max(1e-6);
        let o = idx * 3;
        com[0] += m * f64::from(coords[o]);
        com[1] += m * f64::from(coords[o + 1]);
        com[2] += m * f64::from(coords[o + 2]);
        total_mass += m;
    }
    if total_mass <= 1e-12 {
        return 0.0;
    }
    com[0] /= total_mass;
    com[1] /= total_mass;
    com[2] /= total_mass;

    let mut mr2 = 0.0f64;
    for &idx in indices {
        let m = masses.get(idx).copied().unwrap_or(12.011).max(1e-6);
        let o = idx * 3;
        let dx = f64::from(coords[o]) - com[0];
        let dy = f64::from(coords[o + 1]) - com[1];
        let dz = f64::from(coords[o + 2]) - com[2];
        mr2 += m * (dx * dx + dy * dy + dz * dz);
    }
    (mr2 / total_mass).sqrt() as f32
}

pub fn compute_rg_subset(coords: &[f32], indices: &[usize]) -> f32 {
    if indices.is_empty() {
        return 0.0;
    }
    let mut mean = [0.0f64; 3];
    for &idx in indices {
        let o = idx * 3;
        mean[0] += f64::from(coords[o]);
        mean[1] += f64::from(coords[o + 1]);
        mean[2] += f64::from(coords[o + 2]);
    }
    let n = indices.len() as f64;
    mean[0] /= n;
    mean[1] /= n;
    mean[2] /= n;

    let mut rg2 = 0.0f64;
    for &idx in indices {
        let o = idx * 3;
        let dx = f64::from(coords[o]) - mean[0];
        let dy = f64::from(coords[o + 1]) - mean[1];
        let dz = f64::from(coords[o + 2]) - mean[2];
        rg2 += dx * dx + dy * dy + dz * dz;
    }
    (rg2 / n).sqrt() as f32
}

fn fibonacci_sphere_92() -> &'static [[f32; 3]; SHRAKE_RUPLEY_POINTS] {
    static PTS: OnceLock<[[f32; 3]; SHRAKE_RUPLEY_POINTS]> = OnceLock::new();
    PTS.get_or_init(|| {
        let mut pts = [[0.0f32; 3]; SHRAKE_RUPLEY_POINTS];
        let golden = PI * (3.0 - 5.0_f64.sqrt());
        for (i, slot) in pts.iter_mut().enumerate() {
            let y = 1.0 - (2.0 * (i as f64 + 0.5)) / (SHRAKE_RUPLEY_POINTS as f64);
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden * (i as f64);
            *slot = [(theta.cos() * r) as f32, y as f32, (theta.sin() * r) as f32];
        }
        pts
    })
}

#[derive(Clone, Copy)]
struct SasaSphere {
    x: f32,
    y: f32,
    z: f32,
    r: f32,
}

struct SpatialGrid {
    inv_cell: f32,
    cells: HashMap<(i32, i32, i32), std::ops::Range<usize>>,
    atom_indices: Vec<usize>,
}

impl SpatialGrid {
    fn build(atoms: &[SasaSphere], cell_size: f32) -> Self {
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
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                for cz in z0..=z1 {
                    if let Some(range) = self.cells.get(&(cx, cy, cz)) {
                        out.extend_from_slice(&self.atom_indices[range.clone()]);
                    }
                }
            }
        }
    }
}

fn compute_protein_sasa_pair(
    topo: &MdTopology,
    coords: &[f32],
    probe: f32,
) -> (f32, Option<f32>) {
    let prot_spheres: Vec<SasaSphere> = topo
        .protein_indices
        .iter()
        .map(|&idx| SasaSphere {
            x: coords[idx * 3],
            y: coords[idx * 3 + 1],
            z: coords[idx * 3 + 2],
            r: vdw_radius(&topo.solute_atoms[idx].elem),
        })
        .collect();
    let lig_spheres: Vec<SasaSphere> = topo
        .ligand_indices
        .iter()
        .map(|&idx| SasaSphere {
            x: coords[idx * 3],
            y: coords[idx * 3 + 1],
            z: coords[idx * 3 + 2],
            r: vdw_radius(&topo.solute_atoms[idx].elem),
        })
        .collect();

    if prot_spheres.is_empty() {
        return (0.0, None);
    }

    let pts = fibonacci_sphere_92();
    let prot_grid = SpatialGrid::build(&prot_spheres, SPATIAL_CELL_ANGSTROM);
    let lig_grid = (!lig_spheres.is_empty()).then(|| SpatialGrid::build(&lig_spheres, SPATIAL_CELL_ANGSTROM));
    let mut prot_nbrs = Vec::with_capacity(64);
    let mut lig_nbrs = Vec::with_capacity(32);

    let mut total_sasa = 0.0f64;
    let mut holo_sasa = 0.0f64;

    for (i, a) in prot_spheres.iter().enumerate() {
        let ri = a.r + probe;
        let search_r = ri + 2.0 + probe;
        prot_grid.collect_within(a.x, a.y, a.z, search_r, &mut prot_nbrs);
        prot_nbrs.retain(|&j| {
            if j == i {
                return false;
            }
            let b = prot_spheres[j];
            let max_d = ri + b.r + probe;
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let dz = b.z - a.z;
            dx * dx + dy * dy + dz * dz < max_d * max_d
        });

        lig_nbrs.clear();
        if let Some(lg) = &lig_grid {
            lg.collect_within(a.x, a.y, a.z, search_r, &mut lig_nbrs);
            lig_nbrs.retain(|&lj| {
                let b = lig_spheres[lj];
                let max_d = ri + b.r + probe;
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let dz = b.z - a.z;
                dx * dx + dy * dy + dz * dz < max_d * max_d
            });
        }

        let mut apo_exposed = 0usize;
        let mut holo_exposed = 0usize;
        for pt in pts {
            let sx = a.x + ri * pt[0];
            let sy = a.y + ri * pt[1];
            let sz = a.z + ri * pt[2];

            let mut occ = false;
            for &j in &prot_nbrs {
                let b = prot_spheres[j];
                let rj = b.r + probe;
                let dx = sx - b.x;
                let dy = sy - b.y;
                let dz = sz - b.z;
                if dx * dx + dy * dy + dz * dz < rj * rj - 1.0e-5 {
                    occ = true;
                    break;
                }
            }
            if !occ {
                apo_exposed += 1;
                if !lig_nbrs.is_empty() {
                    let mut lig_occ = false;
                    for &lj in &lig_nbrs {
                        let b = lig_spheres[lj];
                        let rl = b.r + probe;
                        let dx = sx - b.x;
                        let dy = sy - b.y;
                        let dz = sz - b.z;
                        if dx * dx + dy * dy + dz * dz < rl * rl - 1.0e-5 {
                            lig_occ = true;
                            break;
                        }
                    }
                    if !lig_occ {
                        holo_exposed += 1;
                    }
                } else {
                    holo_exposed += 1;
                }
            }
        }

        let full_area = 4.0 * PI * f64::from(ri) * f64::from(ri);
        total_sasa += full_area * (apo_exposed as f64 / SHRAKE_RUPLEY_POINTS as f64);
        holo_sasa += full_area * (holo_exposed as f64 / SHRAKE_RUPLEY_POINTS as f64);
    }

    let buried = if lig_spheres.is_empty() {
        None
    } else {
        Some((total_sasa - holo_sasa).max(0.0) as f32)
    };
    (total_sasa as f32, buried)
}

/// Runs streaming quantitative MD analytics over `[start_frame..end_frame]` in O(atoms) memory.
pub fn analyze_trajectory(
    session_id: &str,
    topo: &MdTopology,
    traj: &TrajectoryIndex,
    req: &MdAnalyzeRequest,
) -> Result<MdAnalysisReport, MdError> {
    let t0 = Instant::now();
    if traj.frame_count == 0 {
        return Err(MdError::InvalidInput("trajectory contains 0 frames".into()));
    }
    let ref_frame = req.reference_frame.min(traj.frame_count - 1);
    let start_frame = req.start_frame.min(traj.frame_count - 1);
    let end_frame = req
        .end_frame
        .map(|e| e.min(traj.frame_count))
        .unwrap_or(traj.frame_count)
        .max(start_frame + 1);
    let stride = req.stride.max(1);

    let frame_indices: Vec<usize> = (start_frame..end_frame).step_by(stride).collect();
    if frame_indices.is_empty() {
        return Err(MdError::InvalidInput("no frames selected by stride/range".into()));
    }

    // Prepare unwrapped reference coordinates
    let raw_ref = traj.read_raw_frame(ref_frame)?;
    let mut ref_solute = topo.slice_solute_coords(&raw_ref.coords_angstrom)?;
    unwrap_pbc_solute_coords(topo, &mut ref_solute, raw_ref.box_angstrom);

    let fit_indices = align_indices_for_mode(topo, req.align_mode);
    let rmsd_backbone_indices = if !topo.backbone_indices.is_empty() {
        &topo.backbone_indices
    } else if !topo.ca_indices.is_empty() {
        &topo.ca_indices
    } else {
        &topo.protein_indices
    };
    let rg_indices = if !topo.protein_indices.is_empty() {
        &topo.protein_indices
    } else {
        &topo.ca_indices
    };

    let solute_masses: Vec<f64> = topo
        .solute_atoms
        .iter()
        .map(|a| atomic_mass_amu(&a.elem))
        .collect();

    // Precompute bonded heavy antecedents per solute atom for directional H-bond filtering.
    let n_solute = topo.solute_atoms.len();
    let mut polar_heavy_antecedents: Vec<Vec<usize>> = vec![Vec::new(); n_solute];
    for r in &topo.residues {
        for &ai in &r.atom_solute_indices {
            if !matches!(topo.solute_atoms[ai].elem.as_str(), "N" | "O" | "S") {
                continue;
            }
            let ao = ai * 3;
            for &bi in &r.atom_solute_indices {
                if ai == bi || topo.solute_atoms[bi].elem == "H" {
                    continue;
                }
                let bo = bi * 3;
                let dx = ref_solute[ao] - ref_solute[bo];
                let dy = ref_solute[ao + 1] - ref_solute[bo + 1];
                let dz = ref_solute[ao + 2] - ref_solute[bo + 2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if (0.20..=3.80).contains(&d2) {
                    polar_heavy_antecedents[ai].push(bi);
                }
            }
        }
    }
    if !topo.ligand_indices.is_empty() {
        for &ai in &topo.ligand_polar_indices {
            let ao = ai * 3;
            for &bi in &topo.ligand_indices {
                if ai == bi || topo.solute_atoms[bi].elem == "H" {
                    continue;
                }
                let bo = bi * 3;
                let dx = ref_solute[ao] - ref_solute[bo];
                let dy = ref_solute[ao + 1] - ref_solute[bo + 1];
                let dz = ref_solute[ao + 2] - ref_solute[bo + 2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if (0.20..=3.80).contains(&d2) {
                    polar_heavy_antecedents[ai].push(bi);
                }
            }
        }
    }

    let md_atom_da_flags = |idx: usize| -> (bool, bool) {
        let a = &topo.solute_atoms[idx];
        if a.role == AtomRole::Protein {
            let an = a.name.trim().to_ascii_uppercase();
            let rn = a.res_name.trim().to_ascii_uppercase();
            let can_donate = !matches!(an.as_str(), "O" | "OXT" | "OD1" | "OD2" | "OE1" | "OE2")
                && !(an == "N" && rn == "PRO");
            let can_accept = !matches!(an.as_str(), "N" | "NZ" | "NE" | "NH1" | "NH2" | "NE1" | "ND2" | "NE2")
                || matches!((rn.as_str(), an.as_str()), ("SER", "OG") | ("THR", "OG1") | ("TYR", "OH") | ("HIS" | "HID" | "HIE" | "HIP", "ND1" | "NE2"));
            return (can_donate, can_accept);
        }
        (true, true)
    };

    // Determine evenly spaced indices within frame_indices for SASA sampling
    let sasa_max = req.sasa_max_samples.max(1);
    let mut sasa_mask = vec![false; frame_indices.len()];
    if req.compute_sasa {
        if frame_indices.len() <= sasa_max {
            sasa_mask.fill(true);
        } else {
            let n_m1 = (frame_indices.len() - 1) as f64;
            let k_m1 = (sasa_max - 1).max(1) as f64;
            for k in 0..sasa_max {
                let pos = ((k as f64 / k_m1) * n_m1).round() as usize;
                sasa_mask[pos.min(frame_indices.len() - 1)] = true;
            }
        }
    }

    // Streaming RMSF accumulators (shifted by ref_solute to prevent catastrophic cancellation)
    let res_ca_refs: Vec<(usize, [f64; 3])> = topo
        .residues
        .iter()
        .enumerate()
        .filter_map(|(ri, r)| {
            let ca = r.ca_solute_idx?;
            let o = ca * 3;
            Some((
                ri,
                [
                    f64::from(ref_solute[o]),
                    f64::from(ref_solute[o + 1]),
                    f64::from(ref_solute[o + 2]),
                ],
            ))
        })
        .collect();
    let mut res_dx_sum = vec![[0.0f64; 3]; topo.residues.len()];
    let mut res_dx2_sum = vec![0.0f64; topo.residues.len()];

    // H-bond accumulators: (a_solute_idx, b_solute_idx) -> (sum_dist, count)
    let has_lig_polar = !topo.ligand_polar_indices.is_empty();
    let hbond_cut2 = req.hbond_cutoff_angstrom * req.hbond_cutoff_angstrom;
    let metal_cut2 = req.metal_cutoff_angstrom * req.metal_cutoff_angstrom;
    let mut hbond_accum: BTreeMap<(usize, usize), (f64, usize)> = BTreeMap::new();

    // Metal donor accumulators: metal_solute_idx -> (donor_solute_idx -> (sum, min, max, count))
    let mut metal_cn_series: Vec<Vec<u32>> = vec![Vec::with_capacity(frame_indices.len()); topo.metal_indices.len()];
    let mut metal_donor_accum: Vec<BTreeMap<usize, (f64, f32, f32, usize)>> =
        vec![BTreeMap::new(); topo.metal_indices.len()];
    let candidate_donors: Vec<usize> = topo
        .solute_atoms
        .iter()
        .enumerate()
        .filter_map(|(idx, a)| {
            matches!(a.role, AtomRole::Protein | AtomRole::Nucleic | AtomRole::Ligand)
                .then_some(())
                .and(matches!(a.elem.as_str(), "N" | "O" | "S").then_some(idx))
        })
        .collect();

    let mut frames_out = Vec::with_capacity(frame_indices.len());
    let mut pos_in_list = 0usize;

    let mut sum_bb_rmsd = 0.0f64;
    let mut max_bb_rmsd = 0.0f32;
    let mut sum_lig_rmsd = 0.0f64;
    let mut max_lig_rmsd = 0.0f32;
    let mut lig_rmsd_count = 0usize;
    let mut sum_rg = 0.0f64;
    let mut sum_sasa = 0.0f64;
    let mut sasa_count = 0usize;
    let mut sum_buried = 0.0f64;
    let mut buried_count = 0usize;

    let mut frame_idx_map = HashMap::with_capacity(frame_indices.len());
    for (pos, &f_idx) in frame_indices.iter().enumerate() {
        frame_idx_map.insert(f_idx, pos);
    }

    traj.stream_frames(&frame_indices, |raw| {
        let mut coords = topo.slice_solute_coords(&raw.coords_angstrom)?;
        unwrap_pbc_solute_coords(topo, &mut coords, raw.box_angstrom);
        if !fit_indices.is_empty() {
            kabsch_transform_in_place(&ref_solute, &mut coords, fit_indices);
        }

        let bb_rmsd = compute_rmsd_subset(&ref_solute, &coords, rmsd_backbone_indices).unwrap_or(0.0);
        let lig_rmsd = compute_rmsd_subset(&ref_solute, &coords, &topo.ligand_indices);
        let rg = compute_mass_weighted_rg_subset(&coords, rg_indices, &solute_masses);

        sum_bb_rmsd += f64::from(bb_rmsd);
        max_bb_rmsd = max_bb_rmsd.max(bb_rmsd);
        if let Some(lr) = lig_rmsd {
            sum_lig_rmsd += f64::from(lr);
            max_lig_rmsd = max_lig_rmsd.max(lr);
            lig_rmsd_count += 1;
        }
        sum_rg += f64::from(rg);

        for &(ri, rref) in &res_ca_refs {
            if let Some(ca) = topo.residues[ri].ca_solute_idx {
                let o = ca * 3;
                let dx = f64::from(coords[o]) - rref[0];
                let dy = f64::from(coords[o + 1]) - rref[1];
                let dz = f64::from(coords[o + 2]) - rref[2];
                res_dx_sum[ri][0] += dx;
                res_dx_sum[ri][1] += dy;
                res_dx_sum[ri][2] += dz;
                res_dx2_sum[ri] += dx * dx + dy * dy + dz * dz;
            }
        }

        let (total_sasa, buried_sasa) = if sasa_mask[pos_in_list] {
            let (ts, bs) = compute_protein_sasa_pair(topo, &coords, 1.4);
            sum_sasa += f64::from(ts);
            sasa_count += 1;
            if let Some(b) = bs {
                sum_buried += f64::from(b);
                buried_count += 1;
            }
            (Some(ts), bs)
        } else {
            (None, None)
        };

        let passes_md_hbond_geom = |ai: usize, bi: usize, frame_coords: &[f32]| -> bool {
            let (da, aa) = md_atom_da_flags(ai);
            let (db, ab) = md_atom_da_flags(bi);
            if !((da && ab) || (db && aa)) {
                return false;
            }
            let check_dir = |donor: usize, acc: usize| -> bool {
                let ants = &polar_heavy_antecedents[donor];
                if ants.is_empty() {
                    return true;
                }
                let doff = donor * 3;
                let aoff = acc * 3;
                let mut rx = 0.0f64;
                let mut ry = 0.0f64;
                let mut rz = 0.0f64;
                for &r_idx in ants {
                    let ro = r_idx * 3;
                    rx += f64::from(frame_coords[ro] - frame_coords[doff]);
                    ry += f64::from(frame_coords[ro + 1] - frame_coords[doff + 1]);
                    rz += f64::from(frame_coords[ro + 2] - frame_coords[doff + 2]);
                }
                let rlen = (rx * rx + ry * ry + rz * rz).sqrt();
                let ax = f64::from(frame_coords[aoff] - frame_coords[doff]);
                let ay = f64::from(frame_coords[aoff + 1] - frame_coords[doff + 1]);
                let az = f64::from(frame_coords[aoff + 2] - frame_coords[doff + 2]);
                let alen = (ax * ax + ay * ay + az * az).sqrt();
                if rlen <= 1e-6 || alen <= 1e-6 {
                    return true;
                }
                let cos_ang = (rx * ax + ry * ay + rz * az) / (rlen * alen);
                cos_ang <= 0.0
            };
            (da && ab && check_dir(ai, bi)) || (db && aa && check_dir(bi, ai))
        };

        // H-bond count + occupancy
        let mut hbond_count = 0u32;
        if has_lig_polar {
            for &pi in &topo.protein_polar_indices {
                let po = pi * 3;
                for &li in &topo.ligand_polar_indices {
                    let lo = li * 3;
                    let dx = coords[po] - coords[lo];
                    let dy = coords[po + 1] - coords[lo + 1];
                    let dz = coords[po + 2] - coords[lo + 2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= hbond_cut2 && passes_md_hbond_geom(pi, li, &coords) {
                        hbond_count += 1;
                        let entry = hbond_accum.entry((pi, li)).or_insert((0.0, 0));
                        entry.0 += f64::from(d2.sqrt());
                        entry.1 += 1;
                    }
                }
            }
        } else {
            // Apo trajectory: non-local protein polar contacts (>= 4 residues apart)
            for (idx_a, &pa) in topo.protein_polar_indices.iter().enumerate() {
                let ra = &topo.solute_atoms[pa];
                let ao = pa * 3;
                for &pb in &topo.protein_polar_indices[idx_a + 1..] {
                    let rb = &topo.solute_atoms[pb];
                    if ra.chain == rb.chain && (ra.res_seq - rb.res_seq).abs() < 4 {
                        continue;
                    }
                    let bo = pb * 3;
                    let dx = coords[ao] - coords[bo];
                    let dy = coords[ao + 1] - coords[bo + 1];
                    let dz = coords[ao + 2] - coords[bo + 2];
                    if dx.abs() > req.hbond_cutoff_angstrom
                        || dy.abs() > req.hbond_cutoff_angstrom
                        || dz.abs() > req.hbond_cutoff_angstrom
                    {
                        continue;
                    }
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 <= hbond_cut2 && passes_md_hbond_geom(pa, pb, &coords) {
                        hbond_count += 1;
                        let entry = hbond_accum.entry((pa, pb)).or_insert((0.0, 0));
                        entry.0 += f64::from(d2.sqrt());
                        entry.1 += 1;
                    }
                }
            }
        }

        // Metal coordination tracking
        let mut metal_coord_total = 0u32;
        for (mi, &m_idx) in topo.metal_indices.iter().enumerate() {
            let mo = m_idx * 3;
            let mut cn = 0u32;
            for &di in &candidate_donors {
                let d_o = di * 3;
                let dx = coords[mo] - coords[d_o];
                let dy = coords[mo + 1] - coords[d_o + 1];
                let dz = coords[mo + 2] - coords[d_o + 2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 <= metal_cut2 {
                    let dist = d2.sqrt();
                    cn += 1;
                    let entry = metal_donor_accum[mi]
                        .entry(di)
                        .or_insert((0.0, f32::INFINITY, 0.0, 0));
                    entry.0 += f64::from(dist);
                    entry.1 = entry.1.min(dist);
                    entry.2 = entry.2.max(dist);
                    entry.3 += 1;
                }
            }
            metal_cn_series[mi].push(cn);
            metal_coord_total += cn;
        }

        frames_out.push(MdFrameMetricPoint {
            frame_index: raw.frame_index,
            step: raw.step,
            time_ps: raw.time_ps,
            backbone_rmsd_angstrom: bb_rmsd,
            ligand_rmsd_angstrom: lig_rmsd,
            rg_angstrom: rg,
            total_sasa_angstrom2: total_sasa,
            buried_sasa_angstrom2: buried_sasa,
            hbond_count,
            metal_coord_count: metal_coord_total,
        });
        pos_in_list += 1;
        Ok(())
    })?;

    let n_analyzed = frames_out.len();
    let n_f64 = n_analyzed as f64;

    let rmsf: Vec<MdRmsfPoint> = topo
        .residues
        .iter()
        .enumerate()
        .filter(|(_, r)| r.ca_solute_idx.is_some())
        .map(|(ri, r)| {
            let mx = res_dx_sum[ri][0] / n_f64;
            let my = res_dx_sum[ri][1] / n_f64;
            let mz = res_dx_sum[ri][2] / n_f64;
            let mean_sq = res_dx2_sum[ri] / n_f64;
            let var = (mean_sq - (mx * mx + my * my + mz * mz)).max(0.0);
            MdRmsfPoint {
                chain: r.chain.clone(),
                res_seq: r.res_seq,
                res_name: r.res_name.clone(),
                code1: r.code1.clone(),
                rmsf_angstrom: var.sqrt() as f32,
                is_pocket: r.is_pocket,
            }
        })
        .collect();

    let mut hbonds: Vec<MdHBondOccupancy> = hbond_accum
        .into_iter()
        .map(|((ai, bi), (dist_sum, count))| {
            let a = &topo.solute_atoms[ai];
            let b = &topo.solute_atoms[bi];
            let partner_label = if has_lig_polar {
                format!("{}:{}:{}", b.res_name, b.chain, b.res_seq)
            } else {
                format!("{} {}:{}", b.res_name, b.chain, b.res_seq)
            };
            MdHBondOccupancy {
                protein_chain: a.chain.clone(),
                protein_res_seq: a.res_seq,
                protein_res_name: a.res_name.clone(),
                protein_atom: a.name.clone(),
                partner_label,
                partner_atom: b.name.clone(),
                is_ligand_contact: has_lig_polar,
                occupancy_pct: ((count as f64 / n_f64) * 100.0) as f32,
                mean_distance_angstrom: (dist_sum / (count.max(1) as f64)) as f32,
                active_frames: count,
                total_frames: n_analyzed,
            }
        })
        .collect();
    hbonds.sort_by(|a, b| {
        b.occupancy_pct
            .total_cmp(&a.occupancy_pct)
            .then_with(|| a.mean_distance_angstrom.total_cmp(&b.mean_distance_angstrom))
    });
    hbonds.truncate(60);

    let metals: Vec<MdMetalCoordinationSeries> = topo
        .metal_indices
        .iter()
        .enumerate()
        .map(|(mi, &m_idx)| {
            let ma = &topo.solute_atoms[m_idx];
            let cn_vec = &metal_cn_series[mi];
            let mean_cn = if cn_vec.is_empty() {
                0.0
            } else {
                cn_vec.iter().map(|&c| f64::from(c)).sum::<f64>() / (cn_vec.len() as f64)
            } as f32;
            let mut donors: Vec<MdMetalDonorOccupancy> = metal_donor_accum[mi]
                .iter()
                .map(|(&di, &(dist_sum, min_d, max_d, count))| {
                    let da = &topo.solute_atoms[di];
                    MdMetalDonorOccupancy {
                        donor_label: format!("{} {}:{}", da.res_name, da.chain, da.res_seq),
                        donor_atom: da.name.clone(),
                        occupancy_pct: ((count as f64 / n_f64) * 100.0) as f32,
                        mean_distance_angstrom: (dist_sum / (count.max(1) as f64)) as f32,
                        min_distance_angstrom: min_d,
                        max_distance_angstrom: max_d,
                    }
                })
                .collect();
            donors.sort_by(|a, b| b.occupancy_pct.total_cmp(&a.occupancy_pct));
            MdMetalCoordinationSeries {
                metal_label: format!("{}:{}:{}", ma.res_name, ma.chain, ma.res_seq),
                element: ma.elem.clone(),
                mean_coord_number: mean_cn,
                coord_numbers: cn_vec.clone(),
                donors,
            }
        })
        .collect();

    Ok(MdAnalysisReport {
        session_id: session_id.to_string(),
        align_mode: req.align_mode,
        reference_frame: ref_frame,
        analyzed_frames: n_analyzed,
        total_frames: traj.frame_count,
        stride,
        mean_backbone_rmsd_angstrom: (sum_bb_rmsd / n_f64) as f32,
        max_backbone_rmsd_angstrom: max_bb_rmsd,
        mean_ligand_rmsd_angstrom: (lig_rmsd_count > 0)
            .then_some((sum_lig_rmsd / lig_rmsd_count.max(1) as f64) as f32),
        max_ligand_rmsd_angstrom: (lig_rmsd_count > 0).then_some(max_lig_rmsd),
        mean_rg_angstrom: (sum_rg / n_f64) as f32,
        mean_sasa_angstrom2: (sasa_count > 0)
            .then_some((sum_sasa / sasa_count.max(1) as f64) as f32),
        mean_buried_sasa_angstrom2: (buried_count > 0)
            .then_some((sum_buried / buried_count.max(1) as f64) as f32),
        compute_ms: t0.elapsed().as_millis().min(u128::from(u32::MAX)) as u32,
        frames: frames_out,
        rmsf,
        hbonds,
        metals,
    })
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Serializes an [`MdAnalysisReport`] table into RFC-4180 CSV bytes.
pub fn export_md_csv(
    report: &MdAnalysisReport,
    kind: MdExportKind,
) -> (String, String, Vec<u8>) {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(4096);
    let suffix = match kind {
        MdExportKind::TimeSeries => {
            out.push_str(
                "frame_index,step,time_ps,backbone_rmsd_angstrom,ligand_rmsd_angstrom,rg_angstrom,total_sasa_angstrom2,buried_sasa_angstrom2,hbond_count,metal_coord_count\r\n",
            );
            for f in &report.frames {
                let _ = write!(
                    out,
                    "{},{},{:.4},{:.4},{},{:.4},{},{},{},{}\r\n",
                    f.frame_index,
                    f.step,
                    f.time_ps,
                    f.backbone_rmsd_angstrom,
                    f.ligand_rmsd_angstrom.map(|v| format!("{v:.4}")).unwrap_or_default(),
                    f.rg_angstrom,
                    f.total_sasa_angstrom2.map(|v| format!("{v:.2}")).unwrap_or_default(),
                    f.buried_sasa_angstrom2.map(|v| format!("{v:.2}")).unwrap_or_default(),
                    f.hbond_count,
                    f.metal_coord_count,
                );
            }
            "timeseries"
        }
        MdExportKind::Rmsf => {
            out.push_str("chain,res_seq,res_name,code1,rmsf_angstrom,is_pocket\r\n");
            for r in &report.rmsf {
                let _ = write!(
                    out,
                    "{},{},{},{},{:.4},{}\r\n",
                    csv_escape(&r.chain),
                    r.res_seq,
                    csv_escape(&r.res_name),
                    csv_escape(&r.code1),
                    r.rmsf_angstrom,
                    r.is_pocket,
                );
            }
            "rmsf"
        }
        MdExportKind::Contacts => {
            out.push_str(
                "kind,protein_chain,protein_res_seq,protein_res_name,protein_atom,partner_label,partner_atom,is_ligand_contact,occupancy_pct,mean_distance_angstrom,active_frames,total_frames\r\n",
            );
            for h in &report.hbonds {
                let _ = write!(
                    out,
                    "hbond,{},{},{},{},{},{},{},{:.2},{:.3},{},{}\r\n",
                    csv_escape(&h.protein_chain),
                    h.protein_res_seq,
                    csv_escape(&h.protein_res_name),
                    csv_escape(&h.protein_atom),
                    csv_escape(&h.partner_label),
                    csv_escape(&h.partner_atom),
                    h.is_ligand_contact,
                    h.occupancy_pct,
                    h.mean_distance_angstrom,
                    h.active_frames,
                    h.total_frames,
                );
            }
            for m in &report.metals {
                for d in &m.donors {
                    let _ = write!(
                        out,
                        "metal,,,{},{},{},{},,{:.2},{:.3},,\r\n",
                        csv_escape(&m.metal_label),
                        csv_escape(&m.element),
                        csv_escape(&d.donor_label),
                        csv_escape(&d.donor_atom),
                        d.occupancy_pct,
                        d.mean_distance_angstrom,
                    );
                }
            }
            "contacts"
        }
    };

    let filename = format!("{}_{suffix}.csv", report.session_id);
    (filename, "text/csv; charset=utf-8".to_string(), out.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_weighted_rg_differs_from_unweighted_on_unequal_masses() {
        // Light atom (C=12.011) at x=-10, heavy atom (Zn=65.38) at x=+10 -> COM shifts toward Zn, reducing Rg
        let coords = [-10.0_f32, 0.0, 0.0, 10.0, 0.0, 0.0];
        let indices = [0usize, 1usize];
        let masses = [atomic_mass_amu("C"), atomic_mass_amu("ZN")];
        let unweighted = compute_rg_subset(&coords, &indices);
        let weighted = compute_mass_weighted_rg_subset(&coords, &indices, &masses);
        assert!((unweighted - 10.0).abs() < 1e-4);
        let m1 = masses[0];
        let m2 = masses[1];
        let expected_weighted = ((400.0 * m1 * m2) / ((m1 + m2) * (m1 + m2))).sqrt() as f32;
        assert!(
            (weighted - expected_weighted).abs() < 1e-4 && weighted < unweighted,
            "mass-weighted Rg ({weighted}) must match analytical formula ({expected_weighted})"
        );
    }
}
