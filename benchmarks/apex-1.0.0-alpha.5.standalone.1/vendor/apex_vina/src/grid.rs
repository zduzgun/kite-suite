//! Fast precalculated `r^2` Vina pair tables (`factor = 32`, `cutoff = 8.0 A`),
//! atom-centric 3D Trilinear Affinity Grid Cache (`0.375 A` spacing), and exact
//! intermolecular / intramolecular Vina scoring.

use crate::box_json::DockingBox;
use crate::prep::{sub3, Conf, PreparedLigand, ReceptorAtom, TreeScratch};
use crate::xs::{
    curl_energy_and_grad, curl_scalar, eval_pair_energy_and_deriv, eval_pair_unweighted,
    scale_by_torsions, AtomXs, UnweightedTerms, CUTOFF, CUTOFF_SQ, NUM_XS_ALL,
};

pub const GRID_SPACING: f64 = 0.375;
const INV_GRID_SPACING: f64 = 1.0 / GRID_SPACING;
const AUTHENTIC_V: f64 = 1000.0;
const INTRA_CURL_V: f64 = 1000.0;
const OUT_SLOPE: f64 = 100.0;
const OUT_QUAD: f64 = 400.0;

const R2_FACTOR: f64 = 32.0;
const R2_TABLE_LEN: usize = 2049; // 64.0 * 32.0 + 1

/// Precalculated 1D `r^2` lookup table (`r^2 in [0, 64]`, `factor = 32`) for all `19 x 19` XS pairs.
pub struct PrecalcTables {
    energy: Vec<[f32; R2_TABLE_LEN]>,
}

impl PrecalcTables {
    pub fn new() -> Self {
        let mut energy = vec![[0.0f32; R2_TABLE_LEN]; NUM_XS_ALL * NUM_XS_ALL];
        for i in 0..NUM_XS_ALL {
            let ti = AtomXs::from_index(i).unwrap();
            for j in i..NUM_XS_ALL {
                let tj = AtomXs::from_index(j).unwrap();
                let mut row = [0.0f32; R2_TABLE_LEN];
                for k in 0..R2_TABLE_LEN {
                    let r2 = (k as f64) / R2_FACTOR;
                    if r2 < CUTOFF_SQ {
                        let r = r2.sqrt();
                        let (e, _) = eval_pair_energy_and_deriv(ti, tj, r);
                        row[k] = e as f32;
                    }
                }
                energy[i * NUM_XS_ALL + j] = row;
                energy[j * NUM_XS_ALL + i] = row;
            }
        }
        Self { energy }
    }

    #[inline]
    pub fn lookup_energy(&self, ti: AtomXs, tj: AtomXs, r2: f64) -> f32 {
        if r2 >= CUTOFF_SQ {
            return 0.0;
        }
        let s = r2 * R2_FACTOR;
        let idx = s as usize;
        if idx + 1 >= R2_TABLE_LEN {
            return 0.0;
        }
        let frac = (s - (idx as f64)) as f32;
        let row = &self.energy[ti.index() * NUM_XS_ALL + tj.index()];
        let e0 = row[idx];
        e0 + frac * (row[idx + 1] - e0)
    }
}

struct SingleTypeGrid {
    data: Vec<f32>,
}

pub struct GridCache {
    pub origin: [f64; 3],
    pub upper: [f64; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    type_grids: [Option<SingleTypeGrid>; NUM_XS_ALL],
}

impl GridCache {
    pub fn build(
        dbox: &DockingBox,
        receptor: &[ReceptorAtom],
        ligand: &PreparedLigand,
        precalc: &PrecalcTables,
        num_threads: usize,
    ) -> Self {
        // Pad grid by `1.5 A` beyond nominal box on each side so local BFGS excursions stay smoothly gridded,
        // while keeping strict box bounds `[box_min, box_max]` for random seeding and out-of-box restoring force.
        let box_min = dbox.min_corner();
        let box_max = dbox.max_corner();
        let pad = 1.5;
        let origin = [box_min[0] - pad, box_min[1] - pad, box_min[2] - pad];
        let span = [
            (box_max[0] - box_min[0]) + 2.0 * pad,
            (box_max[1] - box_min[1]) + 2.0 * pad,
            (box_max[2] - box_min[2]) + 2.0 * pad,
        ];
        let nx = ((span[0] * INV_GRID_SPACING).ceil() as usize + 1).max(2);
        let ny = ((span[1] * INV_GRID_SPACING).ceil() as usize + 1).max(2);
        let nz = ((span[2] * INV_GRID_SPACING).ceil() as usize + 1).max(2);
        let upper = [
            origin[0] + ((nx - 1) as f64) * GRID_SPACING,
            origin[1] + ((ny - 1) as f64) * GRID_SPACING,
            origin[2] + ((nz - 1) as f64) * GRID_SPACING,
        ];

        let mut needed = [false; NUM_XS_ALL];
        for a in &ligand.heavy_atoms {
            needed[a.xs.index()] = true;
        }
        let active_types: Vec<AtomXs> = (0..NUM_XS_ALL)
            .filter_map(|i| needed[i].then(|| AtomXs::from_index(i).unwrap()))
            .collect();

        let mut built: Vec<(usize, SingleTypeGrid)> = Vec::with_capacity(active_types.len());
        let workers = num_threads.max(1).min(active_types.len().max(1));

        if workers <= 1 || active_types.len() <= 1 {
            for &lt in &active_types {
                let g = Self::build_single_type_grid(lt, origin, nx, ny, nz, receptor, precalc);
                built.push((lt.index(), g));
            }
        } else {
            let chunk_size = active_types.len().div_ceil(workers);
            std::thread::scope(|s| {
                let mut handles = Vec::new();
                for chunk in active_types.chunks(chunk_size) {
                    handles.push(s.spawn(move || {
                        let mut sub = Vec::with_capacity(chunk.len());
                        for &lt in chunk {
                            let g = Self::build_single_type_grid(
                                lt, origin, nx, ny, nz, receptor, precalc,
                            );
                            sub.push((lt.index(), g));
                        }
                        sub
                    }));
                }
                for h in handles {
                    if let Ok(sub) = h.join() {
                        built.extend(sub);
                    }
                }
            });
        }

        let mut type_grids: [Option<SingleTypeGrid>; NUM_XS_ALL] = std::array::from_fn(|_| None);
        for (idx, g) in built {
            type_grids[idx] = Some(g);
        }

        Self {
            origin,
            upper,
            nx,
            ny,
            nz,
            type_grids,
        }
    }

    fn build_single_type_grid(
        lig_xs: AtomXs,
        origin: [f64; 3],
        nx: usize,
        ny: usize,
        nz: usize,
        receptor: &[ReceptorAtom],
        precalc: &PrecalcTables,
    ) -> SingleTypeGrid {
        let total = nx * ny * nz;
        let mut data = vec![0.0f32; total];
        let stride_z = nx * ny;
        let stride_y = nx;

        // Atom-centric `8.0 A` sphere splat: touches only grid points within `r < 8.0 A` of each receptor atom.
        for ra in receptor {
            let rx = ra.xyz[0];
            let ry = ra.xyz[1];
            let rz = ra.xyz[2];

            let ix_lo = (((rx - CUTOFF - origin[0]) * INV_GRID_SPACING).ceil() as isize).max(0) as usize;
            let ix_hi = (((rx + CUTOFF - origin[0]) * INV_GRID_SPACING).floor() as isize)
                .min((nx as isize) - 1);
            if ix_hi < ix_lo as isize {
                continue;
            }
            let iy_lo = (((ry - CUTOFF - origin[1]) * INV_GRID_SPACING).ceil() as isize).max(0) as usize;
            let iy_hi = (((ry + CUTOFF - origin[1]) * INV_GRID_SPACING).floor() as isize)
                .min((ny as isize) - 1);
            if iy_hi < iy_lo as isize {
                continue;
            }
            let iz_lo = (((rz - CUTOFF - origin[2]) * INV_GRID_SPACING).ceil() as isize).max(0) as usize;
            let iz_hi = (((rz + CUTOFF - origin[2]) * INV_GRID_SPACING).floor() as isize)
                .min((nz as isize) - 1);
            if iz_hi < iz_lo as isize {
                continue;
            }

            let ix_hi = ix_hi as usize;
            let iy_hi = iy_hi as usize;
            let iz_hi = iz_hi as usize;

            let row = &precalc.energy[lig_xs.index() * NUM_XS_ALL + ra.xs.index()];

            for iz in iz_lo..=iz_hi {
                let gz = origin[2] + (iz as f64) * GRID_SPACING;
                let dz2 = (gz - rz) * (gz - rz);
                let rem_y = CUTOFF_SQ - dz2;
                if rem_y <= 0.0 {
                    continue;
                }
                let z_base = iz * stride_z;
                for iy in iy_lo..=iy_hi {
                    let gy = origin[1] + (iy as f64) * GRID_SPACING;
                    let dy2 = (gy - ry) * (gy - ry);
                    let rem_x = rem_y - dy2;
                    if rem_x <= 0.0 {
                        continue;
                    }
                    let yz_base = z_base + iy * stride_y;
                    let dx_max = rem_x.sqrt();
                    let sub_x_lo = (((rx - dx_max - origin[0]) * INV_GRID_SPACING).ceil() as isize)
                        .max(ix_lo as isize) as usize;
                    let sub_x_hi = (((rx + dx_max - origin[0]) * INV_GRID_SPACING).floor() as isize)
                        .min(ix_hi as isize);
                    if sub_x_hi < sub_x_lo as isize {
                        continue;
                    }
                    let sub_x_hi = sub_x_hi as usize;
                    let mut gx = origin[0] + (sub_x_lo as f64) * GRID_SPACING - rx;
                    for ix in sub_x_lo..=sub_x_hi {
                        let r2 = dz2 + dy2 + gx * gx;
                        if r2 < CUTOFF_SQ {
                            let s = r2 * R2_FACTOR;
                            let tidx = s as usize;
                            let frac = (s - (tidx as f64)) as f32;
                            let e0 = row[tidx];
                            data[yz_base + ix] += e0 + frac * (row[tidx + 1] - e0);
                        }
                        gx += GRID_SPACING;
                    }
                }
            }
        }

        // Apply Vina's grid positive-clash curl (`authentic_v = 1000.0`).
        let v = AUTHENTIC_V as f32;
        for val in &mut data {
            if *val > 0.0 {
                *val = (*val * v) / (v + *val);
            }
        }

        SingleTypeGrid { data }
    }

    /// Evaluates trilinearly interpolated grid energy and Cartesian gradient `(E, [dE/dx, dE/dy, dE/dz])`
    /// for a single ligand heavy atom of type `xs` at `pos`, including smooth out-of-box restoring penalty
    /// relative to `dbox`.
    #[inline]
    pub fn eval_atom_and_grad(
        &self,
        xs: AtomXs,
        pos: [f64; 3],
        box_min: [f64; 3],
        box_max: [f64; 3],
    ) -> (f64, [f64; 3]) {
        let mut pen_e = 0.0;
        let mut pen_g = [0.0; 3];

        // Soft box confinement outside user's nominal search box `[box_min, box_max]`:
        for a in 0..3 {
            if pos[a] < box_min[a] {
                let d = box_min[a] - pos[a];
                pen_e += OUT_SLOPE * d + 0.5 * OUT_QUAD * d * d;
                pen_g[a] -= OUT_SLOPE + OUT_QUAD * d;
            } else if pos[a] > box_max[a] {
                let d = pos[a] - box_max[a];
                pen_e += OUT_SLOPE * d + 0.5 * OUT_QUAD * d * d;
                pen_g[a] += OUT_SLOPE + OUT_QUAD * d;
            }
        }

        let Some(grid) = &self.type_grids[xs.index()] else {
            return (pen_e, pen_g);
        };

        // Clamp lookup coordinate smoothly inside `[origin, upper - eps]`:
        let eps = 1e-7;
        let cx = pos[0].clamp(self.origin[0], self.upper[0] - eps);
        let cy = pos[1].clamp(self.origin[1], self.upper[1] - eps);
        let cz = pos[2].clamp(self.origin[2], self.upper[2] - eps);

        let sx = (cx - self.origin[0]) * INV_GRID_SPACING;
        let sy = (cy - self.origin[1]) * INV_GRID_SPACING;
        let sz = (cz - self.origin[2]) * INV_GRID_SPACING;

        let i0 = (sx as usize).min(self.nx - 2);
        let j0 = (sy as usize).min(self.ny - 2);
        let k0 = (sz as usize).min(self.nz - 2);

        let mx = sx - (i0 as f64);
        let my = sy - (j0 as f64);
        let mz = sz - (k0 as f64);
        let ox = 1.0 - mx;
        let oy = 1.0 - my;
        let oz = 1.0 - mz;

        let stride_y = self.nx;
        let stride_z = self.nx * self.ny;
        let base = k0 * stride_z + j0 * stride_y + i0;

        let f000 = grid.data[base] as f64;
        let f100 = grid.data[base + 1] as f64;
        let f010 = grid.data[base + stride_y] as f64;
        let f110 = grid.data[base + stride_y + 1] as f64;
        let f001 = grid.data[base + stride_z] as f64;
        let f101 = grid.data[base + stride_z + 1] as f64;
        let f011 = grid.data[base + stride_z + stride_y] as f64;
        let f111 = grid.data[base + stride_z + stride_y + 1] as f64;

        let c00 = f000 * ox + f100 * mx;
        let c10 = f010 * ox + f110 * mx;
        let c01 = f001 * ox + f101 * mx;
        let c11 = f011 * ox + f111 * mx;

        let c0 = c00 * oy + c10 * my;
        let c1 = c01 * oy + c11 * my;
        let e_grid = c0 * oz + c1 * mz;

        // Analytical partial derivatives of trilinear interpolant (zeroed along clamped axes):
        let gx = if pos[0] >= self.origin[0] && pos[0] <= self.upper[0] {
            let d00 = f100 - f000;
            let d10 = f110 - f010;
            let d01 = f101 - f001;
            let d11 = f111 - f011;
            ((d00 * oy + d10 * my) * oz + (d01 * oy + d11 * my) * mz) * INV_GRID_SPACING
        } else {
            0.0
        };
        let gy = if pos[1] >= self.origin[1] && pos[1] <= self.upper[1] {
            ((c10 - c00) * oz + (c11 - c01) * mz) * INV_GRID_SPACING
        } else {
            0.0
        };
        let gz = if pos[2] >= self.origin[2] && pos[2] <= self.upper[2] {
            (c1 - c0) * INV_GRID_SPACING
        } else {
            0.0
        };

        (
            e_grid + pen_e,
            [gx + pen_g[0], gy + pen_g[1], gz + pen_g[2]],
        )
    }
}

/// Evaluates grid-accelerated total energy (`E_inter_grid + E_intra`) and `(6 + M)` generalized gradient `grad_out`.
pub fn eval_conf_and_grad(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    conf: &Conf,
    scratch: &mut TreeScratch,
    grad_out: &mut [f64],
) -> f64 {
    lig.forward_kinematics(conf, scratch);

    let box_min = dbox.min_corner();
    let box_max = dbox.max_corner();
    let mut total_e = 0.0;

    for (i, ha) in lig.heavy_atoms.iter().enumerate() {
        let (e_i, g_i) = grid.eval_atom_and_grad(ha.xs, scratch.heavy_xyz[i], box_min, box_max);
        total_e += e_i;
        scratch.atom_forces[i] = g_i;
    }

    // Intramolecular heavy-atom pairs (`>= 4` covalent bonds, distinct rigid segments)
    for pair in &lig.intra_pairs {
        let pa = scratch.heavy_xyz[pair.a];
        let pb = scratch.heavy_xyz[pair.b];
        let diff = sub3(pa, pb);
        let r2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
        if r2 >= CUTOFF_SQ {
            continue;
        }
        let r = r2.sqrt();
        let (mut e_pair, de_dr) =
            eval_pair_energy_and_deriv(lig.heavy_atoms[pair.a].xs, lig.heavy_atoms[pair.b].xs, r);
        let mut g_pair = if r > 1e-6 {
            let s = de_dr / r;
            [diff[0] * s, diff[1] * s, diff[2] * s]
        } else {
            // Coincident steric overlap fallback push
            [-20.0, 0.0, 0.0]
        };
        curl_energy_and_grad(&mut e_pair, &mut g_pair, INTRA_CURL_V);
        total_e += e_pair;
        scratch.atom_forces[pair.a][0] += g_pair[0];
        scratch.atom_forces[pair.a][1] += g_pair[1];
        scratch.atom_forces[pair.a][2] += g_pair[2];
        scratch.atom_forces[pair.b][0] -= g_pair[0];
        scratch.atom_forces[pair.b][1] -= g_pair[1];
        scratch.atom_forces[pair.b][2] -= g_pair[2];
    }

    lig.backward_derivatives(scratch, grad_out);
    total_e
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExactPoseScore {
    pub inter_unweighted: UnweightedTerms,
    pub inter_energy_curled: f64,
    pub intra_energy_curled: f64,
    pub affinity_kcal_mol: f64,
}

/// Evaluates exact pairwise Vina intermolecular & intramolecular energies (`r < 8.0 A`) for `heavy_xyz`.
pub fn eval_exact_pose(
    lig: &PreparedLigand,
    receptor: &[ReceptorAtom],
    heavy_xyz: &[[f64; 3]],
) -> ExactPoseScore {
    let mut terms = UnweightedTerms::default();
    let mut inter_curled = 0.0;

    for (i, ha) in lig.heavy_atoms.iter().enumerate() {
        let p = heavy_xyz[i];
        let mut atom_e = 0.0;
        for ra in receptor {
            let d = sub3(p, ra.xyz);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 >= CUTOFF_SQ {
                continue;
            }
            let r = r2.sqrt();
            let t = eval_pair_unweighted(ha.xs, ra.xs, r);
            terms.gauss1 += t.gauss1;
            terms.gauss2 += t.gauss2;
            terms.repulsion += t.repulsion;
            terms.hydrophobic += t.hydrophobic;
            terms.hbond += t.hbond;
            atom_e += t.weighted_sum();
        }
        inter_curled += curl_scalar(atom_e, AUTHENTIC_V);
    }

    let mut intra_curled = 0.0;
    for pair in &lig.intra_pairs {
        let d = sub3(heavy_xyz[pair.a], heavy_xyz[pair.b]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 >= CUTOFF_SQ {
            continue;
        }
        let r = r2.sqrt();
        let (e, _) =
            eval_pair_energy_and_deriv(lig.heavy_atoms[pair.a].xs, lig.heavy_atoms[pair.b].xs, r);
        intra_curled += curl_scalar(e, INTRA_CURL_V);
    }

    let affinity_kcal_mol = scale_by_torsions(inter_curled, lig.num_active_torsions);
    ExactPoseScore {
        inter_unweighted: terms,
        inter_energy_curled: inter_curled,
        intra_energy_curled: intra_curled,
        affinity_kcal_mol,
    }
}
