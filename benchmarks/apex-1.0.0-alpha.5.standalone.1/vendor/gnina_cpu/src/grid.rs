//! Grid cache, non-cache spatial pocket evaluator, and exact Vina scoring for both
//! shipped `vendor/apex_vina` semantics and upstream `gnina v1.3.3` (`cache.cpp` / `non_cache.cpp`).

use crate::box_json::DockingBox;
use crate::prep::{sub3, Conf, PreparedLigand, ReceptorAtom, TreeScratch};
use crate::xs::{
    curl_energy_and_grad, curl_scalar, eval_pair_energy_and_deriv, eval_pair_unweighted,
    scale_by_torsions, AtomXs, UnweightedTerms, CUTOFF, CUTOFF_SQ, NUM_XS_ALL,
};

pub const GRID_SPACING: f64 = 0.375;
const INV_GRID_SPACING: f64 = 1.0 / GRID_SPACING;
pub const AUTHENTIC_V: f64 = 1000.0;
pub const HUNT_CAP_V: f64 = 10.0;
const INTRA_CURL_V: f64 = 1000.0;
const OUT_SLOPE: f64 = 100.0;
const OUT_QUAD: f64 = 400.0;
const UPSTREAM_CACHE_SLOPE: f32 = 1_000.0;

const R2_FACTOR: f64 = 32.0;
const R2_TABLE_LEN: usize = 2049; // 64.0 * 32.0 + 1
const NATIVE_TABLE_LEN: usize = 2051; // ceil(cutoff squared * 32) + 3

/// Precalculated 1D `r^2` lookup table (`r^2 in [0, 64]`, `factor = 32`) for all `19 x 19` XS pairs,
/// storing both `E(r^2)` and `dor(r^2) = (1/r) * dE/dr` (`precalculate_element` in `gnina`).
pub struct PrecalcTables {
    pub energy: Vec<[f32; R2_TABLE_LEN]>,
    pub dor: Vec<[f32; R2_TABLE_LEN]>,
    native: std::sync::Arc<[NativePair]>,
}

struct NativePair {
    smooth: Vec<f32>,
    fast: Vec<f32>,
    dor: Vec<f32>,
}

impl NativePair {
    fn new(a: AtomXs, b: AtomXs, radii: &[f32]) -> Self {
        let smooth: Vec<_> = radii.iter().map(|&r| native_pair_energy(a, b, r)).collect();
        let fast = smooth.iter().enumerate().map(|(i, &e)| {
            (smooth.get(i + 1).copied().unwrap_or(0.0) + e) / 2.0
        }).collect();
        let mut dor = vec![0.0; radii.len()];
        for i in 1..radii.len() - 1 {
            let width = radii[i + 1] - radii[i - 1];
            dor[i] = (smooth[i + 1] - smooth[i - 1]) / (width * radii[i]);
        }
        Self { smooth, fast, dor }
    }

    #[inline]
    fn eval_deriv(&self, r2: f32) -> (f32, f32) {
        let scaled = r2 * 32.0;
        let i = scaled as usize;
        let rem = scaled - i as f32;
        (self.smooth[i] + rem * (self.smooth[i + 1] - self.smooth[i]),
         self.dor[i] + rem * (self.dor[i + 1] - self.dor[i]))
    }
}

// GNINA v1.3.3: everything.h and weighted_terms.cpp (Apache-2.0).
// In particular, the lookup table includes samples beyond the evaluation cutoff.
#[inline]
fn native_pair_energy(a: AtomXs, b: AtomXs, r: f32) -> f32 {
    let optimal = a.vdw_radius() as f32 + b.vdw_radius() as f32;
    let d = r - optimal;
    let x = d / 0.5;
    let y = (r - (optimal + 3.0)) / 2.0;
    let repulsion = if d > 0.0 { 0.0 } else { d * d };
    let hydrophobic = if a.is_hydrophobic() && b.is_hydrophobic() {
        (1.5 - d).clamp(0.0, 1.0)
    } else { 0.0 };
    let hydrogen = if crate::xs::pair_hbond_possible(a, b) {
        (d / -0.7).clamp(0.0, 1.0)
    } else { 0.0 };
    -0.035579 * crate::native_math::exp(-(x * x))
        + -0.005156 * crate::native_math::exp(-(y * y))
        + 0.840245 * repulsion
        + -0.035069 * hydrophobic
        + -0.587439 * hydrogen
}

#[inline]
fn curl_native(energy: &mut f32, deriv: &mut [f32; 3], cap: f32) {
    if *energy > 0.0 {
        let scale = cap / (cap + *energy);
        *energy *= scale;
        let square = scale * scale;
        for component in deriv { *component *= square; }
    }
}

pub(crate) fn native_grid_axes(dbox: &DockingBox) -> ([f64; 3], [usize; 3]) {
    let mut origin = [0.0; 3];
    let dimensions = std::array::from_fn(|axis| {
        let bins = ((dbox.size[axis] as f32) / 0.375).ceil() as usize;
        let span = bins as f32 * 0.375;
        origin[axis] = ((dbox.center[axis] as f32) - span / 2.0) as f64;
        bins + 1
    });
    (origin, dimensions)
}

fn native_factors(origin: [f32; 3], dims: [usize; 3]) -> [f32; 3] {
    std::array::from_fn(|a| {
        let count = (dims[a] - 1) as f32;
        let end = origin[a] + 0.375 * count;
        count / (end - origin[a])
    })
}

impl PrecalcTables {
    pub fn new() -> Self {
        let mut energy = vec![[0.0f32; R2_TABLE_LEN]; NUM_XS_ALL * NUM_XS_ALL];
        let mut dor = vec![[0.0f32; R2_TABLE_LEN]; NUM_XS_ALL * NUM_XS_ALL];
        for i in 0..NUM_XS_ALL {
            let ti = AtomXs::from_index(i).unwrap();
            for j in i..NUM_XS_ALL {
                let tj = AtomXs::from_index(j).unwrap();
                let mut row_e = [0.0f32; R2_TABLE_LEN];
                let mut row_d = [0.0f32; R2_TABLE_LEN];
                for k in 0..R2_TABLE_LEN {
                    let r2 = (k as f64) / R2_FACTOR;
                    if r2 < CUTOFF_SQ {
                        let r = r2.sqrt();
                        let (e, de_dr) = eval_pair_energy_and_deriv(ti, tj, r);
                        row_e[k] = e as f32;
                        row_d[k] = if r > 1e-6 { (de_dr / r) as f32 } else { 0.0 };
                    }
                }
                energy[i * NUM_XS_ALL + j] = row_e;
                energy[j * NUM_XS_ALL + i] = row_e;
                dor[i * NUM_XS_ALL + j] = row_d;
                dor[j * NUM_XS_ALL + i] = row_d;
            }
        }
        let radii: Vec<f32> = (0..NATIVE_TABLE_LEN).map(|i| (i as f32 / 32.0).sqrt()).collect();
        let native = (0..NUM_XS_ALL).flat_map(|a| {
            let radii = &radii;
            (0..NUM_XS_ALL).map(move |b| NativePair::new(
                AtomXs::from_index(a).unwrap(), AtomXs::from_index(b).unwrap(), radii,
            ))
        }).collect::<Vec<_>>().into();
        Self { energy, dor, native }
    }

    #[inline]
    fn native_pair(&self, a: AtomXs, b: AtomXs) -> &NativePair {
        &self.native[a.index() * NUM_XS_ALL + b.index()]
    }

    #[inline]
    pub fn lookup_energy(&self, ti: AtomXs, tj: AtomXs, r2: f64) -> f64 {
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
        (e0 + frac * (row[idx + 1] - e0)) as f64
    }

    #[inline]
    pub fn lookup_energy_and_dor(&self, ti: AtomXs, tj: AtomXs, r2: f64) -> (f64, f64) {
        if r2 >= CUTOFF_SQ {
            return (0.0, 0.0);
        }
        let s = r2 * R2_FACTOR;
        let idx = s as usize;
        if idx + 1 >= R2_TABLE_LEN {
            return (0.0, 0.0);
        }
        let frac = (s - (idx as f64)) as f32;
        let pair = ti.index() * NUM_XS_ALL + tj.index();
        let re = &self.energy[pair];
        let rd = &self.dor[pair];
        let e = re[idx] + frac * (re[idx + 1] - re[idx]);
        let d = rd[idx] + frac * (rd[idx + 1] - rd[idx]);
        (e as f64, d as f64)
    }
}

struct SingleTypeGrid {
    data: Vec<f32>,
    uncurled: Option<Vec<f32>>,
}

/// Affinity grid cache supporting both:
/// - `pre_curled = true`: exact shipped `vendor/apex_vina` grid (`pad = 1.5 A`, `authentic_v = 1000` baked into corners).
/// - `pre_curled = false`: exact upstream `gnina v1.3.3` `cache.cpp` grid (`[box_min, box_min + n*0.375]`, uncurled corners,
///   per-atom `curl(e, deriv, v)` applied after trilinear interpolation so `hunt_cap = 10` and `authentic_v = 1000` share one grid).
pub struct GridCache {
    pub origin: [f64; 3],
    pub upper: [f64; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub pre_curled: bool,
    native_factors: [f32; 3],
    native_pairs: std::sync::Arc<[NativePair]>,
    type_grids: [Option<SingleTypeGrid>; NUM_XS_ALL],
}

impl GridCache {
    pub fn build_shipped(
        dbox: &DockingBox,
        receptor: &[ReceptorAtom],
        ligand: &PreparedLigand,
        precalc: &PrecalcTables,
        num_threads: usize,
    ) -> Self {
        Self::build_shipped_with_hunt(dbox, receptor, ligand, precalc, num_threads, false)
    }

    pub fn build_shipped_with_hunt(
        dbox: &DockingBox,
        receptor: &[ReceptorAtom],
        ligand: &PreparedLigand,
        precalc: &PrecalcTables,
        num_threads: usize,
        keep_uncurled: bool,
    ) -> Self {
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
        Self::build_inner(origin, nx, ny, nz, true, keep_uncurled, receptor, ligand, precalc, num_threads)
    }

    pub fn build_upstream(
        dbox: &DockingBox,
        receptor: &[ReceptorAtom],
        ligand: &PreparedLigand,
        precalc: &PrecalcTables,
        num_threads: usize,
    ) -> Self {
        // Matches `grid_dims` setup in `gninasrc/main/main.cpp`:
        // `n = sz(ceil(span / granularity))`, `n + 1` grid points starting at `center - 0.5 * real_span`.
        let (origin, dims) = native_grid_axes(dbox);
        Self::build_inner(
            origin,
            dims[0],
            dims[1],
            dims[2],
            false,
            false,
            receptor,
            ligand,
            precalc,
            num_threads,
        )
    }

    fn build_inner(
        origin: [f64; 3],
        nx: usize,
        ny: usize,
        nz: usize,
        pre_curled: bool,
        keep_uncurled: bool,
        receptor: &[ReceptorAtom],
        ligand: &PreparedLigand,
        precalc: &PrecalcTables,
        num_threads: usize,
    ) -> Self {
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
                let g = Self::build_single_type_grid(
                    lt, origin, nx, ny, nz, pre_curled, keep_uncurled, receptor, precalc,
                );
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
                                lt, origin, nx, ny, nz, pre_curled, keep_uncurled, receptor, precalc,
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
            pre_curled,
            native_factors: native_factors(origin.map(|v| v as f32), [nx, ny, nz]),
            native_pairs: precalc.native.clone(),
            type_grids,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_single_type_grid(
        lig_xs: AtomXs,
        origin: [f64; 3],
        nx: usize,
        ny: usize,
        nz: usize,
        pre_curled: bool,
        keep_uncurled: bool,
        receptor: &[ReceptorAtom],
        precalc: &PrecalcTables,
    ) -> SingleTypeGrid {
        if !pre_curled {
            return Self::build_native_type_grid(lig_xs, origin, [nx, ny, nz], receptor, precalc);
        }
        let total = nx * ny * nz;
        let mut data = vec![0.0f32; total];
        let stride_z = nx * ny;
        let stride_y = nx;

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

        let uncurled = keep_uncurled.then(|| data.clone());
        if pre_curled {
            let v = AUTHENTIC_V as f32;
            for val in &mut data {
                if *val > 0.0 {
                    *val = (*val * v) / (v + *val);
                }
            }
        }

        SingleTypeGrid { data, uncurled }
    }

    fn build_native_type_grid(
        lig_xs: AtomXs,
        origin: [f64; 3],
        dims: [usize; 3],
        receptor: &[ReceptorAtom],
        precalc: &PrecalcTables,
    ) -> SingleTypeGrid {
        let origin = origin.map(|v| v as f32);
        let inverse = native_factors(origin, dims).map(|v| 1.0 / v);
        let axis: [Vec<f32>; 3] = std::array::from_fn(|a| {
            (0..dims[a]).map(|i| origin[a] + inverse[a] * i as f32).collect()
        });
        let [nx, ny, nz] = dims;
        let mut data = vec![0.0f32; nx * ny * nz];
        // A receptor-order scatter preserves the float accumulation order at each node.
        for atom in receptor {
            let p = atom.xyz.map(|v| v as f32);
            let limits: [(usize, usize); 3] = std::array::from_fn(|a| {
                (axis[a].partition_point(|&v| v < p[a] - 8.0001),
                 axis[a].partition_point(|&v| v <= p[a] + 8.0001))
            });
            let row = &precalc.native_pair(atom.xs, lig_xs).fast;
            for z in limits[2].0..limits[2].1 {
                let dz = p[2] - axis[2][z];
                for y in limits[1].0..limits[1].1 {
                    let dy = p[1] - axis[1][y];
                    let offset = (z * ny + y) * nx;
                    if dy * dy + dz * dz > 64.0 { continue; }
                    for x in limits[0].0..limits[0].1 {
                        let dx = p[0] - axis[0][x];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 <= 64.0 {
                            data[offset + x] += row[(32.0 * r2) as usize];
                        }
                    }
                }
            }
        }
        SingleTypeGrid { data, uncurled: None }
    }

    /// Exact shipped `vendor/apex_vina` atom evaluation (`pre_curled = true`).
    #[inline]
    pub fn eval_atom_and_grad_shipped(
        &self,
        xs: AtomXs,
        pos: [f64; 3],
        box_min: [f64; 3],
        box_max: [f64; 3],
    ) -> (f64, [f64; 3]) {
        self.eval_atom_and_grad_shipped_with_cap(xs, pos, box_min, box_max, None)
    }

    #[inline]
    fn eval_atom_and_grad_shipped_with_cap(
        &self,
        xs: AtomXs,
        pos: [f64; 3],
        box_min: [f64; 3],
        box_max: [f64; 3],
        hunt_cap: Option<f64>,
    ) -> (f64, [f64; 3]) {
        let mut pen_e = 0.0;
        let mut pen_g = [0.0; 3];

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

        let data = if hunt_cap.is_some() {
            grid.uncurled.as_deref().expect("uncurled hunt grid")
        } else {
            &grid.data
        };
        let (mut e_grid, gx, gy, gz) = self.trilinear_interp_and_grad(data, pos);
        let mut deriv = [gx, gy, gz];
        if let Some(cap) = hunt_cap {
            curl_energy_and_grad(&mut e_grid, &mut deriv, cap);
        }
        (e_grid + pen_e, [deriv[0] + pen_g[0], deriv[1] + pen_g[1], deriv[2] + pen_g[2]])
    }

    /// Exact upstream `gnina v1.3.3` `grid::evaluate` (`grid.cpp` + `curl.h`):
    /// Trilinear interpolation on uncurled grid, `curl(e, deriv, curl_v)` on the interpolated value,
    /// and linear `slope = 1e6` out-of-bounds penalty outside `[origin, upper]`.
    #[inline]
    pub fn eval_atom_and_grad_upstream(
        &self,
        xs: AtomXs,
        pos: [f64; 3],
        curl_v: f64,
    ) -> (f64, [f64; 3]) {
        let grid = self.type_grids[xs.index()].as_ref().expect("active XS grid");
        let dims = [self.nx, self.ny, self.nz];
        let origin = self.origin.map(|v| v as f32);
        let factors = self.native_factors;
        let mut miss = [0.0f32; 3];
        let mut region = [0.0f32; 3];
        let mut bin = [0; 3];
        let [x, y, z] = std::array::from_fn(|a| {
            let s = (pos[a] as f32 - origin[a]) * factors[a];
            let last = (dims[a] - 1) as f32;
            if s < 0.0 {
                miss[a] = -s;
                region[a] = -1.0;
                0.0
            } else if s >= last {
                miss[a] = s - last;
                region[a] = 1.0;
                bin[a] = dims[a] - 2;
                1.0
            } else {
                bin[a] = s as usize;
                s - bin[a] as f32
            }
        });
        let penalty = UPSTREAM_CACHE_SLOPE
            * (miss[0] * (1.0 / factors[0]) + miss[1] * (1.0 / factors[1])
               + miss[2] * (1.0 / factors[2]));
        let mx = 1.0 - x;
        let my = 1.0 - y;
        let mz = 1.0 - z;
        let i = (bin[2] * self.ny + bin[1]) * self.nx + bin[0];
        let plane = self.nx * self.ny;
        let d = &grid.data;
        let (a, b, c, d0) = (d[i], d[i + 1], d[i + self.nx], d[i + self.nx + 1]);
        let j = i + plane;
        let (e, f, g, h) = (d[j], d[j + 1], d[j + self.nx], d[j + self.nx + 1]);
        let mut energy = a * mx * my * mz + b * x * my * mz + c * mx * y * mz
            + d0 * x * y * mz + e * mx * my * z + f * x * my * z + g * mx * y * z + h * x * y * z;
        let mut gradient = [
            -a * my * mz + b * my * mz - c * y * mz + d0 * y * mz
                - e * my * z + f * my * z - g * y * z + h * y * z,
            a * mx * -1.0 * mz + b * x * -1.0 * mz + c * mx * mz + d0 * x * mz
                + e * mx * -1.0 * z + f * x * -1.0 * z + g * mx * z + h * x * z,
            a * mx * my * -1.0 + b * x * my * -1.0 + c * mx * y * -1.0 + d0 * x * y * -1.0
                + e * mx * my + f * x * my + g * mx * y + h * x * y,
        ];
        curl_native(&mut energy, &mut gradient, curl_v as f32);
        for a in 0..3 {
            let g = if region[a] == 0.0 { gradient[a] } else { 0.0 };
            gradient[a] = factors[a] * g + UPSTREAM_CACHE_SLOPE * region[a];
        }
        ((energy + penalty) as f64, gradient.map(|v| v as f64))
    }

    pub fn eval_inter_upstream(
        &self, lig: &PreparedLigand, coordinates: &[[f64; 3]], cap: f64,
    ) -> f64 {
        let mut total = 0.0f32;
        for (atom, &position) in lig.heavy_atoms.iter().zip(coordinates) {
            total += self.eval_atom_and_grad_upstream(atom.xs, position, cap).0 as f32;
        }
        total as f64
    }

    #[inline]
    fn trilinear_interp_and_grad(&self, data: &[f32], pos: [f64; 3]) -> (f64, f64, f64, f64) {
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

        let f000 = data[base] as f64;
        let f100 = data[base + 1] as f64;
        let f010 = data[base + stride_y] as f64;
        let f110 = data[base + stride_y + 1] as f64;
        let f001 = data[base + stride_z] as f64;
        let f101 = data[base + stride_z + 1] as f64;
        let f011 = data[base + stride_z + stride_y] as f64;
        let f111 = data[base + stride_z + stride_y + 1] as f64;

        let c00 = f000 * ox + f100 * mx;
        let c10 = f010 * ox + f110 * mx;
        let c01 = f001 * ox + f101 * mx;
        let c11 = f011 * ox + f111 * mx;

        let c0 = c00 * oy + c10 * my;
        let c1 = c01 * oy + c11 * my;
        let e_grid = c0 * oz + c1 * mz;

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
        (e_grid, gx, gy, gz)
    }
}

/// Exact shipped `vendor/apex_vina` grid+intra energy and gradient (`eval_conf_and_grad`).
pub fn eval_conf_and_grad(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    conf: &Conf,
    scratch: &mut TreeScratch,
    grad_out: &mut [f64],
) -> f64 {
    eval_conf_and_grad_with_cap(lig, grid, dbox, conf, None, scratch, grad_out)
}

#[inline]
pub fn eval_conf_and_grad_with_cap(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    conf: &Conf,
    hunt_cap: Option<f64>,
    scratch: &mut TreeScratch,
    grad_out: &mut [f64],
) -> f64 {
    lig.forward_kinematics(conf, scratch);

    let box_min = dbox.min_corner();
    let box_max = dbox.max_corner();
    let mut total_e = 0.0;

    for (i, ha) in lig.heavy_atoms.iter().enumerate() {
        let (e_i, g_i) = grid.eval_atom_and_grad_shipped_with_cap(
            ha.xs, scratch.heavy_xyz[i], box_min, box_max, hunt_cap,
        );
        total_e += e_i;
        scratch.atom_forces[i] = g_i;
    }

    total_e = eval_intra_and_accumulate_forces(lig, hunt_cap.unwrap_or(INTRA_CURL_V), scratch, total_e);
    lig.backward_derivatives(scratch, grad_out);
    total_e
}

/// Upstream `gnina v1.3.3` grid+intra energy and gradient with dynamic `curl_v` (`10.0` in Stage 1, `1000.0` in Stage 2).
pub fn eval_conf_and_grad_upstream_grid(
    lig: &PreparedLigand,
    grid: &GridCache,
    conf: &Conf,
    curl_v: f64,
    scratch: &mut TreeScratch,
    grad_out: &mut [f64],
) -> f64 {
    profile_region!(GridGradient, {
        profile_region!(ForwardKinematics, lig.forward_kinematics(conf, scratch));
        let inter = profile_region!(GridInterGradient, {
            let mut energy = 0.0f32;
            for (i, ha) in lig.heavy_atoms.iter().enumerate() {
                let (e_i, g_i) = grid.eval_atom_and_grad_upstream(ha.xs, scratch.heavy_xyz[i], curl_v);
                energy += e_i as f32;
                scratch.atom_forces[i] = g_i;
            }
            energy
        });
        let intra = profile_region!(LigandIntra, eval_native_intra(lig, &grid.native_pairs, curl_v as f32, scratch));
        profile_region!(BackwardDerivatives, lig.backward_derivatives(scratch, grad_out));
        (inter + intra) as f64
    })
}

fn eval_native_intra(
    lig: &PreparedLigand, tables: &[NativePair], cap: f32, scratch: &mut TreeScratch,
) -> f32 {
    if lig.intra_pairs.is_empty() {
        return 0.0;
    }
    // Both native callers build these forces in f32 before widening for the
    // torsion derivatives. Keep the original f32 rounding at each update.
    for (dst, src) in scratch.native_intra_xyz.iter_mut().zip(&scratch.heavy_xyz) {
        *dst = src.map(|v| v as f32);
    }
    for (dst, src) in scratch.native_intra_forces.iter_mut().zip(&scratch.atom_forces) {
        *dst = src.map(|v| v as f32);
    }
    let xyz = &scratch.native_intra_xyz;
    let forces = &mut scratch.native_intra_forces;
    let mut total = 0.0f32;
    for pair in &lig.intra_pairs {
        let a = xyz[pair.a];
        let b = xyz[pair.b];
        let d: [f32; 3] = std::array::from_fn(|j| b[j] - a[j]);
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 >= 64.0 { continue; }
        let (mut energy, dor) = tables[pair.native_table_index].eval_deriv(r2);
        let mut grad = d.map(|v| v * dor);
        curl_native(&mut energy, &mut grad, cap);
        total += energy;
        for (axis, &component) in grad.iter().enumerate() {
            forces[pair.a][axis] -= component;
            forces[pair.b][axis] += component;
        }
    }
    for (dst, src) in scratch.atom_forces.iter_mut().zip(forces) {
        *dst = src.map(f64::from);
    }
    total
}

#[inline]
fn eval_intra_and_accumulate_forces(
    lig: &PreparedLigand,
    intra_curl_v: f64,
    scratch: &mut TreeScratch,
    mut total_e: f64,
) -> f64 {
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
            [-20.0, 0.0, 0.0]
        };
        curl_energy_and_grad(&mut e_pair, &mut g_pair, intra_curl_v);
        total_e += e_pair;
        scratch.atom_forces[pair.a][0] += g_pair[0];
        scratch.atom_forces[pair.a][1] += g_pair[1];
        scratch.atom_forces[pair.a][2] += g_pair[2];
        scratch.atom_forces[pair.b][0] -= g_pair[0];
        scratch.atom_forces[pair.b][1] -= g_pair[1];
        scratch.atom_forces[pair.b][2] -= g_pair[2];
    }
    total_e
}

/// Fast spatial receptor neighbor index (`szv_grid` + `non_cache` in `gnina` `non_cache.cpp`)
/// over `[gd_min, gd_max]` with `3.0 A` cells, pre-collecting all receptor atoms within `8.0 A` of each cell.
pub struct NonCachePocket<'a> {
    pub gd_min: [f64; 3],
    pub gd_max: [f64; 3],
    cell_size: f64,
    inv_cell: f64,
    cx: usize,
    cy: usize,
    cz: usize,
    cells: Vec<Vec<u32>>,
    receptor: &'a [ReceptorAtom],
    precalc: &'a PrecalcTables,
}

impl<'a> NonCachePocket<'a> {
    pub fn build(dbox: &DockingBox, receptor: &'a [ReceptorAtom], precalc: &'a PrecalcTables) -> Self {
        let (gd_min, dimensions) = native_grid_axes(dbox);
        let gd_max = std::array::from_fn(|a| (gd_min[a] as f32 + 0.375 * (dimensions[a] - 1) as f32) as f64);
        let cell_size = 3.0;
        let inv_cell = 1.0 / cell_size;
        let cx = (((gd_max[0] - gd_min[0]) * inv_cell).ceil() as usize).max(1);
        let cy = (((gd_max[1] - gd_min[1]) * inv_cell).ceil() as usize).max(1);
        let cz = (((gd_max[2] - gd_min[2]) * inv_cell).ceil() as usize).max(1);
        let mut cells = vec![Vec::new(); cx * cy * cz];

        for iz in 0..cz {
            let z0 = gd_min[2] + (iz as f64) * cell_size;
            let z1 = (z0 + cell_size).min(gd_max[2]);
            for iy in 0..cy {
                let y0 = gd_min[1] + (iy as f64) * cell_size;
                let y1 = (y0 + cell_size).min(gd_max[1]);
                for ix in 0..cx {
                    let x0 = gd_min[0] + (ix as f64) * cell_size;
                    let x1 = (x0 + cell_size).min(gd_max[0]);
                    let list = &mut cells[(iz * cy + iy) * cx + ix];
                    for (r_idx, ra) in receptor.iter().enumerate() {
                        let dx = axis_box_dist(ra.xyz[0], x0, x1);
                        let dy = axis_box_dist(ra.xyz[1], y0, y1);
                        let dz = axis_box_dist(ra.xyz[2], z0, z1);
                        if dx * dx + dy * dy + dz * dz <= 64.001 {
                            list.push(r_idx as u32);
                        }
                    }
                }
            }
        }

        Self {
            gd_min,
            gd_max,
            cell_size,
            inv_cell,
            cx,
            cy,
            cz,
            cells,
            receptor,
            precalc,
        }
    }

    #[inline]
    fn possibilities(&self, adj: [f64; 3]) -> &[u32] {
        let ix = (((adj[0] - self.gd_min[0]) * self.inv_cell) as usize).min(self.cx - 1);
        let iy = (((adj[1] - self.gd_min[1]) * self.inv_cell) as usize).min(self.cy - 1);
        let iz = (((adj[2] - self.gd_min[2]) * self.inv_cell) as usize).min(self.cz - 1);
        let _ = self.cell_size;
        &self.cells[(iz * self.cy + iy) * self.cx + ix]
    }

    #[inline]
    pub fn within(&self, heavy_xyz: &[[f64; 3]], margin: f64) -> bool {
        for p in heavy_xyz {
            for j in 0..3 {
                if p[j] < self.gd_min[j] - margin || p[j] > self.gd_max[j] + margin {
                    return false;
                }
            }
        }
        true
    }

    /// Exact port of `non_cache::eval(m, v)` (`non_cache.cpp:52-83`):
    /// Intermolecular energy + out-of-bounds linear `slope` penalty (NO `E_intra`).
    pub fn eval_inter(&self, lig: &PreparedLigand, heavy_xyz: &[[f64; 3]], v: f64, slope: f64) -> f64 {
        let mut e = 0.0f32;
        for (i, ha) in lig.heavy_atoms.iter().enumerate() {
            let a_coords = heavy_xyz[i].map(|x| x as f32);
            let mut adj = a_coords;
            let mut pen = 0.0;
            for j in 0..3 {
                if a_coords[j] < self.gd_min[j] as f32 {
                    adj[j] = self.gd_min[j] as f32;
                    pen += adj[j] - a_coords[j];
                } else if a_coords[j] > self.gd_max[j] as f32 {
                    adj[j] = self.gd_max[j] as f32;
                    pen += a_coords[j] - adj[j];
                }
            }
            pen *= slope as f32;
            let mut this_e = 0.0;
            for &r_idx in self.possibilities(adj.map(|x| x as f64)) {
                let ra = &self.receptor[r_idx as usize];
                let d: [f32; 3] = std::array::from_fn(|a| adj[a] - ra.xyz[a] as f32);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 < 64.0 {
                    this_e += self.precalc.native_pair(ha.xs, ra.xs).fast[(r2 * 32.0) as usize];
                }
            }
            curl_native(&mut this_e, &mut [0.0; 3], v as f32);
            e += this_e + pen;
        }
        e as f64
    }

    pub fn exact_intra(&self, lig: &PreparedLigand, xyz: &[[f64; 3]]) -> f32 {
        let mut total = 0.0;
        for pair in &lig.intra_pairs {
            let d: [f32; 3] = std::array::from_fn(|i| xyz[pair.a][i] as f32 - xyz[pair.b][i] as f32);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 < 64.0 {
                let mut energy = native_pair_energy(lig.heavy_atoms[pair.a].xs,
                    lig.heavy_atoms[pair.b].xs, r2.sqrt());
                curl_native(&mut energy, &mut [0.0; 3], 1000.0);
                total += energy;
            }
        }
        total
    }

    /// Exact port of `non_cache::eval_deriv` + `eval_interacting_pairs_deriv` (`non_cache.cpp:125-180`,
    /// used in `refine_structure` `main.cpp:131-160`).
    pub fn eval_conf_and_grad(
        &self,
        lig: &PreparedLigand,
        conf: &Conf,
        v: f64,
        slope: f64,
        scratch: &mut TreeScratch,
        grad_out: &mut [f64],
    ) -> f64 {
        lig.forward_kinematics(conf, scratch);
        let mut e = 0.0f32;
        for (i, ha) in lig.heavy_atoms.iter().enumerate() {
            let a_coords = scratch.heavy_xyz[i].map(|v| v as f32);
            let mut adj = a_coords;
            let mut oob_deriv = [0.0; 3];
            let mut pen = 0.0;
            let slope = slope as f32;
            for j in 0..3 {
                if a_coords[j] < self.gd_min[j] as f32 {
                    adj[j] = self.gd_min[j] as f32;
                    oob_deriv[j] = -slope;
                    pen += adj[j] - a_coords[j];
                } else if a_coords[j] > self.gd_max[j] as f32 {
                    adj[j] = self.gd_max[j] as f32;
                    oob_deriv[j] = slope;
                    pen += a_coords[j] - adj[j];
                }
            }
            pen *= slope;

            let mut this_e = 0.0;
            let mut deriv = [0.0; 3];
            for &r_idx in self.possibilities(adj.map(|v| v as f64)) {
                let ra = &self.receptor[r_idx as usize];
                let r_ba: [f32; 3] = std::array::from_fn(|a| adj[a] - ra.xyz[a] as f32);
                let r2 = r_ba[0] * r_ba[0] + r_ba[1] * r_ba[1] + r_ba[2] * r_ba[2];
                if r2 < 64.0 && r2 >= f32::EPSILON {
                    let (ep, dor) = self.precalc.native_pair(ha.xs, ra.xs).eval_deriv(r2);
                    this_e += ep;
                    deriv[0] += dor * r_ba[0];
                    deriv[1] += dor * r_ba[1];
                    deriv[2] += dor * r_ba[2];
                }
            }
            curl_native(&mut this_e, &mut deriv, v as f32);
            scratch.atom_forces[i] = std::array::from_fn(|j| (deriv[j] + oob_deriv[j]) as f64);
            e += this_e + pen;
        }
        e += eval_native_intra(lig, &self.precalc.native, v as f32, scratch);
        lig.backward_derivatives(scratch, grad_out);
        e as f64
    }
}

#[inline]
fn axis_box_dist(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo - v
    } else if v > hi {
        v - hi
    } else {
        0.0
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExactPoseScore {
    pub inter_unweighted: UnweightedTerms,
    pub inter_energy_curled: f64,
    pub intra_energy_curled: f64,
    pub affinity_kcal_mol: f64,
}

/// Evaluates exact analytical pairwise Vina intermolecular & intramolecular energies (`r < 8.0 A`) for `heavy_xyz`.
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
