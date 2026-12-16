//! QVina 2.1 double-precision pair tables, cached search grid and direct refinement.
use crate::box_json::DockingBox;
use crate::prep::{dist_sq3, sub3, Conf, PreparedLigand, ReceptorAtom, TreeScratch};
use crate::qvina_tree::Kinematics;
use crate::xs::{curl_energy_and_grad, AtomXs, NUM_XS_ALL, W_GAUSS1, W_GAUSS2, W_HBOND, W_HYDROPHOBIC, W_REPULSION};

const POINTS: usize = 2051;
const FACTOR: f64 = 32.0;
const CUT2: f64 = 64.0;
const SPACING: f64 = 0.375;
const STOCK_TYPES: usize = 17;
const STOCK_ROWS: usize = STOCK_TYPES * (STOCK_TYPES + 1) / 2;
const STOCK_ENERGIES: &[u8; STOCK_ROWS * POINTS * 8] = include_bytes!("qvina21_pair_energies.f64");

fn stock_index(ty: AtomXs) -> Option<usize> {
    match ty.index() {
        0..=10 => Some(ty.index()),
        12..=17 => Some(ty.index() - 1),
        _ => None,
    }
}

fn stock_samples(a: AtomXs, b: AtomXs) -> Option<impl Iterator<Item = f64>> {
    let (a, b) = (stock_index(a)?, stock_index(b)?);
    let (i, j) = (a.min(b), a.max(b));
    let start = (i + j * (j + 1) / 2) * POINTS * 8;
    let bytes = &STOCK_ENERGIES[start..start + POINTS * 8];
    Some(bytes.chunks_exact(8).map(|entry| f64::from_le_bytes(entry.try_into().unwrap())))
}

#[derive(Clone)]
struct Row {
    fast: Vec<f64>,
    smooth: Vec<[f64; 2]>,
}

pub struct Tables(Vec<Row>);

fn pair_energy(a: AtomXs, b: AtomXs, radius: f64) -> f64 {
    let optimum = a.vdw_radius() + b.vdw_radius();
    let d = radius - optimum;
    let x = d / 0.5;
    let y = (radius - (optimum + 3.0)) / 2.0;
    let mut energy = W_GAUSS1 * (-(x * x)).exp();
    energy += W_GAUSS2 * (-(y * y)).exp();
    if d < 0.0 { energy += W_REPULSION * (d * d); }
    if a.is_hydrophobic() && b.is_hydrophobic() {
        energy += W_HYDROPHOBIC * (1.5 - d).clamp(0.0, 1.0);
    }
    if (a.is_donor() && b.is_acceptor()) || (b.is_donor() && a.is_acceptor()) {
        energy += W_HBOND * (-d / 0.7).clamp(0.0, 1.0);
    }
    energy
}

impl Tables {
    pub fn new() -> Self {
        let radii: Vec<_> = (0..POINTS).map(|i| (i as f64 / FACTOR).sqrt()).collect();
        let mut rows = Vec::new();
        for i in 0..NUM_XS_ALL {
            for j in 0..NUM_XS_ALL {
                let a = AtomXs::from_index(i).unwrap();
                let b = AtomXs::from_index(j).unwrap();
                // Use the stock double rounding of the public, input-independent pair potential.
                // The final in-cutoff bin still uses an energy sample at the cutoff.
                let values: Vec<_> = match stock_samples(a, b) {
                    Some(samples) => samples.collect(),
                    None => radii.iter().map(|&r| pair_energy(a, b, r)).collect(),
                };
                let fast = (0..POINTS).map(|k| (values[k] + values.get(k + 1).copied().unwrap_or(0.0)) / 2.0).collect();
                let smooth = (0..POINTS).map(|k| {
                    let d = if k == 0 || k == POINTS - 1 { 0.0 } else {
                        (values[k + 1] - values[k - 1]) / ((radii[k + 1] - radii[k - 1]) * radii[k])
                    };
                    [values[k], d]
                }).collect();
                rows.push(Row { fast, smooth });
            }
        }
        let tables = Self(rows);
        if let Some(path) = std::env::var_os("QV_TABLE_DUMP") {
            use std::io::{BufWriter, Write};
            let mut out = BufWriter::new(std::fs::File::create(path).expect("table dump"));
            let ty = |i| AtomXs::from_index(if i >= 11 { i + 1 } else { i }).unwrap();
            for j in 0..17 {
                for i in 0..=j {
                    let row = tables.row(ty(i), ty(j));
                    for &value in row.fast.iter().chain(row.smooth.iter().flatten()) {
                        out.write_all(&value.to_le_bytes()).expect("write table dump");
                    }
                }
            }
            out.flush().expect("flush table dump");
        }
        tables
    }

    fn row(&self, a: AtomXs, b: AtomXs) -> &Row {
        &self.0[a.index() * NUM_XS_ALL + b.index()]
    }

    fn fast(&self, a: AtomXs, b: AtomXs, r2: f64) -> f64 {
        self.row(a, b).fast[(r2 * FACTOR) as usize]
    }

    fn smooth(&self, a: AtomXs, b: AtomXs, r2: f64) -> [f64; 2] {
        let r = r2 * FACTOR;
        let i = r as usize;
        let f = r - i as f64;
        let row = &self.row(a, b).smooth;
        [0, 1].map(|term| row[i][term] + f * (row[i + 1][term] - row[i][term]))
    }
}

pub struct Cache {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    dims: [usize; 3],
    grids: Vec<Vec<f64>>,
}

impl Cache {
    pub fn build(bounds: &DockingBox, rec: &[ReceptorAtom], lig: &PreparedLigand, t: &Tables) -> Self {
        let cells = bounds.size.map(|size| (size / SPACING).ceil() as usize);
        let span = cells.map(|n| n as f64 * SPACING);
        let lo = [0, 1, 2].map(|a| bounds.center[a] - span[a] / 2.0);
        let hi = [0, 1, 2].map(|a| bounds.center[a] + span[a] / 2.0);
        let dims = cells.map(|n| n + 1);
        let [nx, ny, nz] = dims;
        let mut grids: Vec<_> = (0..NUM_XS_ALL).map(|_| Vec::new()).collect();
        let mut types: Vec<_> = lig.heavy_atoms.iter().map(|a| a.xs.index()).collect();
        types.sort_unstable();
        types.dedup();
        for &ti in &types { grids[ti] = vec![0.0; nx * ny * nz]; }
        for a in rec {
            let start = [0, 1, 2].map(|d| (((a.xyz[d] - 8.0 - lo[d]) / SPACING).ceil() as isize).max(0) as usize);
            let end = [0, 1, 2].map(|d| (((a.xyz[d] + 8.0 - lo[d]) / SPACING).floor() as isize + 1).clamp(0, dims[d] as isize) as usize);
            let diff = |axis: usize, index: usize| {
                let inv = 1.0 / (cells[axis] as f64 / (hi[axis] - lo[axis]));
                lo[axis] + inv * index as f64 - a.xyz[axis]
            };
            for z in start[2]..end[2] {
                let dz = diff(2, z);
                for y in start[1]..end[1] {
                    let dy = diff(1, y);
                    for x in start[0]..end[0] {
                        let dx = diff(0, x);
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 <= CUT2 {
                            let i = (z * ny + y) * nx + x;
                            for &ti in &types {
                                grids[ti][i] += t.fast(AtomXs::from_index(ti).unwrap(), a.xs, r2);
                            }
                        }
                    }
                }
            }
        }
        Self { lo, hi, dims, grids }
    }

    pub(crate) fn atom(&self, xyz: [f64; 3], atom_type: AtomXs, cap: f64) -> (f64, [f64; 3]) {
        let mut idx = [0; 3];
        let mut scaled = [0.0; 3];
        let mut miss = [0.0; 3];
        let mut region = [0.0; 3];
        let factor = [0, 1, 2].map(|a| (self.dims[a] - 1) as f64 / (self.hi[a] - self.lo[a]));
        for axis in 0..3 {
            let s = (xyz[axis] - self.lo[axis]) * factor[axis];
            let cells = self.dims[axis] - 1;
            if s < 0.0 {
                miss[axis] = -s * (1.0 / factor[axis]);
                region[axis] = -1.0;
            } else if s >= cells as f64 {
                idx[axis] = cells - 1;
                scaled[axis] = 1.0;
                miss[axis] = (s - cells as f64) * (1.0 / factor[axis]);
                region[axis] = 1.0;
            } else {
                idx[axis] = s as usize;
                scaled[axis] = s - idx[axis] as f64;
            }
        }
        let [nx, ny, _] = self.dims;
        let grid = &self.grids[atom_type.index()];
        let mut e = 0.0;
        let mut g = [0.0; 3];
        for k in 0..8 {
            let corners = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            let [i, j, l] = [0, 1, 2].map(|a| idx[a] + corners[a]);
            let v = grid[(l * ny + j) * nx + i];
            let m = [0, 1, 2].map(|a| if corners[a] == 0 { 1.0 - scaled[a] } else { scaled[a] });
            let d = corners.map(|a| if a == 0 { -1.0 } else { 1.0 });
            e += v * m[0] * m[1] * m[2];
            g[0] += v * d[0] * m[1] * m[2];
            g[1] += v * m[0] * d[1] * m[2];
            g[2] += v * m[0] * m[1] * d[2];
        }
        curl_energy_and_grad(&mut e, &mut g, cap);
        const SLOPE: f64 = 1e6;
        for a in 0..3 {
            g[a] = if region[a] == 0.0 { factor[a] * g[a] } else { SLOPE * region[a] };
        }
        (e + SLOPE * (miss[0] + miss[1] + miss[2]), g)
    }

    pub fn within(&self, xyz: &[[f64; 3]]) -> bool {
        xyz.iter().all(|p| (0..3).all(|a| p[a] >= self.lo[a] && p[a] <= self.hi[a]))
    }
}

pub struct Score<'a> {
    pub lig: &'a PreparedLigand,
    pub receptor: &'a [ReceptorAtom],
    pub tables: &'a Tables,
    pub cache: &'a Cache,
    pub tree: Kinematics,
}

impl Score<'_> {
    pub fn eval(&self, conf: &Conf, scratch: &mut TreeScratch, grad: &mut [f64], cap: f64, direct_slope: Option<f64>) -> f64 {
        self.tree.forward(self.lig, conf, scratch);
        let mut total = 0.0;
        for (i, a) in self.lig.heavy_atoms.iter().enumerate() {
            let xyz = scratch.heavy_xyz[i];
            let (e, g) = match direct_slope {
                Some(slope) => self.direct_atom(xyz, a.xs, cap, slope),
                None => self.cache.atom(xyz, a.xs, cap),
            };
            total += e;
            scratch.atom_forces[i] = g;
        }
        let mut intra = 0.0;
        for p in &self.lig.intra_pairs {
            let d = sub3(scratch.heavy_xyz[p.b], scratch.heavy_xyz[p.a]);
            let r2 = dist_sq3(scratch.heavy_xyz[p.b], scratch.heavy_xyz[p.a]);
            if r2 < CUT2 {
                let [mut e, dor] = self.tables.smooth(self.lig.heavy_atoms[p.a].xs, self.lig.heavy_atoms[p.b].xs, r2);
                let mut g = d.map(|x| dor * x);
                curl_energy_and_grad(&mut e, &mut g, cap);
                for (k, &v) in g.iter().enumerate() {
                    scratch.atom_forces[p.a][k] -= v;
                    scratch.atom_forces[p.b][k] += v;
                }
                intra += e;
            }
        }
        self.tree.backward(self.lig, scratch, grad);
        total + intra
    }

    fn direct_atom(&self, xyz: [f64; 3], xs: AtomXs, cap: f64, slope: f64) -> (f64, [f64; 3]) {
        let p = [0, 1, 2].map(|a| xyz[a].clamp(self.cache.lo[a], self.cache.hi[a]));
        let mut e = 0.0;
        let mut g = [0.0; 3];
        let mut dq = [0.0; 3];
        let mut penalty = 0.0;
        for a in 0..3 {
            dq[a] = if xyz[a] > p[a] { 1.0 } else if xyz[a] < p[a] { -1.0 } else { 0.0 };
            penalty += (xyz[a] - p[a]).abs();
        }
        for b in self.receptor {
            let r2 = dist_sq3(p, b.xyz);
            if r2 < CUT2 {
                let [eb, dor] = self.tables.smooth(xs, b.xs, r2);
                e += eb;
                for (a, gd) in g.iter_mut().enumerate() { *gd += dor * (p[a] - b.xyz[a]); }
            }
        }
        curl_energy_and_grad(&mut e, &mut g, cap);
        for a in 0..3 { g[a] += slope * dq[a]; }
        (e + penalty * slope, g)
    }

    pub fn final_energies(&self, xyz: &[[f64; 3]]) -> (f64, f64) {
        let inter = self.lig.heavy_atoms.iter().zip(xyz).fold(0.0, |total, (a, p)| {
            let sum: f64 = self.receptor.iter().filter_map(|b| {
                let r2 = dist_sq3(*p, b.xyz);
                (r2 < CUT2).then(|| self.tables.fast(a.xs, b.xs, r2))
            }).sum();
            total + crate::xs::curl_scalar(sum, 1000.0)
        });
        let intra = self.lig.intra_pairs.iter().filter_map(|p| {
            let r2 = dist_sq3(xyz[p.a], xyz[p.b]);
            (r2 < CUT2).then(|| crate::xs::curl_scalar(
                self.tables.fast(self.lig.heavy_atoms[p.a].xs, self.lig.heavy_atoms[p.b].xs, r2), 1000.0))
        }).sum();
        (inter, intra)
    }
}
