//! PLP grids (Korb 2009: four grids, 0.3 A, trilinear interpolation) and the GA fitting points.
//! Port of `kitedock.grid` and `kitedock.site`; the arithmetic follows the Numba `_fill` loop operation for
//! operation so the grids agree with the reference to rounding.

use super::mol::{add, norm, scale, sub, V3};
use super::receptor::{Receptor, ACCEPTOR, DONACC, DONOR, METAL, NONPOLAR};

pub const GRID_SPACING: f64 = 0.3;
pub const GRID_PAD: f64 = 2.0;
/// `max(max(PLP D), REP B)`.
pub const PLP_CUTOFF: f64 = 5.5;
const HB_POINT_DIST: f64 = 2.9;
pub const N_HYD_MAX: usize = 64;
pub const HYD_MIN_SEP: f64 = 1.0;

const KIND_REP: usize = 0;
const KIND_HBOND: usize = 1;
const KIND_METAL: usize = 2;
const KIND_BURIED: usize = 3;
const KIND_NONPOLAR: usize = 4;

/// Weights of model M5 (Korb 2009 Table 6, ADR-R06-2).
pub const W_PLP_HB: f64 = -0.5;
pub const W_PLP_MET: f64 = -0.5;
pub const W_PLP_BUR: f64 = -0.1;
pub const W_PLP_NONP: f64 = -0.4;
pub const W_PLP_REP: f64 = 1.0;

/// Table 2: `PAIR[ligand class][protein class]`; protein classes DONOR, ACCEPTOR, DONACC, NONPOLAR, METAL.
fn pair_kind(lig: i8, prot: i8) -> usize {
    match (lig, prot) {
        (DONOR, DONOR) | (DONOR, METAL) => KIND_REP,
        (DONOR, ACCEPTOR) | (DONOR, DONACC) => KIND_HBOND,
        (DONOR, NONPOLAR) => KIND_BURIED,
        (ACCEPTOR, DONOR) | (ACCEPTOR, DONACC) => KIND_HBOND,
        (ACCEPTOR, ACCEPTOR) => KIND_REP,
        (ACCEPTOR, NONPOLAR) => KIND_BURIED,
        (ACCEPTOR, METAL) => KIND_METAL,
        (DONACC, METAL) => KIND_METAL,
        (DONACC, NONPOLAR) => KIND_BURIED,
        (DONACC, _) => KIND_HBOND,
        (NONPOLAR, NONPOLAR) => KIND_NONPOLAR,
        (NONPOLAR, _) => KIND_BURIED,
        _ => unreachable!("ligand class {lig}"),
    }
}

/// (A, B, C, D, E, F) per non-repulsive kind (Table 3, E = the matching weight, F = 20).
fn plp_params(kind: usize) -> [f64; 6] {
    match kind {
        KIND_HBOND => [2.3, 2.6, 3.1, 3.4, W_PLP_HB, 20.0],
        KIND_METAL => [1.4, 2.2, 2.6, 2.8, W_PLP_MET, 20.0],
        KIND_BURIED => [3.4, 3.6, 4.5, 5.5, W_PLP_BUR, 20.0],
        KIND_NONPOLAR => [3.4, 3.6, 4.5, 5.5, W_PLP_NONP, 20.0],
        _ => unreachable!(),
    }
}

fn rep_params() -> [f64; 4] {
    [3.2, 5.0, 0.1 * W_PLP_REP, 20.0 * W_PLP_REP]
}

#[inline]
fn plp_value(r: f64, p: &[f64; 6]) -> f64 {
    let (a, b, c, d, e, f) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    if r < a {
        f * (a - r) / a
    } else if r < b {
        e * (r - a) / (b - a)
    } else if r < c {
        e
    } else if r <= d {
        e * (d - r) / (d - c)
    } else {
        0.0
    }
}

#[inline]
fn rep_value(r: f64, p: &[f64; 4]) -> f64 {
    let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
    if r < a {
        r * (c - d) / a + d
    } else if r <= b {
        -c * (r - a) / (b - a) + c
    } else {
        0.0
    }
}

/// Grid-free PLP term for the final candidate ranking. Iterate in protein order.
pub fn exact_plp(
    xyz: &[V3],
    heavy: &[usize],
    classes: &[usize],
    protein: &[(V3, i8)],
    lo: V3,
    hi: V3,
) -> f64 {
    let mut total = 0.0;
    for (&index, &class) in heavy.iter().zip(classes) {
        let p = xyz[index];
        if (0..3).any(|a| p[a] < lo[a] || p[a] > hi[a]) {
            continue;
        }
        for (q, receptor_type) in protein {
            let delta = sub(p, *q);
            let r2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            if r2 <= PLP_CUTOFF * PLP_CUTOFF {
                let kind = pair_kind(class as i8, *receptor_type);
                total += if kind == KIND_REP {
                    rep_value(r2.sqrt(), &rep_params())
                } else {
                    plp_value(r2.sqrt(), &plp_params(kind))
                };
            }
        }
    }
    total
}

#[derive(Clone, Debug)]
pub struct Grids {
    /// `(4, nx, ny, nz)` row-major, ligand class index first.
    pub data: Vec<f64>,
    pub dim: [usize; 4],
    pub origin: V3,
    pub spacing: f64,
    pub shape: [i64; 3],
}

/// `grid_geometry`: origin at the coverage box corner, last node past the opposite corner.
pub fn grid_geometry(cov_lo: V3, cov_hi: V3, spacing: f64) -> (V3, [i64; 3]) {
    let mut shape = [0i64; 3];
    for d in 0..3 {
        shape[d] = (((cov_hi[d] - cov_lo[d]) / spacing - 1e-9).ceil() as i64) + 1;
    }
    (cov_lo, shape)
}

/// `build_grids`: for each ligand class, the sum over protein heavy atoms within the cut-off of the PLP or
/// repulsive term the pair type selects.
pub fn build_grids(rec: &Receptor, origin: V3, shape: [i64; 3], spacing: f64) -> Grids {
    let (nx, ny, nz) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
    let far = [
        origin[0] + (shape[0] - 1) as f64 * spacing,
        origin[1] + (shape[1] - 1) as f64 * spacing,
        origin[2] + (shape[2] - 1) as f64 * spacing,
    ];
    let mut data = vec![0.0f64; 4 * nx * ny * nz];
    let rep = rep_params();
    let plp = [
        [0.0; 6],
        plp_params(KIND_HBOND),
        plp_params(KIND_METAL),
        plp_params(KIND_BURIED),
        plp_params(KIND_NONPOLAR),
    ];
    let h = spacing;
    let cutoff = PLP_CUTOFF;
    let stride = nx * ny * nz;
    for a in 0..rec.xyz.len() {
        if rec.ptype[a] < 0 {
            continue;
        }
        let [x, y, z] = rec.xyz[a];
        if (0..3).any(|d| rec.xyz[a][d] < origin[d] - cutoff || rec.xyz[a][d] > far[d] + cutoff) {
            continue;
        }
        let range = |c: f64, o: f64, n: usize| -> (usize, usize) {
            let lo = ((c - cutoff - o) / h).ceil().max(0.0) as usize;
            let hi_f = ((c + cutoff - o) / h).floor().min(n as f64 - 1.0);
            let hi = if hi_f < 0.0 { 0 } else { hi_f as usize };
            (lo, hi)
        };
        let (lo0, hi0) = range(x, origin[0], nx);
        let (lo1, hi1) = range(y, origin[1], ny);
        let (lo2, hi2) = range(z, origin[2], nz);
        let kinds: [usize; 4] = [
            pair_kind(DONOR, rec.ptype[a]),
            pair_kind(ACCEPTOR, rec.ptype[a]),
            pair_kind(DONACC, rec.ptype[a]),
            pair_kind(NONPOLAR, rec.ptype[a]),
        ];
        for i in lo0..=hi0 {
            let dx = origin[0] + i as f64 * h - x;
            for j in lo1..=hi1 {
                let dy = origin[1] + j as f64 * h - y;
                for k in lo2..=hi2 {
                    let dz = origin[2] + k as f64 * h - z;
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    if r > cutoff {
                        continue;
                    }
                    let node = (i * ny + j) * nz + k;
                    for lc in 0..4 {
                        let kind = kinds[lc];
                        let v = if kind == KIND_REP { rep_value(r, &rep) } else { plp_value(r, &plp[kind]) };
                        data[lc * stride + node] += v;
                    }
                }
            }
        }
    }
    Grids { data, dim: [4, nx, ny, nz], origin, spacing, shape }
}

fn inside(p: V3, lo: V3, hi: V3) -> bool {
    (0..3).all(|d| p[d] >= lo[d] && p[d] <= hi[d])
}

/// Donor H virtual point: 2.9 A from the donor along the donor-H direction.
pub fn virtual_point(h: V3, donor: V3) -> V3 {
    let d = sub(h, donor);
    let n = norm(d);
    add(donor, scale([d[0] / n, d[1] / n, d[2] / n], HB_POINT_DIST))
}

/// 26-neighbour local minima of one grid (ties included), value < 0, inside the box, best first (ties by
/// flat index), thinned so no two kept points are closer than `HYD_MIN_SEP`.
pub fn grid_minima(g: &Grids, class: usize, lo: V3, hi: V3, n_max: usize) -> Vec<V3> {
    let [_, nx, ny, nz] = g.dim;
    let base = class * nx * ny * nz;
    let at = |i: usize, j: usize, k: usize| g.data[base + (i * ny + j) * nz + k];
    let mut found: Vec<(f64, usize, V3)> = Vec::new();
    if nx < 3 || ny < 3 || nz < 3 {
        return Vec::new();
    }
    for i in 1..nx - 1 {
        for j in 1..ny - 1 {
            for k in 1..nz - 1 {
                let c = at(i, j, k);
                if !(c < 0.0) {
                    continue;
                }
                let mut is_min = true;
                'nb: for di in 0..3 {
                    for dj in 0..3 {
                        for dk in 0..3 {
                            if di == 1 && dj == 1 && dk == 1 {
                                continue;
                            }
                            if !(c <= at(i + di - 1, j + dj - 1, k + dk - 1)) {
                                is_min = false;
                                break 'nb;
                            }
                        }
                    }
                }
                if !is_min {
                    continue;
                }
                let p = [
                    g.origin[0] + i as f64 * g.spacing,
                    g.origin[1] + j as f64 * g.spacing,
                    g.origin[2] + k as f64 * g.spacing,
                ];
                if inside(p, lo, hi) {
                    found.push((c, (i * ny + j) * nz + k, p));
                }
            }
        }
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut keep: Vec<V3> = Vec::new();
    for (_, _, p) in found {
        if keep.iter().all(|q| norm(sub(p, *q)) >= HYD_MIN_SEP) {
            keep.push(p);
            if keep.len() == n_max {
                break;
            }
        }
    }
    keep
}

/// The protein side of the GA fitting points (`site.ProteinSites`).
#[derive(Clone, Debug)]
pub struct ProteinSites {
    pub don_pts: Vec<V3>,
    pub acc_pts: Vec<V3>,
    pub hyd_pts: Vec<V3>,
}

pub fn protein_sites(rec: &Receptor, grids: &Grids, lo: V3, hi: V3) -> ProteinSites {
    let mut don_pts: Vec<V3> = rec
        .donor_h
        .iter()
        .map(|&[h, d]| virtual_point(rec.xyz[h], rec.xyz[d]))
        .filter(|&p| inside(p, lo, hi))
        .collect();
    don_pts.extend(rec.coord_points().into_iter().map(|(_, p)| p).filter(|&p| inside(p, lo, hi)));
    let acc_pts: Vec<V3> = (0..rec.xyz.len())
        .filter(|&i| rec.ptype[i] == ACCEPTOR || rec.ptype[i] == DONACC)
        .map(|i| rec.xyz[i])
        .filter(|&p| inside(p, lo, hi))
        .collect();
    let hyd_pts = grid_minima(grids, NONPOLAR as usize, lo, hi, N_HYD_MAX);
    ProteinSites { don_pts, acc_pts, hyd_pts }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plp_and_repulsion_have_the_published_shape() {
        let hb = plp_params(KIND_HBOND);
        // Steep wall inside A, linear ramp to the well between B and C, linear decay to zero at D.
        assert!(plp_value(1.0, &hb) > 0.0);
        assert_eq!(plp_value(2.8, &hb), W_PLP_HB);
        assert_eq!(plp_value(3.5, &hb), 0.0);
        let r = rep_params();
        assert!(rep_value(2.0, &r) > rep_value(3.1, &r));
        assert_eq!(rep_value(5.1, &r), 0.0);
        // Continuity at the knots.
        assert!((plp_value(2.6, &hb) - W_PLP_HB).abs() < 1e-12);
        assert!((plp_value(3.1, &hb) - W_PLP_HB).abs() < 1e-12);
    }

    #[test]
    fn table_2_pairs() {
        assert_eq!(pair_kind(DONOR, ACCEPTOR), KIND_HBOND);
        assert_eq!(pair_kind(DONOR, DONOR), KIND_REP);
        assert_eq!(pair_kind(ACCEPTOR, METAL), KIND_METAL);
        assert_eq!(pair_kind(DONACC, DONOR), KIND_HBOND);
        assert_eq!(pair_kind(NONPOLAR, NONPOLAR), KIND_NONPOLAR);
        assert_eq!(pair_kind(NONPOLAR, METAL), KIND_BURIED);
        assert_eq!(pair_kind(DONOR, METAL), KIND_REP);
    }

    #[test]
    fn geometry_covers_the_box_with_one_node_to_spare() {
        let (origin, shape) = grid_geometry([0.0; 3], [3.0, 3.1, 0.3], 0.3);
        assert_eq!(origin, [0.0; 3]);
        assert_eq!(shape, [11, 12, 2]);
    }

    #[test]
    fn minima_are_found_thinned_and_ordered() {
        // One 5x5x5 grid class with two negative wells, one deeper.
        let mut data = vec![0.0; 4 * 125];
        let node = |i: usize, j: usize, k: usize| (i * 5 + j) * 5 + k;
        data[3 * 125 + node(1, 1, 1)] = -1.0;
        data[3 * 125 + node(3, 3, 3)] = -2.0;
        let g = Grids { data, dim: [4, 5, 5, 5], origin: [0.0; 3], spacing: 0.3, shape: [5, 5, 5] };
        let pts = grid_minima(&g, 3, [-10.0; 3], [10.0; 3], 64);
        // Distance between the wells is 0.3 * sqrt(12) = 1.04 A >= 1.0, so both are kept, deeper first.
        assert_eq!(pts.len(), 2);
        assert!((pts[0][0] - 0.9).abs() < 1e-12);
        assert!((pts[1][0] - 0.3).abs() < 1e-12);
        let one = grid_minima(&g, 3, [-10.0; 3], [10.0; 3], 1);
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn a_single_carbon_makes_a_nonpolar_well_around_it() {
        let rec = Receptor::from_pdb(
            "ATOM      1  C   ALA A   1       5.000   5.000   5.000  1.00  0.00           C  ",
            false,
        )
        .unwrap();
        let (origin, shape) = grid_geometry([0.0; 3], [10.0; 3], 0.5);
        let g = build_grids(&rec, origin, shape, 0.5);
        let stride = (shape[0] * shape[1] * shape[2]) as usize;
        let node = |x: f64| ((x / 0.5) as usize * shape[1] as usize + (5.0 / 0.5) as usize) * shape[2] as usize + (5.0 / 0.5) as usize;
        // Ligand apolar class (3) sees the carbon as `nonpolar`: well of -0.4 at 4 A.
        assert!((g.data[3 * stride + node(9.0)] - W_PLP_NONP).abs() < 1e-9);
        // 5.0 A out the well has decayed linearly to half depth (between C = 4.5 and D = 5.5).
        assert!((g.data[3 * stride + node(0.0)] - W_PLP_NONP * 0.5).abs() < 1e-9);
        // A hydrogen-bond donor ligand atom sees an apolar protein atom as `buried`.
        assert!((g.data[node(9.0)] - W_PLP_BUR).abs() < 1e-9);
    }
}
