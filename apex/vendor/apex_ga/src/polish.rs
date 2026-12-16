//! Nelder-Mead poz cilası: `src/kitedock/fastlocal.py::nelder_mead_pose` karşılığı (aynı adımlar, katsayılar, durma
//! ölçütü, yeniden başlatma ve bütçe sayımı; terim toplamı NumPy ikili toplamıyla aynı sırada).

use crate::pose::{build_xyz, PoseArrays};
use crate::score::Scorer;

pub const NM_TOL: f64 = 1e-4;
pub const TINY: f64 = 1e-10;
pub const ALPHA: f64 = 1.0;
pub const GAMMA: f64 = 2.0;
pub const RHO: f64 = 0.5;
pub const SIGMA: f64 = 0.5;
pub const STEP_TRANS: f64 = 0.5;
pub const STEP_ROT: f64 = 0.1;
pub const STEP_TORS: f64 = 10.0 * std::f64::consts::PI / 180.0;

/// NumPy float64 add.reduce sırası: başlangıç 0,0 + pairwise_sum (n < 8 ardışık; 8 <= n <= 128 sekiz birikimli blok).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        return 0.0 + res;
    }
    let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
    let mut i = 8;
    while i < n - (n % 8) {
        for k in 0..8 {
            r[k] += a[i + k];
        }
        i += 8;
    }
    let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    while i < n {
        res += a[i];
        i += 1;
    }
    0.0 + res
}

#[inline]
fn frac(a: f64, b: f64) -> f64 {
    2.0 * (a - b).abs() / (a.abs() + b.abs() + TINY)
}

pub struct Polisher<'a> {
    pub pose: &'a PoseArrays,
    pub s: &'a Scorer,
    pub max_evals: i64,
    pub cnt: i64,
    pub best: f64,
    pub best_x: Vec<f64>,
    out: Vec<[f64; 3]>,
}

impl<'a> Polisher<'a> {
    pub fn new(pose: &'a PoseArrays, s: &'a Scorer, max_evals: i64, x0: &[f64]) -> Self {
        Polisher { pose, s, max_evals, cnt: 0, best: f64::INFINITY, best_x: x0.to_vec(), out: vec![[0.0; 3]; pose.xyz0.len()] }
    }

    pub fn score_at(&mut self, x: &[f64]) -> f64 {
        let rv = [x[3], x[4], x[5]];
        let tr = [x[0], x[1], x[2]];
        build_xyz(self.pose, &rv, &tr, &x[6..], &mut self.out);
        np_sum(&self.s.terms(&self.out))
    }

    fn feval(&mut self, x: &[f64]) -> (f64, bool) {
        if self.cnt >= self.max_evals {
            return (f64::INFINITY, false);
        }
        self.cnt += 1;
        let mut v = self.score_at(x);
        if !v.is_finite() {
            v = f64::INFINITY;
        }
        if v < self.best {
            self.best = v;
            self.best_x.copy_from_slice(x);
        }
        (v, true)
    }

    /// fastlocal._simplex; bütçe dolarsa false.
    fn simplex(&mut self, x0: &[f64], step: &[f64], tol: f64) -> bool {
        let n = x0.len();
        let mut pts: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
        pts.push(x0.to_vec());
        for i in 0..n {
            let mut row = vec![0.0; n];
            for j in 0..n {
                row[j] = x0[j] + step[i] * (if i == j { 1.0 } else { 0.0 });
            }
            pts.push(row);
        }
        let mut vals = vec![0.0f64; n + 1];
        for k in 0..=n {
            let p = pts[k].clone();
            let (v, ok) = self.feval(&p);
            if !ok {
                return false;
            }
            vals[k] = v;
        }
        let mut xbar = vec![0.0f64; n];
        let mut xr = vec![0.0f64; n];
        let mut xe = vec![0.0f64; n];
        let mut idx: Vec<usize> = (0..=n).collect();
        loop {
            idx.clear();
            idx.extend(0..=n);
            idx.sort_by(|&a, &b| vals[a].partial_cmp(&vals[b]).unwrap_or(std::cmp::Ordering::Equal));
            pts = idx.iter().map(|&i| pts[i].clone()).collect();
            vals = idx.iter().map(|&i| vals[i]).collect();
            let (fl, fh) = (vals[0], vals[n]);
            if fh.is_finite() && frac(fh, fl) < tol {
                return true;
            }
            for j in 0..n {
                let mut acc = 0.0;
                for i in 0..n {
                    acc = acc + pts[i][j];
                }
                xbar[j] = acc / n as f64;
            }
            for j in 0..n {
                xr[j] = (1.0 + ALPHA) * xbar[j] - ALPHA * pts[n][j];
            }
            let (fr, ok) = self.feval(&xr);
            if !ok {
                return false;
            }
            if fr < vals[0] {
                for j in 0..n {
                    xe[j] = (1.0 + ALPHA * GAMMA) * xbar[j] - ALPHA * GAMMA * pts[n][j];
                }
                let (fe, ok) = self.feval(&xe);
                if !ok {
                    return false;
                }
                if fe < fr {
                    pts[n].copy_from_slice(&xe);
                    vals[n] = fe;
                } else {
                    pts[n].copy_from_slice(&xr);
                    vals[n] = fr;
                }
                continue;
            }
            if fr < vals[n - 1] {
                pts[n].copy_from_slice(&xr);
                vals[n] = fr;
                continue;
            }
            if fr < vals[n] {
                for j in 0..n {
                    xe[j] = (1.0 + RHO * ALPHA) * xbar[j] - RHO * ALPHA * pts[n][j];
                }
                let (fc, ok) = self.feval(&xe);
                if !ok {
                    return false;
                }
                if fc <= fr {
                    pts[n].copy_from_slice(&xe);
                    vals[n] = fc;
                    continue;
                }
            } else {
                for j in 0..n {
                    xe[j] = (1.0 - RHO) * xbar[j] + RHO * pts[n][j];
                }
                let (fcc, ok) = self.feval(&xe);
                if !ok {
                    return false;
                }
                if fcc < vals[n] {
                    pts[n].copy_from_slice(&xe);
                    vals[n] = fcc;
                    continue;
                }
            }
            for j in 1..=n {
                let xt: Vec<f64> = (0..n).map(|k| pts[0][k] + SIGMA * (pts[j][k] - pts[0][k])).collect();
                pts[j].copy_from_slice(&xt);
                let (v, ok) = self.feval(&xt);
                if !ok {
                    return false;
                }
                vals[j] = v;
            }
        }
    }
}

pub struct PolishOut {
    pub x: Vec<f64>,
    pub score: f64,
    pub n_evals: i64,
    pub restarts: i64,
    pub hit_budget: bool,
}

/// fastlocal.nelder_mead_pose (refine_pose_fast varsayılanları: tol NM_TOL, yeniden başlatma açık).
pub fn nelder_mead(pose: &PoseArrays, s: &Scorer, x0: &[f64], max_evals: i64) -> PolishOut {
    let nt = x0.len() - 6;
    let mut step = vec![STEP_TRANS; 3];
    step.extend(std::iter::repeat(STEP_ROT).take(3));
    step.extend(std::iter::repeat(STEP_TORS).take(nt));
    let tol = NM_TOL;
    let mut p = Polisher::new(pose, s, max_evals, x0);
    let mut n_restarts = 0;
    let mut ok = p.simplex(x0, &step, tol);
    while ok {
        let before = p.best;
        n_restarts += 1;
        let start = p.best_x.clone();
        ok = p.simplex(&start, &step, tol);
        if !ok {
            break;
        }
        if !(before.is_finite() && p.best.is_finite()) || frac(before, p.best) < tol {
            break;
        }
    }
    PolishOut { x: p.best_x.clone(), score: p.best, n_evals: p.cnt, restarts: n_restarts, hit_budget: !ok }
}
