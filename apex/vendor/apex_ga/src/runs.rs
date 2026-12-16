//! Bir vakanın KITE koşuları: `src/kitedock/dock.py::_run_one` karşılığı (GA, nişleri farklı aday seçimi, aday başına
//! ızgara cilası). Koşular rayon iş parçacıklarında; sonuç koşu sırasıyla döner, iş parçacığı sayısından bağımsızdır.
//! Kesin skor (ReferenceScorer) ve kümeleme Python'da kalır.

use apex_math::ReferenceMath;
use crate::decode::{DecodeArgs, TORS_STEP};
use crate::ga::{self, GaConfig, GaProblem, C_DUP, C_INIT, C_INIT_BAD, C_INVALID, C_MIGR_DUP, C_VIOL, C_CHILD};
use crate::polish::nelder_mead;
use crate::pose::build_xyz;
use crate::score::Scorer;
use std::time::Instant;

pub struct Cand {
    pub rotvec: [f64; 3],
    pub trans: [f64; 3],
    pub tors: Vec<f64>,
    pub xyz: Vec<[f64; 3]>,
    pub grid: f64,
    pub ga_grid: f64,
    pub polish_evals: i64,
    pub hit_budget: bool,
}

pub struct RunOut {
    pub status: i64,
    pub cands: Vec<Cand>,
    pub n_evals: i64,
    pub n_invalid: i64,
    pub n_dup: i64,
    pub n_migr_dup: i64,
    pub n_init_invalid: i64,
    pub best_violations: i64,
    pub init_best: f64,
    pub ops: [i64; 3],
    pub ga_best: f64,
    pub ga_s: f64,
    pub polish_s: f64,
}

/// scipy Rotation.from_matrix(r).as_rotvec() (kuaterniyon üzerinden).
pub fn rotvec_from_matrix(m: &[[f64; 3]; 3]) -> [f64; 3] {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let dec = [m[0][0], m[1][1], m[2][2], tr];
    let mut choice = 0;
    for i in 1..4 {
        if dec[i] > dec[choice] {
            choice = i;
        }
    }
    let mut q = [0.0f64; 4];
    if choice != 3 {
        let i = choice;
        let j = (i + 1) % 3;
        let k = (j + 1) % 3;
        q[i] = 1.0 - dec[3] + 2.0 * m[i][i];
        q[j] = m[j][i] + m[i][j];
        q[k] = m[k][i] + m[i][k];
        q[3] = m[k][j] - m[j][k];
    } else {
        q[0] = m[2][1] - m[1][2];
        q[1] = m[0][2] - m[2][0];
        q[2] = m[1][0] - m[0][1];
        q[3] = 1.0 + dec[3];
    }
    let nq = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    for v in q.iter_mut() {
        *v /= nq;
    }
    if q[3] < 0.0 {
        for v in q.iter_mut() {
            *v = -*v;
        }
    }
    let nv = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
    let angle = 2.0 * nv.reference_atan2(q[3]);
    let scale = if angle <= 1e-3 {
        let a2 = angle * angle;
        2.0 + a2 / 12.0 + 7.0 * a2 * a2 / 2880.0
    } else {
        angle / (angle / 2.0).reference_sin()
    };
    [scale * q[0], scale * q[1], scale * q[2]]
}

/// dock.select_candidates: ızgara skoruna göre (kararlı) sıralı, nişleri farklı en iyi n_keep birey.
pub fn select_candidates(scores: &[f64], niche: &[f64], k3: usize, n_keep: usize, niche_rmsd: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap_or(std::cmp::Ordering::Equal));
    let thr = niche_rmsd * niche_rmsd * (k3 / 3) as f64;
    let mut keep: Vec<usize> = Vec::new();
    for &i in &order {
        if !scores[i].is_finite() {
            continue;
        }
        let ok = keep.iter().all(|&j| {
            let mut d = 0.0;
            for t in 0..k3 {
                let e = niche[i * k3 + t] - niche[j * k3 + t];
                d += e * e;
            }
            d >= thr
        });
        if ok {
            keep.push(i);
            if keep.len() == n_keep {
                break;
            }
        }
    }
    keep
}

pub fn one_run(seed: [u8; 32], cfg: &GaConfig, pr: &GaProblem, n_keep: usize, polish_evals: i64) -> RunOut {
    let t0 = Instant::now();
    let res = ga::run(seed, cfg, pr);
    let ga_s = t0.elapsed().as_secs_f64();
    let mut out = RunOut { status: res.status, cands: Vec::new(), n_evals: 0, n_invalid: 0, n_dup: 0, n_migr_dup: 0,
                           n_init_invalid: 0, best_violations: 0, init_best: res.init_best, ops: res.ops,
                           ga_best: f64::INFINITY, ga_s, polish_s: 0.0 };
    if res.status != 0 {
        out.ga_s = 0.0;
        return out;
    }
    let c = &res.cnt;
    out.n_evals = c[C_INIT] + c[C_CHILD] - c[C_DUP];
    out.n_invalid = c[C_INVALID];
    out.n_dup = c[C_DUP];
    out.n_migr_dup = c[C_MIGR_DUP];
    out.n_init_invalid = c[C_INIT_BAD];
    out.best_violations = c[C_VIOL];
    out.ga_best = res.scores.iter().cloned().fold(f64::INFINITY, f64::min);
    let t1 = Instant::now();
    let d: &DecodeArgs = pr.d;
    let s: &Scorer = pr.s;
    let k3 = pr.niche_idx.len() * 3;
    let l = res.len;
    let center = d.pose.center;
    for i in select_candidates(&res.scores, &res.niche, k3, n_keep, cfg.niche_rmsd) {
        let rt = &res.rts[i * 12..(i + 1) * 12];
        let r = [[rt[0], rt[1], rt[2]], [rt[3], rt[4], rt[5]], [rt[6], rt[7], rt[8]]];
        let t = [rt[9], rt[10], rt[11]];
        let rotvec = rotvec_from_matrix(&r);
        let mut trans = [0.0f64; 3];
        for a in 0..3 {
            trans[a] = t[a] + (center[0] * r[a][0] + center[1] * r[a][1] + center[2] * r[a][2]) - center[a];
        }
        let mut x0 = vec![trans[0], trans[1], trans[2], rotvec[0], rotvec[1], rotvec[2]];
        for k in 0..d.n_tors {
            x0.push(-std::f64::consts::PI + res.chroms[i * l + k] as f64 * TORS_STEP);
        }
        let p = nelder_mead(&d.pose, s, &x0, polish_evals);
        let rv = [p.x[3], p.x[4], p.x[5]];
        let tr = [p.x[0], p.x[1], p.x[2]];
        let mut xyz = vec![[0.0f64; 3]; d.pose.xyz0.len()];
        build_xyz(&d.pose, &rv, &tr, &p.x[6..], &mut xyz);
        out.cands.push(Cand { rotvec: rv, trans: tr, tors: p.x[6..].to_vec(), xyz, grid: p.score, ga_grid: res.scores[i],
                              polish_evals: p.n_evals, hit_budget: p.hit_budget });
    }
    out.polish_s = t1.elapsed().as_secs_f64();
    out
}
