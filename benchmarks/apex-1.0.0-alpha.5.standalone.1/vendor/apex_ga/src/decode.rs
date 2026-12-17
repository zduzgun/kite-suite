//! Kromozom çözme: `src/kitedock/chromosome.py::decode_nb` ve iki geçişli Kabsch (`two_pass_nb`) karşılığı.
//! Fark: Numba 3x3 SVD için LAPACK kullanır; burada tek taraflı Jacobi (Hestenes) SVD'si vardır. R, tekil değerlerin
//! ilk ikisi tek olduğunda (rank >= 2) eşsizdir; üçüncü tekil vektörler sağ el kuralıyla kurulduğu için
//! `R = V diag(1, 1, sign det) U^T` doğrudan `V_sağ U_sağ^T`'ye eşittir. Kayan nokta farkı ~1e-15 düzeyindedir.

use crate::pose::{build_xyz, PoseArrays};

pub const TORS_STEP: f64 = 2.0 * std::f64::consts::PI / 256.0;
pub const PAIR_CUTOFF: f64 = 1.5;
pub const MIN_PAIRS: usize = 3;
pub const RANK_TOL: f64 = 1e-6;
pub const HB_POINT_DIST: f64 = 2.9;

#[derive(serde::Deserialize, serde::Serialize)]
pub struct DecodeArgs {
    pub pose: PoseArrays,
    pub n_tors: usize,
    pub o_acc: usize,
    pub n_acc: usize,
    pub o_don: usize,
    pub n_don: usize,
    pub o_hyd: usize,
    pub n_hyd: usize,
    pub acc_idx: Vec<usize>,
    pub don_h: Vec<[usize; 2]>,
    pub apolar_idx: Vec<usize>,
    pub don_pts: Vec<[f64; 3]>,
    pub acc_pts: Vec<[f64; 3]>,
    pub hyd_pts: Vec<[f64; 3]>,
}

type M3 = [[f64; 3]; 3];

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// 3x3 SVD (tek taraflı Jacobi). Dönüş: (U sütunları, s azalan, V sütunları); u[i], v[i] i. tekil vektör.
pub fn svd3(h: &M3) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3]) {
    // w[j] = H'nin j. sütunu; v[j] = V'nin j. sütunu
    let mut w = [[h[0][0], h[1][0], h[2][0]], [h[0][1], h[1][1], h[2][1]], [h[0][2], h[1][2], h[2][2]]];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _sweep in 0..60 {
        let mut rotated = false;
        for (p, q) in [(0usize, 1usize), (0, 2), (1, 2)] {
            let alpha: f64 = (0..3).map(|i| w[p][i] * w[p][i]).sum();
            let beta: f64 = (0..3).map(|i| w[q][i] * w[q][i]).sum();
            let gamma: f64 = (0..3).map(|i| w[p][i] * w[q][i]).sum();
            if gamma == 0.0 || gamma.abs() <= 1e-15 * (alpha * beta).sqrt() {
                continue;
            }
            rotated = true;
            let zeta = (beta - alpha) / (2.0 * gamma);
            let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;
            for i in 0..3 {
                let (a, b) = (w[p][i], w[q][i]);
                w[p][i] = c * a - s * b;
                w[q][i] = s * a + c * b;
                let (a, b) = (v[p][i], v[q][i]);
                v[p][i] = c * a - s * b;
                v[q][i] = s * a + c * b;
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sv = [0.0f64; 3];
    for j in 0..3 {
        sv[j] = (w[j][0] * w[j][0] + w[j][1] * w[j][1] + w[j][2] * w[j][2]).sqrt();
    }
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| sv[b].partial_cmp(&sv[a]).unwrap_or(std::cmp::Ordering::Equal));
    let s = [sv[idx[0]], sv[idx[1]], sv[idx[2]]];
    let mut u = [[0.0f64; 3]; 3];
    let mut vv = [[0.0f64; 3]; 3];
    for k in 0..3 {
        vv[k] = v[idx[k]];
        if s[k] > 0.0 {
            for i in 0..3 {
                u[k][i] = w[idx[k]][i] / s[k];
            }
        }
    }
    (u, s, vv)
}

/// Kabsch: q ≈ R p + t. Dönüş (R satır düzeninde, t, tekil değerler).
pub fn kabsch(p: &[[f64; 3]], q: &[[f64; 3]]) -> (M3, [f64; 3], [f64; 3]) {
    let n = p.len() as f64;
    let mut mp = [0.0f64; 3];
    let mut mq = [0.0f64; 3];
    for i in 0..p.len() {
        for a in 0..3 {
            mp[a] += p[i][a];
            mq[a] += q[i][a];
        }
    }
    for a in 0..3 {
        mp[a] /= n;
        mq[a] /= n;
    }
    let mut h = [[0.0f64; 3]; 3];
    for i in 0..p.len() {
        for a in 0..3 {
            for b in 0..3 {
                h[a][b] += (p[i][a] - mp[a]) * (q[i][b] - mq[b]);
            }
        }
    }
    let (u, s, v) = svd3(&h);
    let u3 = cross(&u[0], &u[1]);
    let v3 = cross(&v[0], &v[1]);
    let uu = [u[0], u[1], u3];
    let vv = [v[0], v[1], v3];
    // R = V U^T: R[a][b] = sum_k v_k[a] u_k[b]
    let mut r = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            r[a][b] = vv[0][a] * uu[0][b] + vv[1][a] * uu[1][b] + vv[2][a] * uu[2][b];
        }
    }
    let mut t = [0.0f64; 3];
    for a in 0..3 {
        t[a] = mq[a] - (r[a][0] * mp[0] + r[a][1] * mp[1] + r[a][2] * mp[2]);
    }
    (r, t, s)
}

#[inline]
fn degenerate(s: &[f64; 3]) -> bool {
    s[0] <= 0.0 || s[1] <= RANK_TOL * s[0]
}

/// `two_pass_nb`: (R, t, kullanılan çift sayısı ya da -2).
pub fn two_pass(p: &[[f64; 3]], q: &[[f64; 3]]) -> (M3, [f64; 3], i64) {
    let (r, t, s) = kabsch(p, q);
    if degenerate(&s) {
        return (r, t, -2);
    }
    let n = p.len();
    let mut d = vec![0.0f64; n];
    for i in 0..n {
        let mut ss = 0.0;
        for a in 0..3 {
            let e = r[a][0] * p[i][0] + r[a][1] * p[i][1] + r[a][2] * p[i][2] + t[a] - q[i][a];
            ss += e * e;
        }
        d[i] = ss.sqrt();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut mask: Vec<bool> = d.iter().map(|&x| x < PAIR_CUTOFF).collect();
    if mask.iter().filter(|&&m| m).count() < MIN_PAIRS {
        mask.iter_mut().for_each(|m| *m = false);
        for &i in order.iter().take(MIN_PAIRS) {
            mask[i] = true;
        }
    }
    let mut ps = Vec::with_capacity(n);
    let mut qs = Vec::with_capacity(n);
    loop {
        ps.clear();
        qs.clear();
        for i in 0..n {
            if mask[i] {
                ps.push(p[i]);
                qs.push(q[i]);
            }
        }
        let (r2, t2, s2) = kabsch(&ps, &qs);
        if !degenerate(&s2) {
            return (r2, t2, ps.len() as i64);
        }
        match order.iter().find(|&&i| !mask[i]) {
            Some(&i) => mask[i] = true,
            None => return (r2, t2, ps.len() as i64),
        }
    }
}

/// `decode_nb`: pozu `out`a, R ve t'yi `rt`ye (satır 0 ila 2 R, satır 3 t) yazar; kullanılan çift sayısı, eşleme
/// üçten azsa -1, ilk geçiş tekilse -2.
pub fn decode(chrom: &[i64], d: &DecodeArgs, out: &mut [[f64; 3]], rt: &mut [[f64; 3]; 4], p: &mut Vec<[f64; 3]>,
              q: &mut Vec<[f64; 3]>, tors: &mut Vec<f64>) -> i64 {
    tors.clear();
    for k in 0..d.n_tors {
        tors.push(-std::f64::consts::PI + chrom[k] as f64 * TORS_STEP);
    }
    let z3 = [0.0f64; 3];
    build_xyz(&d.pose, &z3, &z3, tors, out);
    p.clear();
    q.clear();
    for i in 0..d.n_acc {
        let v = chrom[d.o_acc + i];
        if v >= 0 {
            p.push(out[d.acc_idx[i]]);
            q.push(d.don_pts[v as usize]);
        }
    }
    for i in 0..d.n_don {
        let v = chrom[d.o_don + i];
        if v >= 0 {
            let [h, dd] = d.don_h[i];
            let w = [out[h][0] - out[dd][0], out[h][1] - out[dd][1], out[h][2] - out[dd][2]];
            let nw = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            p.push([out[dd][0] + HB_POINT_DIST * w[0] / nw, out[dd][1] + HB_POINT_DIST * w[1] / nw,
                    out[dd][2] + HB_POINT_DIST * w[2] / nw]);
            q.push(d.acc_pts[v as usize]);
        }
    }
    for i in 0..d.n_hyd {
        let v = chrom[d.o_hyd + i];
        if v >= 0 {
            p.push(out[d.apolar_idx[i]]);
            q.push(d.hyd_pts[v as usize]);
        }
    }
    if p.len() < MIN_PAIRS {
        return -1;
    }
    let (r, t, n_used) = two_pass(p, q);
    for a in 0..3 {
        rt[a] = r[a];
    }
    rt[3] = t;
    for row in out.iter_mut() {
        let (x, y, z) = (row[0], row[1], row[2]);
        for a in 0..3 {
            row[a] = r[a][0] * x + r[a][1] * y + r[a][2] * z + t[a];
        }
    }
    n_used
}
