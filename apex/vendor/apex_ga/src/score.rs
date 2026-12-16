//! Izgaralı ChemPLP skoru: `src/kitedock/fastscore.py::_all_terms` karşılığı. İşlem sırası satır satır aynıdır;
//! Python ve Numba anlamındaki `min`, `max`, `%` ve `int(floor(.))` ayrıca yazılmıştır (T1: terim başına <= 1e-6).

use apex_math::ReferenceMath;
pub const PRE_EPS: f64 = 1e-6;
const PI: f64 = std::f64::consts::PI;

#[inline]
pub fn degrees(x: f64) -> f64 {
    x * (180.0 / PI)
}

/// Python `max(a, b)`: b > a ise b, değilse a.
#[inline]
pub fn pmax(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python `min(a, b)`: b < a ise b, değilse a.
#[inline]
pub fn pmin(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python kayan nokta `%` (sonuç bölenin işaretini taşır).
#[inline]
pub fn pymod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) { r + b } else { r }
}

#[inline]
fn ramp(x: f64, x1: f64, x2: f64) -> f64 {
    if x <= x1 {
        return 1.0;
    }
    if x <= x2 {
        return (x2 - x) / (x2 - x1);
    }
    0.0
}

#[inline]
fn norm(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn angle(a: &[f64; 3], b: &[f64; 3], c: &[f64; 3]) -> f64 {
    let (ux, uy, uz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    let (vx, vy, vz) = (c[0] - b[0], c[1] - b[1], c[2] - b[2]);
    let nu = (ux * ux + uy * uy + uz * uz).sqrt();
    let nv = (vx * vx + vy * vy + vz * vz).sqrt();
    if nu == 0.0 || nv == 0.0 {
        return 0.0;
    }
    let mut cs = (ux * vx + uy * vy + uz * vz) / (nu * nv);
    cs = pmin(1.0, pmax(-1.0, cs));
    degrees(cs.reference_acos())
}

#[inline]
fn inside(p: &[f64; 3], lo: &[f64; 3], hi: &[f64; 3]) -> bool {
    p[0] >= lo[0] && p[1] >= lo[1] && p[2] >= lo[2] && p[0] <= hi[0] && p[1] <= hi[1] && p[2] <= hi[2]
}

/// Numba `int(np.floor(u))`: NaN ve aralık dışı değerlerde LLVM fptosi tanımsızdır; x86'da 0x8000000000000000 verir.
#[inline]
fn floor_int(u: f64) -> i64 {
    let f = u.floor();
    if f.is_nan() || f >= 9.223372036854775807e18 || f < -9.223372036854775808e18 { i64::MIN } else { f as i64 }
}

#[inline]
fn cell(x: f64, o: f64, h: f64, n: i64) -> (i64, f64) {
    let u = (x - o) / h;
    let mut i = floor_int(u);
    if i > n - 2 {
        i = n - 2;
    }
    if i < 0 {
        i = 0;
    }
    (i, u - i as f64)
}

#[inline]
fn dihedral(p0: &[f64; 3], p1: &[f64; 3], p2: &[f64; 3], p3: &[f64; 3]) -> f64 {
    let (b00, b01, b02) = (p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]);
    let (mut b10, mut b11, mut b12) = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]);
    let n = (b10 * b10 + b11 * b11 + b12 * b12).sqrt();
    b10 /= n;
    b11 /= n;
    b12 /= n;
    let (b20, b21, b22) = (p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]);
    let s0 = b00 * b10 + b01 * b11 + b02 * b12;
    let (v0, v1, v2) = (b00 - s0 * b10, b01 - s0 * b11, b02 - s0 * b12);
    let s2 = b20 * b10 + b21 * b11 + b22 * b12;
    let (w0, w1, w2) = (b20 - s2 * b10, b21 - s2 * b11, b22 - s2 * b12);
    let x = v0 * w0 + v1 * w1 + v2 * w2;
    let cx = b11 * v2 - b12 * v1;
    let cy = b12 * v0 - b10 * v2;
    let cz = b10 * v1 - b11 * v0;
    let y = cx * w0 + cy * w1 + cz * w2;
    y.reference_atan2(x)
}

#[inline]
fn lookup(row: &[f64], delta: f64) -> f64 {
    let wrapped = pymod(delta + PI, 2.0 * PI) - PI;
    let deg = pymod(degrees(wrapped), 360.0);
    let fl = deg.floor();
    let lo = (floor_int(fl)).rem_euclid(360) as usize;
    let frac = deg - fl;
    row[lo] * (1.0 - frac) + row[(lo + 1) % 360] * frac
}

fn bbox(xyz: &[[f64; 3]], idx: &[usize]) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &t in idx {
        for d in 0..3 {
            let v = xyz[t][d];
            if v < lo[d] {
                lo[d] = v;
            }
            if v > hi[d] {
                hi[d] = v;
            }
        }
    }
    (lo, hi)
}

#[inline]
fn far(p: &[f64; 3], lo: &[f64; 3], hi: &[f64; 3], lim: f64) -> bool {
    for d in 0..3 {
        if p[d] < lo[d] - lim || p[d] > hi[d] + lim {
            return true;
        }
    }
    false
}

/// Skor girdileri (`GridScorer._args` demetinin 36 elemanı, aynı sırayla).
#[derive(serde::Deserialize, serde::Serialize)]
pub struct Scorer {
    pub heavy: Vec<usize>,
    pub cls: Vec<usize>,
    #[serde(default)]
    pub grids: Vec<f64>,
    pub gdim: [usize; 4],
    pub origin: [f64; 3],
    pub h: f64,
    pub shape: [i64; 3],
    pub cov_lo: [f64; 3],
    pub cov_hi: [f64; 3],
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub root_heavy: Vec<usize>,
    pub l_acc: Vec<usize>,
    pub l_acc_o: Vec<usize>,
    pub l_charge: Vec<i64>,
    pub l_nb_ptr: Vec<usize>,
    pub l_nb_idx: Vec<usize>,
    pub l_don: Vec<[usize; 2]>,
    pub l_cho: Vec<[usize; 2]>,
    pub p_xyz: Vec<[f64; 3]>,
    pub p_charge: Vec<i64>,
    pub p_nb_ptr: Vec<usize>,
    pub p_nb_idx: Vec<usize>,
    pub p_don: Vec<[usize; 2]>,
    pub p_acc: Vec<usize>,
    pub p_acc_o: Vec<usize>,
    pub p_cho_xyz: Vec<[f64; 3]>,
    pub p_cho_c: Vec<usize>,
    pub eq14: Vec<usize>,
    pub cp_m: Vec<usize>,
    pub cp_xyz: Vec<[f64; 3]>,
    pub clash_pairs: Vec<[usize; 2]>,
    pub clash_rc: Vec<f64>,
    pub tq: Vec<[usize; 4]>,
    pub phi0: Vec<f64>,
    pub ttab: Vec<f64>,
    pub w: [f64; 9],
}

struct Acc<'a> {
    idx: &'a [usize],
    xyz: &'a [[f64; 3]],
    charge: &'a [i64],
    nb_ptr: &'a [usize],
    nb_idx: &'a [usize],
}

impl Scorer {
    #[inline]
    fn trilinear(&self, g: usize, p: &[f64; 3]) -> f64 {
        let mut out = 0.0;
        let (i0, f0) = cell(p[0], self.origin[0], self.h, self.shape[0]);
        let (i1, f1) = cell(p[1], self.origin[1], self.h, self.shape[1]);
        let (i2, f2) = cell(p[2], self.origin[2], self.h, self.shape[2]);
        let [_, n0, n1, n2] = self.gdim;
        let base = g * n0 * n1 * n2;
        for dx in 0..2usize {
            let wx = if dx == 1 { f0 } else { 1.0 - f0 };
            for dy in 0..2usize {
                let wy = if dy == 1 { f1 } else { 1.0 - f1 };
                for dz in 0..2usize {
                    let wz = if dz == 1 { f2 } else { 1.0 - f2 };
                    let ix = (i0 as usize + dx) * n1 * n2 + (i1 as usize + dy) * n2 + (i2 as usize + dz);
                    out += wx * wy * wz * self.grids[base + ix];
                }
            }
        }
        out
    }

    #[inline]
    fn beta(a: usize, acc: &Acc, a_xyz: &[f64; 3], x_xyz: &[f64; 3], x1: f64, x2: f64) -> f64 {
        let mut val = 1.0;
        for k in acc.nb_ptr[a]..acc.nb_ptr[a + 1] {
            val *= ramp((angle(&acc.xyz[acc.nb_idx[k]], a_xyz, x_xyz) - 180.0).abs(), x1, x2);
            if val == 0.0 {
                break;
            }
        }
        val
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn best(&self, h_xyz: &[f64; 3], d_xyz: &[f64; 3], h_charged: bool, acc: &Acc, cover: bool, r0: f64, a1: f64, a2: f64,
            cho: bool) -> (f64, bool) {
        let w = &self.w;
        let mut best = 0.0;
        let mut best_ch = false;
        let lim = r0 + 0.65 + PRE_EPS;
        let (hx, hy, hz) = (h_xyz[0], h_xyz[1], h_xyz[2]);
        for &a in acc.idx {
            let ax = &acc.xyz[a];
            let (dx, dy, dz) = (ax[0] - hx, ax[1] - hy, ax[2] - hz);
            if dx > lim || dx < -lim || dy > lim || dy < -lim || dz > lim || dz < -lim {
                continue;
            }
            if cover && !inside(ax, &self.cov_lo, &self.cov_hi) {
                continue;
            }
            let r = norm(ax, h_xyz);
            if r > r0 + 0.65 {
                continue;
            }
            let fr = ramp((r - r0).abs(), 0.25, 0.65);
            if fr == 0.0 {
                continue;
            }
            let fa = ramp((angle(d_xyz, h_xyz, ax) - 180.0).abs(), a1, a2);
            if fa == 0.0 {
                continue;
            }
            let val = fr * fa * Self::beta(a, acc, ax, h_xyz, 80.0, 100.0);
            let (c, ch);
            if cho {
                c = w[2] * val;
                ch = false;
            } else {
                ch = h_charged && acc.charge[a] < 0;
                c = w[0] * (if ch { w[1] } else { 1.0 }) * val;
            }
            if c < best {
                best = c;
                best_ch = ch;
            }
        }
        (best, best_ch)
    }

    /// 11 terim (`TERM_KEYS` sırası): plp, hb, hb_ch, hb_cho, met, met_ch, met_coord, met_coord_ch, clash, tors, site.
    pub fn terms(&self, xyz: &[[f64; 3]]) -> [f64; 11] {
        let w = &self.w;
        let mut out = [0.0f64; 11];
        for (t, &a) in self.heavy.iter().enumerate() {
            let p = &xyz[a];
            if inside(p, &self.cov_lo, &self.cov_hi) {
                out[0] += self.trilinear(self.cls[t], p);
            }
        }
        let (a_lo, a_hi) = bbox(xyz, &self.l_acc);
        let (o_lo, o_hi) = bbox(xyz, &self.l_acc_o);
        let lim_hb = 1.85 + 0.65 + PRE_EPS;
        let lim_cho = 2.35 + 0.65 + PRE_EPS;
        let lig_acc = Acc { idx: &self.l_acc, xyz, charge: &self.l_charge, nb_ptr: &self.l_nb_ptr, nb_idx: &self.l_nb_idx };
        let lig_acc_o = Acc { idx: &self.l_acc_o, xyz, charge: &self.l_charge, nb_ptr: &self.l_nb_ptr, nb_idx: &self.l_nb_idx };
        let prot_acc = Acc { idx: &self.p_acc, xyz: &self.p_xyz, charge: &self.p_charge, nb_ptr: &self.p_nb_ptr, nb_idx: &self.p_nb_idx };
        let prot_acc_o = Acc { idx: &self.p_acc_o, xyz: &self.p_xyz, charge: &self.p_charge, nb_ptr: &self.p_nb_ptr, nb_idx: &self.p_nb_idx };
        for &[hh, dd] in &self.p_don {
            if far(&self.p_xyz[hh], &a_lo, &a_hi, lim_hb) {
                continue;
            }
            let (c, ch) = self.best(&self.p_xyz[hh], &self.p_xyz[dd], self.p_charge[dd] > 0, &lig_acc, true, 1.85, 30.0, 80.0, false);
            out[if ch { 2 } else { 1 }] += c;
        }
        for &[hh, dd] in &self.l_don {
            if !inside(&xyz[hh], &self.cov_lo, &self.cov_hi) {
                continue;
            }
            let (c, ch) = self.best(&xyz[hh], &xyz[dd], self.l_charge[dd] > 0, &prot_acc, false, 1.85, 30.0, 80.0, false);
            out[if ch { 2 } else { 1 }] += c;
        }
        for &[hh, cc] in &self.l_cho {
            if !inside(&xyz[hh], &self.cov_lo, &self.cov_hi) {
                continue;
            }
            let (c, _) = self.best(&xyz[hh], &xyz[cc], false, &prot_acc_o, false, 2.35, 50.0, 100.0, true);
            out[3] += c;
        }
        for t in 0..self.p_cho_c.len() {
            if far(&self.p_cho_xyz[t], &o_lo, &o_hi, lim_cho) {
                continue;
            }
            let (c, _) = self.best(&self.p_cho_xyz[t], &self.p_xyz[self.p_cho_c[t]], false, &lig_acc_o, true, 2.35, 50.0, 100.0, true);
            out[3] += c;
        }
        for &m in &self.eq14 {
            let mx = &self.p_xyz[m];
            for &a in &self.l_acc {
                if !inside(&xyz[a], &self.cov_lo, &self.cov_hi) {
                    continue;
                }
                let fr = ramp(norm(&xyz[a], mx), 2.6, 3.0);
                if fr == 0.0 {
                    continue;
                }
                let c = w[3] * fr * Self::beta(a, &lig_acc, &xyz[a], mx, 80.0, 90.0);
                if self.l_charge[a] < 0 {
                    out[5] += w[4] * c;
                } else {
                    out[4] += c;
                }
            }
        }
        for t in 0..self.cp_m.len() {
            let mx = &self.p_xyz[self.cp_m[t]];
            let mut best = 0.0;
            let mut best_ch = false;
            for &a in &self.l_acc {
                if !inside(&xyz[a], &self.cov_lo, &self.cov_hi) {
                    continue;
                }
                let fr = ramp(norm(&xyz[a], &self.cp_xyz[t]), 0.6, 0.8);
                if fr == 0.0 {
                    continue;
                }
                let ch = self.l_charge[a] < 0;
                let mut c = w[3] * fr * Self::beta(a, &lig_acc, &xyz[a], mx, 80.0, 90.0);
                c *= if ch { w[4] } else { 1.0 };
                if c < best {
                    best = c;
                    best_ch = ch;
                }
            }
            out[if best_ch { 7 } else { 6 }] += best;
        }
        let mut tot = 0.0;
        for (t, &[i, j]) in self.clash_pairs.iter().enumerate() {
            let (a, b) = (&xyz[i], &xyz[j]);
            let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
            let d2 = dx * dx + dy * dy + dz * dz;
            let rc = self.clash_rc[t];
            if d2 > rc * rc * (1.0 + PRE_EPS) {
                continue;
            }
            let r = d2.sqrt();
            if r <= rc {
                tot += w[6] * (rc * rc - r * r) / (rc * rc);
            }
        }
        out[8] = w[7] * tot;
        let mut tot = 0.0;
        for (t, q) in self.tq.iter().enumerate() {
            let d = dihedral(&xyz[q[0]], &xyz[q[1]], &xyz[q[2]], &xyz[q[3]]) - self.phi0[t];
            tot += lookup(&self.ttab[t * 360..(t + 1) * 360], d);
        }
        out[9] = w[5] * tot;
        let (mut px, mut py, mut pz) = (0.0, 0.0, 0.0);
        for &r in &self.root_heavy {
            px += xyz[r][0];
            py += xyz[r][1];
            pz += xyz[r][2];
        }
        let nr = self.root_heavy.len() as f64;
        let (px, py, pz) = (px / nr, py / nr, pz / nr);
        let mut pen = 0.0;
        for d in 0..3 {
            let q = if d == 0 { px } else if d == 1 { py } else { pz };
            let dd = pmax(self.lo[d] - q, 0.0) + pmax(q - self.hi[d], 0.0);
            pen += dd * dd;
        }
        for &a in &self.heavy {
            if !inside(&xyz[a], &self.lo, &self.hi) {
                pen += w[8];
                break;
            }
        }
        out[10] = pen;
        out
    }

    /// Numba `_all_terms(...).sum()` (ga_core._eval): ardışık toplam, başlangıç 0,0.
    pub fn score_seq(&self, xyz: &[[f64; 3]]) -> f64 {
        let t = self.terms(xyz);
        let mut s = 0.0;
        for v in t {
            s += v;
        }
        s
    }
}
