//! Bit-faithful 3x3 port of LAPACK `dgesdd` (JOBZ = 'A', the "M >= N, not much larger" path: `dgebd2`, `dbdsdc` for
//! N <= 25 through `dlasdq`/`dbdsqr`, `dormbr`). It is the routine behind NumPy's and Numba's `np.linalg.svd` that the
//! original KITE-GA Kabsch step calls, and it is here so that the Rust search reproduces the original rotation matrices
//! to the last bit instead of to about 1e-15.
//!
//! Why bits matter: the GA ranks individuals by their score. Individuals that differ only by a symmetric rotor flip
//! (a torsion byte changed by 128) have scores equal up to a few ULP, and `argsort`, the niche replacement rule and the
//! rank-based selection read those last bits. A different rounding of the Kabsch rotation therefore re-orders such
//! twins, selects other parents and sends the run down another trajectory (first divergence on DEV10 5a3q run 0 at
//! operation 15410, see `CLAUDE_GA.md`).
//!
//! The arithmetic of every step was pinned against the libraries the reference environment actually loads
//! (scipy-openblas 0.3.30, Haswell kernels) with `ga_svd_probe`-style bitwise comparisons on random matrices:
//!
//! * the reference-LAPACK Fortran routines (`dlartg`, `dlasv2`, `dlas2`, `dlasr`, `dbdsqr`, `dlapy2`, `dlarfg`, `dlarf`,
//!   `dorm2r`, `dorml2`) run without fused multiply-add;
//! * `dnrm2` is the x87 kernel: squares, their sum and the square root are rounded to a 64-bit significand and the result
//!   is stored as a double (vectors of length 1 and 2 are all `dgebd2` needs for a 3x3 matrix);
//! * `dgemv('T')` for 2 and 3 rows accumulates `fma(a0, x0, a1 x1)` and then `fma(a2, x2, .)`; `dgemv('N')` and `dger` are
//!   plain multiply-add sequences; `drot` computes `x' = fma(c, x, s y)` and `y' = fma(c, y, -(s x))`.
//!
//! [`svd3`] returns the factors of `h = U diag(s) VT` exactly as `np.linalg.svd(h)` does; [`matmul3_fma`] and
//! [`dot3_gemv`] are the two small `dgemm`/`dgemv` summation orders the Kabsch step needs on top of it.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

type M3 = [[f64; 3]; 3];

const SAFMIN_S: f64 = 2.2250738585072014e-308; // dlamch('S')
const EPS: f64 = 1.1102230246251565e-16; // dlamch('E')
const LD: usize = 3;

#[inline]
fn sign(a: f64, b: f64) -> f64 {
    a.abs().copysign(b)
}

/// Column-major index of A(i, j) in the 3x3 work arrays.
#[inline]
fn ix(i: usize, j: usize) -> usize {
    i + LD * j
}

fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// Rounds the exact value `hi + lo` (|lo| <= ulp(hi) / 2) to a 64-bit significand, the x87 extended format. The result is
/// the unevaluated sum `(hi, k)` with `k` a signed multiple of the 64-bit ulp.
fn round64(hi: f64, lo: f64) -> (f64, f64) {
    if hi == 0.0 {
        return (lo, 0.0);
    }
    let bits = hi.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if (bits & 0x000f_ffff_ffff_ffff) == 0 && lo != 0.0 && (lo < 0.0) != (hi < 0.0) {
        e -= 1; // just below a power of two the 64-bit grid is twice as fine
    }
    let ulp = 2f64.powi(e - 63);
    ((hi), (lo / ulp).round_ties_even() * ulp)
}

/// OpenBLAS x87 `dnrm2` of two elements.
fn nrm2_x87(x0: f64, x1: f64) -> f64 {
    let sq = |x: f64| {
        let (p, e) = two_prod(x, x);
        round64(p, e)
    };
    let (h0, l0) = sq(x0);
    let (h1, l1) = sq(x1);
    let (s, t) = two_sum(h0, h1);
    let (sh, sl) = two_sum(s, t + l0 + l1);
    let (sh, sl) = round64(sh, sl);
    let (sh, sl) = two_sum(sh, sl);
    let r = sh.sqrt();
    if r == 0.0 {
        return 0.0;
    }
    let (p, pe) = two_prod(r, r);
    let corr = (((sh - p) - pe) + sl) / (2.0 * r);
    let (rh, rl) = two_sum(r, corr);
    let (rh, rk) = round64(rh, rl);
    rh + rk
}

fn dnrm2(x: &[f64]) -> f64 {
    match x.len() {
        0 => 0.0,
        1 => x[0].abs(),
        2 => nrm2_x87(x[0], x[1]),
        _ => x.iter().map(|v| v * v).sum::<f64>().sqrt(),
    }
}

fn dlapy2(x: f64, y: f64) -> f64 {
    let (xa, ya) = (x.abs(), y.abs());
    let w = xa.max(ya);
    let z = xa.min(ya);
    if z == 0.0 || w > f64::MAX {
        w
    } else {
        let q = z / w;
        w * (1.0 + q * q).sqrt()
    }
}

/// `dlarfg` on `alpha` and the vector `x`; returns tau.
fn dlarfg(alpha: &mut f64, x: &mut [f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    let mut xnorm = dnrm2(x);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    let safmin = SAFMIN_S / EPS;
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            for v in x.iter_mut() {
                *v *= rsafmn;
            }
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = dnrm2(x);
        beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    }
    let tau = (beta - *alpha) / beta;
    let scale = 1.0 / (*alpha - beta);
    for v in x.iter_mut() {
        *v *= scale;
    }
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

/// `dlarf` on the m x n block of `a` starting at (r0, c0); `v` is a copy of the reflector vector.
fn dlarf(a: &mut [f64; 9], left: bool, m: usize, n: usize, v: &[f64], tau: f64, r0: usize, c0: usize) {
    let mut lastv = 0usize;
    let mut lastc = 0usize;
    if tau != 0.0 {
        lastv = if left { m } else { n };
        while lastv > 0 && v[lastv - 1] == 0.0 {
            lastv -= 1;
        }
        let c = |i: usize, j: usize| a[ix(r0 + i, c0 + j)];
        lastc = if left {
            // iladlc(lastv, n): last non-zero column of C(0..lastv, :)
            if n == 0 {
                0
            } else if c(0, n - 1) != 0.0 || (lastv > 0 && c(lastv - 1, n - 1) != 0.0) {
                n
            } else {
                let mut found = 0;
                'cols: for j in (0..n).rev() {
                    for i in 0..lastv {
                        if c(i, j) != 0.0 {
                            found = j + 1;
                            break 'cols;
                        }
                    }
                }
                found
            }
        } else if m == 0 {
            // iladlr(m, lastv): last non-zero row of C(:, 0..lastv)
            0
        } else if c(m - 1, 0) != 0.0 || (lastv > 0 && c(m - 1, lastv - 1) != 0.0) {
            m
        } else {
            let mut res = 0usize;
            for j in 0..lastv {
                let mut i = m as isize;
                while i >= 1 && c(i as usize - 1, j) == 0.0 {
                    i -= 1;
                }
                res = res.max(i.max(0) as usize);
            }
            res
        };
    }
    if lastv == 0 {
        return;
    }
    let mut work = [0.0f64; 3];
    if left {
        // dgemv('T'): work[j] = sum_i C(i, j) v[i]
        for j in 0..lastc {
            let c = |i: usize| a[ix(r0 + i, c0 + j)];
            work[j] = match lastv {
                1 => c(0) * v[0],
                2 => c(0).mul_add(v[0], c(1) * v[1]),
                _ => c(2).mul_add(v[2], c(0).mul_add(v[0], c(1) * v[1])),
            };
        }
        // dger: C(i, j) += (-tau work[j]) v[i]
        for j in 0..lastc {
            let t = (-tau) * work[j];
            for i in 0..lastv {
                let p = ix(r0 + i, c0 + j);
                a[p] += t * v[i];
            }
        }
    } else {
        // dgemv('N'): work[i] = sum_j C(i, j) v[j]
        for i in 0..lastc {
            let mut temp = 0.0f64;
            for j in 0..lastv {
                temp += a[ix(r0 + i, c0 + j)] * v[j];
            }
            work[i] = temp;
        }
        // dger: C(i, j) += (-tau v[j]) work[i]
        for j in 0..lastv {
            let t = (-tau) * v[j];
            for i in 0..lastc {
                let p = ix(r0 + i, c0 + j);
                a[p] += t * work[i];
            }
        }
    }
}

/// `dgebd2` for a 3x3 matrix (upper bidiagonal form).
fn dgebd2(a: &mut [f64; 9], d: &mut [f64; 3], e: &mut [f64; 3], tauq: &mut [f64; 3], taup: &mut [f64; 3]) {
    let (m, n) = (3usize, 3usize);
    for i in 0..n {
        let mut alpha = a[ix(i, i)];
        let mut x: Vec<f64> = (i + 1..m).map(|r| a[ix(r, i)]).collect();
        tauq[i] = dlarfg(&mut alpha, &mut x);
        for (k, r) in (i + 1..m).enumerate() {
            a[ix(r, i)] = x[k];
        }
        d[i] = alpha;
        a[ix(i, i)] = 1.0;
        if i < n - 1 {
            let v: Vec<f64> = (i..m).map(|r| a[ix(r, i)]).collect();
            dlarf(a, true, m - i, n - i - 1, &v, tauq[i], i, i + 1);
        }
        a[ix(i, i)] = d[i];
        if i < n - 1 {
            let mut alpha = a[ix(i, i + 1)];
            let mut x: Vec<f64> = (i + 2..n).map(|c| a[ix(i, c)]).collect();
            taup[i] = dlarfg(&mut alpha, &mut x);
            for (k, c) in (i + 2..n).enumerate() {
                a[ix(i, c)] = x[k];
            }
            e[i] = alpha;
            a[ix(i, i + 1)] = 1.0;
            let v: Vec<f64> = (i + 1..n).map(|c| a[ix(i, c)]).collect();
            dlarf(a, false, m - i - 1, n - i - 1, &v, taup[i], i + 1, i + 1);
            a[ix(i, i + 1)] = e[i];
        } else {
            taup[i] = 0.0;
        }
    }
}

/// `dormbr('Q', 'L', 'N', 3, 3, 3)`, i.e. `dorm2r('L', 'N')`: C := Q C.
fn dormqr_ln(a: &mut [f64; 9], tau: &[f64; 3], c: &mut [f64; 9]) {
    let (m, n, k) = (3usize, 3usize, 3usize);
    for i in (0..k).rev() {
        let aii = a[ix(i, i)];
        a[ix(i, i)] = 1.0;
        let v: Vec<f64> = (i..m).map(|r| a[ix(r, i)]).collect();
        dlarf(c, true, m - i, n, &v, tau[i], i, 0);
        a[ix(i, i)] = aii;
    }
}

/// `dormbr('P', 'R', 'T', 3, 3, 3)`, i.e. `dorml2('R', 'N', 3, 2, 2)` on A(0, 1) and C(0, 1): C := C P^T.
fn dormlq_rn(a: &mut [f64; 9], taup: &[f64; 3], c: &mut [f64; 9]) {
    let (m, n, k) = (3usize, 2usize, 2usize);
    for i in (0..k).rev() {
        let ni = n - i;
        let (ar, ac) = (i, 1 + i);
        let aii = a[ix(ar, ac)];
        a[ix(ar, ac)] = 1.0;
        let v: Vec<f64> = (0..ni).map(|t| a[ix(ar, ac + t)]).collect();
        dlarf(c, false, m, ni, &v, taup[i], 0, 1 + i);
        a[ix(ar, ac)] = aii;
    }
}

/// LAPACK 3.10+ `dlartg`: (c, s, r).
fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    let safmin = SAFMIN_S;
    let safmax = 1.0 / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / 2.0).sqrt();
    let f1 = f.abs();
    let g1 = g.abs();
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, sign(1.0, g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = sign(d, f);
        (f1 / d, g / r, r)
    } else {
        let u = safmax.min(safmin.max(f1).max(g1));
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let r = sign(d, f);
        (fs.abs() / d, gs / r, r * u)
    }
}

/// `dlas2`: (ssmin, ssmax) of [[f, g], [0, h]].
fn dlas2(f: f64, g: f64, h: f64) -> (f64, f64) {
    let (fa, ga, ha) = (f.abs(), g.abs(), h.abs());
    let fhmn = fa.min(ha);
    let fhmx = fa.max(ha);
    if fhmn == 0.0 {
        let ssmax = if fhmx == 0.0 {
            ga
        } else {
            let (mx, mn) = (fhmx.max(ga), fhmx.min(ga));
            let q = mn / mx;
            mx * (1.0 + q * q).sqrt()
        };
        (0.0, ssmax)
    } else if ga < fhmx {
        let as_ = 1.0 + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let q = ga / fhmx;
        let au = q * q;
        let c = 2.0 / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == 0.0 {
            ((fhmn * fhmx) / ga, ga)
        } else {
            let as_ = 1.0 + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let (x1, x2) = (as_ * au, at * au);
            let c = 1.0 / ((1.0 + x1 * x1).sqrt() + (1.0 + x2 * x2).sqrt());
            let mut ssmin = (fhmn * c) * au;
            ssmin += ssmin;
            (ssmin, ga / (c + c))
        }
    }
}

/// `dlasv2`: returns (ssmin, ssmax, snr, csr, snl, csl).
fn dlasv2(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = h.abs();
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let (mut ssmin, mut ssmax, clt, crt, slt, srt);
    if ga == 0.0 {
        ssmin = ha;
        ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        let mut gasmal = true;
        let (mut cl, mut cr, mut sl, mut sr) = (0.0, 0.0, 0.0, 0.0);
        ssmin = 0.0;
        ssmax = 0.0;
        if ga > fa {
            pmax = 2;
            if fa / ga < EPS {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > 1.0 { fa / (ga / ha) } else { (fa / ga) * ha };
                cl = 1.0;
                sl = ht / gt;
                sr = 1.0;
                cr = ft / gt;
            }
        }
        if gasmal {
            let d = fa - ha;
            let mut l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == 0.0 { m.abs() } else { (l * l + mm).sqrt() };
            let a = 0.5 * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == 0.0 {
                if l == 0.0 {
                    t = sign(2.0, ft) * sign(1.0, gt);
                } else {
                    t = gt / sign(d, ft) + m / t;
                }
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            l = (t * t + 4.0).sqrt();
            cr = 2.0 / l;
            sr = t / l;
            cl = (cr + sr * m) / a;
            sl = (ht / ft) * sr / a;
        }
        clt = cl;
        crt = cr;
        slt = sl;
        srt = sr;
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let tsign = match pmax {
        1 => sign(1.0, csr) * sign(1.0, csl) * sign(1.0, f),
        2 => sign(1.0, snr) * sign(1.0, csl) * sign(1.0, g),
        _ => sign(1.0, snr) * sign(1.0, snl) * sign(1.0, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(1.0, f) * sign(1.0, h));
    (ssmin, ssmax, snr, csr, snl, csl)
}

/// OpenBLAS `drot` (Haswell): x' = fma(c, x, s y), y' = fma(c, y, -(s x)).
#[inline]
fn drot_pair(x: f64, y: f64, c: f64, s: f64) -> (f64, f64) {
    (c.mul_add(x, s * y), c.mul_add(y, -(s * x)))
}

/// `dlasr('L', 'V', ...)` on rows r0..r0 + mm of `a` (all three columns).
fn dlasr_lv(a: &mut [f64; 9], mm: usize, c: &[f64], s: &[f64], r0: usize, forward: bool) {
    let order: Vec<usize> = if forward { (0..mm - 1).collect() } else { (0..mm - 1).rev().collect() };
    for j in order {
        let (ct, st) = (c[j], s[j]);
        if ct != 1.0 || st != 0.0 {
            for i in 0..3 {
                let temp = a[ix(r0 + j + 1, i)];
                a[ix(r0 + j + 1, i)] = ct * temp - st * a[ix(r0 + j, i)];
                a[ix(r0 + j, i)] = st * temp + ct * a[ix(r0 + j, i)];
            }
        }
    }
}

/// `dlasr('R', 'V', ...)` on columns c0..c0 + nn of `a` (all three rows).
fn dlasr_rv(a: &mut [f64; 9], nn: usize, c: &[f64], s: &[f64], c0: usize, forward: bool) {
    let order: Vec<usize> = if forward { (0..nn - 1).collect() } else { (0..nn - 1).rev().collect() };
    for j in order {
        let (ct, st) = (c[j], s[j]);
        if ct != 1.0 || st != 0.0 {
            for i in 0..3 {
                let temp = a[ix(i, c0 + j + 1)];
                a[ix(i, c0 + j + 1)] = ct * temp - st * a[ix(i, c0 + j)];
                a[ix(i, c0 + j)] = st * temp + ct * a[ix(i, c0 + j)];
            }
        }
    }
}

fn swap_rows(a: &mut [f64; 9], r1: usize, r2: usize) {
    for j in 0..3 {
        a.swap(ix(r1, j), ix(r2, j));
    }
}

fn swap_cols(a: &mut [f64; 9], c1: usize, c2: usize) {
    for i in 0..3 {
        a.swap(ix(i, c1), ix(i, c2));
    }
}

/// `dbdsqr('U', 3, ncvt = 3, nru = 3, ncc = 0)`; `d`, `e` are 1-based (index 0 unused). False when it does not converge.
fn dbdsqr(d: &mut [f64; 4], e: &mut [f64; 4], vt: &mut [f64; 9], u: &mut [f64; 9]) -> bool {
    let n = 3usize;
    let nm1 = n - 1;
    let nm12 = nm1 + nm1;
    let nm13 = nm12 + nm1;
    let mut work = [0.0f64; 13];
    let eps = EPS;
    let unfl = SAFMIN_S;
    let tolmul = 10.0f64.max(100.0f64.min(eps.powf(-0.125)));
    let tol = tolmul * eps;
    let mut smax = 0.0f64;
    for i in 1..=n {
        smax = smax.max(d[i].abs());
    }
    for i in 1..n {
        smax = smax.max(e[i].abs());
    }
    let mut smin;
    let mut sminoa = d[1].abs();
    if sminoa != 0.0 {
        let mut mu = sminoa;
        for i in 2..=n {
            mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
            sminoa = sminoa.min(mu);
            if sminoa == 0.0 {
                break;
            }
        }
    }
    sminoa /= (n as f64).sqrt();
    let thresh = (tol * sminoa).max(6.0 * (n as f64 * (n as f64 * unfl)));
    let maxitdivn = 6 * n as isize;
    let mut iterdivn = 0isize;
    let mut iter: isize = -1;
    let mut oldll: isize = -1;
    let mut oldm: isize = -1;
    let mut idir = 0;
    let mut m = n;
    'main: loop {
        if m <= 1 {
            break;
        }
        if iter >= n as isize {
            iter -= n as isize;
            iterdivn += 1;
            if iterdivn >= maxitdivn {
                return false;
            }
        }
        smax = d[m].abs();
        let mut ll: usize = 0;
        let mut split = false;
        for lll in 1..m {
            let l = m - lll;
            let abss = d[l].abs();
            let abse = e[l].abs();
            if abse <= thresh {
                ll = l;
                split = true;
                break;
            }
            smax = smax.max(abss).max(abse);
        }
        if split {
            e[ll] = 0.0;
            if ll == m - 1 {
                m -= 1;
                continue 'main;
            }
        } else {
            ll = 0;
        }
        ll += 1;
        if ll == m - 1 {
            // 2 x 2 block
            let (sigmn, sigmx, sinr, cosr, sinl, cosl) = dlasv2(d[m - 1], e[m - 1], d[m]);
            d[m - 1] = sigmx;
            e[m - 1] = 0.0;
            d[m] = sigmn;
            for j in 0..3 {
                let (x, y) = (vt[ix(m - 2, j)], vt[ix(m - 1, j)]);
                let (nx, ny) = drot_pair(x, y, cosr, sinr);
                vt[ix(m - 2, j)] = nx;
                vt[ix(m - 1, j)] = ny;
            }
            for i in 0..3 {
                let (x, y) = (u[ix(i, m - 2)], u[ix(i, m - 1)]);
                let (nx, ny) = drot_pair(x, y, cosl, sinl);
                u[ix(i, m - 2)] = nx;
                u[ix(i, m - 1)] = ny;
            }
            m -= 2;
            continue 'main;
        }
        if ll as isize > oldm || (m as isize) < oldll {
            idir = if d[ll].abs() >= d[m].abs() { 1 } else { 2 };
        }
        if idir == 1 {
            if e[m - 1].abs() <= tol.abs() * d[m].abs() {
                e[m - 1] = 0.0;
                continue 'main;
            }
            let mut mu = d[ll].abs();
            smin = mu;
            for lll in ll..m {
                if e[lll].abs() <= tol * mu {
                    e[lll] = 0.0;
                    continue 'main;
                }
                mu = d[lll + 1].abs() * (mu / (mu + e[lll].abs()));
                smin = smin.min(mu);
            }
        } else {
            if e[ll].abs() <= tol.abs() * d[ll].abs() {
                e[ll] = 0.0;
                continue 'main;
            }
            let mut mu = d[m].abs();
            smin = mu;
            for lll in (ll..m).rev() {
                if e[lll].abs() <= tol * mu {
                    e[lll] = 0.0;
                    continue 'main;
                }
                mu = d[lll].abs() * (mu / (mu + e[lll].abs()));
                smin = smin.min(mu);
            }
        }
        oldll = ll as isize;
        oldm = m as isize;
        let mut shift;
        if n as f64 * tol * (smin / smax) <= eps.max(0.01 * tol) {
            shift = 0.0;
        } else {
            let sll;
            if idir == 1 {
                sll = d[ll].abs();
                shift = dlas2(d[m - 1], e[m - 1], d[m]).0;
            } else {
                sll = d[m].abs();
                shift = dlas2(d[ll], e[ll], d[ll + 1]).0;
            }
            if sll > 0.0 {
                let q = shift / sll;
                if q * q < eps {
                    shift = 0.0;
                }
            }
        }
        iter += (m - ll) as isize;
        let len = m - ll + 1;
        if shift == 0.0 {
            if idir == 1 {
                let mut cs = 1.0;
                let mut oldcs = 1.0;
                let mut oldsn = 0.0;
                for i in ll..m {
                    let (c1, sn, r) = dlartg(d[i] * cs, e[i]);
                    cs = c1;
                    if i > ll {
                        e[i - 1] = oldsn * r;
                    }
                    let (c2, s2, r2) = dlartg(oldcs * r, d[i + 1] * sn);
                    oldcs = c2;
                    oldsn = s2;
                    d[i] = r2;
                    work[i - ll + 1] = cs;
                    work[i - ll + 1 + nm1] = sn;
                    work[i - ll + 1 + nm12] = oldcs;
                    work[i - ll + 1 + nm13] = oldsn;
                }
                let h = d[m] * cs;
                d[m] = h * oldcs;
                e[m - 1] = h * oldsn;
                dlasr_lv(vt, len, &work[1..len].to_vec(), &work[n..n + len - 1].to_vec(), ll - 1, true);
                dlasr_rv(u, len, &work[nm12 + 1..nm12 + len].to_vec(), &work[nm13 + 1..nm13 + len].to_vec(), ll - 1, true);
                if e[m - 1].abs() <= thresh {
                    e[m - 1] = 0.0;
                }
            } else {
                let mut cs = 1.0;
                let mut oldcs = 1.0;
                let mut oldsn = 0.0;
                for i in (ll + 1..=m).rev() {
                    let (c1, sn, r) = dlartg(d[i] * cs, e[i - 1]);
                    cs = c1;
                    if i < m {
                        e[i] = oldsn * r;
                    }
                    let (c2, s2, r2) = dlartg(oldcs * r, d[i - 1] * sn);
                    oldcs = c2;
                    oldsn = s2;
                    d[i] = r2;
                    work[i - ll] = cs;
                    work[i - ll + nm1] = -sn;
                    work[i - ll + nm12] = oldcs;
                    work[i - ll + nm13] = -oldsn;
                }
                let h = d[ll] * cs;
                d[ll] = h * oldcs;
                e[ll] = h * oldsn;
                dlasr_lv(vt, len, &work[nm12 + 1..nm12 + len].to_vec(), &work[nm13 + 1..nm13 + len].to_vec(), ll - 1, false);
                dlasr_rv(u, len, &work[1..len].to_vec(), &work[n..n + len - 1].to_vec(), ll - 1, false);
                if e[ll].abs() <= thresh {
                    e[ll] = 0.0;
                }
            }
        } else if idir == 1 {
            let mut f = (d[ll].abs() - shift) * (sign(1.0, d[ll]) + shift / d[ll]);
            let mut g = e[ll];
            for i in ll..m {
                let (cosr, sinr, r) = dlartg(f, g);
                if i > ll {
                    e[i - 1] = r;
                }
                f = cosr * d[i] + sinr * e[i];
                e[i] = cosr * e[i] - sinr * d[i];
                g = sinr * d[i + 1];
                d[i + 1] = cosr * d[i + 1];
                let (cosl, sinl, r) = dlartg(f, g);
                d[i] = r;
                f = cosl * e[i] + sinl * d[i + 1];
                d[i + 1] = cosl * d[i + 1] - sinl * e[i];
                if i < m - 1 {
                    g = sinl * e[i + 1];
                    e[i + 1] = cosl * e[i + 1];
                }
                work[i - ll + 1] = cosr;
                work[i - ll + 1 + nm1] = sinr;
                work[i - ll + 1 + nm12] = cosl;
                work[i - ll + 1 + nm13] = sinl;
            }
            e[m - 1] = f;
            dlasr_lv(vt, len, &work[1..len].to_vec(), &work[n..n + len - 1].to_vec(), ll - 1, true);
            dlasr_rv(u, len, &work[nm12 + 1..nm12 + len].to_vec(), &work[nm13 + 1..nm13 + len].to_vec(), ll - 1, true);
            if e[m - 1].abs() <= thresh {
                e[m - 1] = 0.0;
            }
        } else {
            let mut f = (d[m].abs() - shift) * (sign(1.0, d[m]) + shift / d[m]);
            let mut g = e[m - 1];
            for i in (ll + 1..=m).rev() {
                let (cosr, sinr, r) = dlartg(f, g);
                if i < m {
                    e[i] = r;
                }
                f = cosr * d[i] + sinr * e[i - 1];
                e[i - 1] = cosr * e[i - 1] - sinr * d[i];
                g = sinr * d[i - 1];
                d[i - 1] = cosr * d[i - 1];
                let (cosl, sinl, r) = dlartg(f, g);
                d[i] = r;
                f = cosl * e[i - 1] + sinl * d[i - 1];
                d[i - 1] = cosl * d[i - 1] - sinl * e[i - 1];
                if i > ll + 1 {
                    g = sinl * e[i - 2];
                    e[i - 2] = cosl * e[i - 2];
                }
                work[i - ll] = cosr;
                work[i - ll + nm1] = -sinr;
                work[i - ll + nm12] = cosl;
                work[i - ll + nm13] = -sinl;
            }
            e[ll] = f;
            if e[ll].abs() <= thresh {
                e[ll] = 0.0;
            }
            dlasr_lv(vt, len, &work[nm12 + 1..nm12 + len].to_vec(), &work[nm13 + 1..nm13 + len].to_vec(), ll - 1, false);
            dlasr_rv(u, len, &work[1..len].to_vec(), &work[n..n + len - 1].to_vec(), ll - 1, false);
        }
    }
    // make the singular values positive, then sort them into decreasing order
    for i in 1..=n {
        if d[i] < 0.0 {
            d[i] = -d[i];
            for j in 0..3 {
                vt[ix(i - 1, j)] *= -1.0;
            }
        }
    }
    for i in 1..n {
        let mut isub = 1usize;
        let mut smin = d[1];
        for j in 2..=(n + 1 - i) {
            if d[j] <= smin {
                isub = j;
                smin = d[j];
            }
        }
        if isub != n + 1 - i {
            d[isub] = d[n + 1 - i];
            d[n + 1 - i] = smin;
            swap_rows(vt, isub - 1, n - i);
            swap_cols(u, isub - 1, n - i);
        }
    }
    true
}

/// `np.linalg.svd(h)` for a 3x3 matrix given in row-major rows: `(U, s, VT)` with `h = U diag(s) VT`, both factors as
/// row-major rows. `None` when the matrix has a NaN, lies outside the range LAPACK would rescale, or the iteration fails
/// (callers then fall back to another SVD).
pub fn svd3(h: &M3) -> Option<(M3, [f64; 3], M3)> {
    let mut a = [0.0f64; 9];
    let mut anrm = 0.0f64;
    for i in 0..3 {
        for j in 0..3 {
            if h[i][j].is_nan() {
                return None;
            }
            a[ix(i, j)] = h[i][j];
            anrm = anrm.max(h[i][j].abs());
        }
    }
    let smlnum = SAFMIN_S.sqrt() / (2.0 * EPS);
    if anrm > 0.0 && (anrm < smlnum || anrm > 1.0 / smlnum) {
        return None; // dgesdd would rescale; not needed for ligand-sized coordinates
    }
    let (mut d, mut e0, mut tauq, mut taup) = ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
    dgebd2(&mut a, &mut d, &mut e0, &mut tauq, &mut taup);
    // dbdsdc('U', 'I', 3): U = VT = I, then dlasdq -> dbdsqr
    let mut u = [0.0f64; 9];
    let mut vt = [0.0f64; 9];
    for i in 0..3 {
        u[ix(i, i)] = 1.0;
        vt[ix(i, i)] = 1.0;
    }
    let mut d1 = [0.0, d[0], d[1], d[2]];
    let mut e1 = [0.0, e0[0], e0[1], 0.0];
    if !dbdsqr(&mut d1, &mut e1, &mut vt, &mut u) {
        return None;
    }
    // dlasdq: selection sort into ascending order, dbdsdc: back into descending order (swaps only)
    for i in 1..=3usize {
        let mut isub = i;
        let mut smin = d1[i];
        for j in i + 1..=3 {
            if d1[j] < smin {
                isub = j;
                smin = d1[j];
            }
        }
        if isub != i {
            d1[isub] = d1[i];
            d1[i] = smin;
            swap_rows(&mut vt, isub - 1, i - 1);
            swap_cols(&mut u, isub - 1, i - 1);
        }
    }
    for ii in 2..=3usize {
        let i = ii - 1;
        let mut kk = i;
        let mut p = d1[i];
        for j in ii..=3 {
            if d1[j] > p {
                kk = j;
                p = d1[j];
            }
        }
        if kk != i {
            d1[kk] = d1[i];
            d1[i] = p;
            swap_cols(&mut u, i - 1, kk - 1);
            swap_rows(&mut vt, i - 1, kk - 1);
        }
    }
    let mut a_copy = a;
    dormqr_ln(&mut a_copy, &tauq, &mut u);
    dormlq_rn(&mut a_copy, &taup, &mut vt);
    let mut um = [[0.0; 3]; 3];
    let mut vm = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            um[i][j] = u[ix(i, j)];
            vm[i][j] = vt[ix(i, j)];
        }
    }
    Some((um, [d1[1], d1[2], d1[3]], vm))
}

/// Sum of three products in the order of OpenBLAS's Haswell small `dgemm` kernel: `fma(a2, b2, fma(a1, b1, a0 b0))`.
#[inline]
pub fn dot3_gemm(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

/// Sum of three products in the order of OpenBLAS's `dgemv` tail kernel: `fma(a2, b2, fma(a0, b0, a1 b1))`.
#[inline]
pub fn dot3_gemv(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}


fn det3(m: &M3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

pub(crate) fn lapack_rotation(h: &M3) -> Option<(M3, [f64; 3])> {
    let (u, s, vt) = svd3(h)?;
    // v = vt.T; d = sign(det(v u^T)) = sign(det(v) det(u))
    let mut v = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for k in 0..3 {
            v[a][k] = vt[k][a];
        }
    }
    let d = (det3(&v) * det3(&u)).signum();
    let dm = [1.0, 1.0, d];
    let mut r = [[0.0f64; 3]; 3];
    for a in 0..3 {
        let vd = [v[a][0] * dm[0], v[a][1] * dm[1], v[a][2] * dm[2]];
        for b in 0..3 {
            r[a][b] = dot3_gemm(vd, u[b]);
        }
    }
    Some((r, s))
}
