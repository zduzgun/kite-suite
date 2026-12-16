// Derived from GNU libc 2.39 e_exp.c and e_log.c, including the x86-64 FMA evaluation order.
// Copyright (C) 2018-2024 Free Software Foundation, Inc.
// SPDX-License-Identifier: LGPL-2.1-or-later
use crate::coefficients::{EXP, LOG, NEAR, POLY};

/// Binary64 exponential in round-to-nearest mode.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    const SHIFT: f64 = 6755399441055744.0;
    if x.abs() < 5.551115123125783e-17 {
        return 1.0 + x;
    }
    if x.abs() >= 1024.0 || x.is_nan() {
        return if x.is_nan() {
            x
        } else if x.is_sign_positive() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    let rounded = x.mul_add(184.6649652337873, SHIFT);
    let k = rounded.to_bits();
    let kd = rounded - SHIFT;
    let r = kd.mul_add(
        -1.2864023111638346e-14,
        kd.mul_add(-0.005415212348111709, x),
    );
    let (tail_bits, leading) = EXP[(k & 127) as usize];
    let scale_bits = leading.wrapping_add(k << 45);
    let r2 = r * r;
    let low = r.mul_add(0.16666666666665886, 0.49999999999996786);
    let high = r.mul_add(0.008333335853059549, 0.0416666808410674);
    let tmp = (r2 * r2).mul_add(high, r2.mul_add(low, f64::from_bits(tail_bits) + r));
    if x.abs() < 512.0 {
        let scale = f64::from_bits(scale_bits);
        return scale.mul_add(tmp, scale);
    }
    if x > 0.0 {
        let scale = f64::from_bits(scale_bits.wrapping_sub(1009u64 << 52));
        return f64::from_bits(2032u64 << 52) * scale.mul_add(tmp, scale);
    }
    let scale = f64::from_bits(scale_bits.wrapping_add(1022u64 << 52));
    let corr = scale * tmp;
    let mut y = scale + corr;
    if y < 1.0 {
        let lo = (scale - y) + corr;
        let hi = 1.0 + y;
        y = (hi + (((1.0 - hi) + y) + lo)) - 1.0;
    }
    f64::MIN_POSITIVE * y
}

/// Binary64 natural logarithm in round-to-nearest mode.
#[inline(always)]
pub fn log(x: f64) -> f64 {
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return x;
    }
    if (0.9375..1.064697265625).contains(&x) {
        let r = x - 1.0;
        let r2 = r * r;
        let r3 = r * r2;
        let b = &NEAR;
        let part1 = r2.mul_add(b[3], r.mul_add(b[2], b[1]));
        let part2 = r2.mul_add(b[6], r.mul_add(b[5], b[4]));
        let part3 = r3.mul_add(b[10], r2.mul_add(b[9], r.mul_add(b[8], b[7])));
        let p = r3.mul_add(r3.mul_add(part3, part2), part1);
        let rhi = (-134217728.0f64).mul_add(r, 134217728.0f64.mul_add(r, r));
        let rlo = r - rhi;
        let sq = rhi * rhi;
        let hi = sq.mul_add(b[0], r);
        let lo = (b[0] * rlo).mul_add(rhi + r, sq.mul_add(b[0], r - hi));
        return hi + r3.mul_add(p, lo);
    }
    let ix = if x < f64::MIN_POSITIVE {
        (x * 4503599627370496.0).to_bits().wrapping_sub(52u64 << 52)
    } else {
        x.to_bits()
    };
    let tmp = ix.wrapping_sub(0x3fe6000000000000);
    let (invc, logc) = LOG[((tmp >> 45) & 127) as usize];
    let k = ((tmp as i64) >> 52) as f64;
    let z = f64::from_bits(ix.wrapping_sub(tmp & (0xfffu64 << 52)));
    let r = z.mul_add(invc, -1.0);
    let w = k.mul_add(0.6931471805598903, logc);
    let hi = w + r;
    let lo = k.mul_add(5.497923018708371e-14, (w - hi) + r);
    let r2 = r * r;
    let a = &POLY;
    let p = r2.mul_add(r.mul_add(a[4], a[3]), r.mul_add(a[2], a[1]));
    hi + (r * r2).mul_add(p, r2.mul_add(a[0], lo))
}
