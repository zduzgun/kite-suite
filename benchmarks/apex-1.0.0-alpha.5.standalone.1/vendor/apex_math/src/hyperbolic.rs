// Adapted from glibc 2.39 sysdeps/ieee754/dbl-64/{s_expm1.c,s_tanh.c}.
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
//
// The expm1 polynomial ordering was modified by Naohiko Shimizu/Tokai
// University, Japan, 1997/08/25. Fused operations below follow glibc's
// x86-64 FMA implementation as selected on the Linux reference CPU.

const LN2_HI: f64 = f64::from_bits(0x3fe62e42fee00000);
const LN2_LO: f64 = f64::from_bits(0x3dea39ef35793c76);

#[inline(always)]
fn add_to_exponent(value: f64, exponent: i32) -> f64 {
    f64::from_bits(value.to_bits().wrapping_add((exponent as u64) << 52))
}

/// exp(x) - 1 with the reference binary64 rounding (round to nearest, even).
#[inline(always)]
pub fn expm1(mut x: f64) -> f64 {
    let high = (x.abs().to_bits() >> 32) as u32;
    if x.is_nan() {
        return x + x;
    }
    if x > f64::from_bits(0x40862e42fefa39ef) {
        return f64::INFINITY;
    }
    if high >= 0x4043687a && x.is_sign_negative() {
        return -1.0;
    }
    if high < 0x3c900000 {
        return x;
    }

    let (mut k, mut residual) = (0, 0.0);
    if high > 0x3fd62e42 {
        let (hi, lo) = if high < 0x3ff0a2b2 {
            k = if x.is_sign_negative() { -1 } else { 1 };
            (x - f64::from(k) * LN2_HI, f64::from(k) * LN2_LO)
        } else {
            k = (f64::from_bits(0x3ff71547652b82fe) * x + 0.5f64.copysign(x)) as i32;
            ((-f64::from(k)).mul_add(LN2_HI, x), f64::from(k) * LN2_LO)
        };
        x = hi - lo;
        residual = (hi - x) - lo;
    }

    let half = 0.5 * x;
    let h = x * half;
    let h2 = h * h;
    let h4 = h2 * h2;
    let r1 = h.mul_add(f64::from_bits(0xbfa11111111110f4), 1.0);
    let r2 = h.mul_add(
        f64::from_bits(0xbf14ce199eaadbb7),
        f64::from_bits(0x3f5a01a019fe5585),
    );
    let r3 = h.mul_add(
        f64::from_bits(0xbe8afdb76e09c32d),
        f64::from_bits(0x3ed0cfca86e65239),
    );
    let r = h4.mul_add(r3, h2.mul_add(r2, r1));
    let t = (-r).mul_add(half, 3.0);
    let e = h * ((r - t) / (-x).mul_add(t, 6.0));
    if k == 0 {
        return x - x.mul_add(e, -h);
    }
    let e = x.mul_add(e - residual, -residual) - h;
    match k {
        -1 => (x - e).mul_add(0.5, -0.5),
        1 if x < -0.25 => -2.0 * (e - (x + 0.5)),
        1 => (x - e).mul_add(2.0, 1.0),
        2..=19 => {
            let one_minus_pow =
                f64::from_bits(u64::from(0x3ff00000_u32 - (0x200000_u32 >> k)) << 32);
            add_to_exponent(one_minus_pow - (e - x), k)
        }
        20..=56 => {
            let pow = add_to_exponent(1.0, -k);
            add_to_exponent((x - (e + pow)) + 1.0, k)
        }
        _ => add_to_exponent(1.0 - (e - x), k) - 1.0,
    }
}

#[inline(always)]
pub fn tanh(x: f64) -> f64 {
    if x.is_nan() {
        return x + x;
    }
    let magnitude = x.abs();
    let high = (magnitude.to_bits() >> 32) as u32;
    if high < 0x3c800000 {
        return x * (1.0 + x);
    }
    let result = if magnitude >= 22.0 {
        1.0
    } else if magnitude >= 1.0 {
        1.0 - 2.0 / (expm1(2.0 * magnitude) + 2.0)
    } else {
        let t = expm1(-2.0 * magnitude);
        -t / (t + 2.0)
    };
    result.copysign(x)
}
