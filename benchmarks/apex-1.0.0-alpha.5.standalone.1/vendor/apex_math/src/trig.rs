/*
 * IBM Accurate Mathematical Library
 * written by International Business Machines Corp.
 * Copyright (C) 2001-2024 Free Software Foundation, Inc.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU  Lesser General Public License
 * along with this program; if not, see <https://www.gnu.org/licenses/>.
 */
// Rust translation of glibc 2.39 dbl-64 s_sin.c, s_sincos.c, branred.c
// and their tables. Explicitly reproduce the x86_64 FMA contraction points.
// The reference uses round-to-nearest, ties-to-even.
include!("trig_table.rs");

const BIG: f64 = 52776558133248.0;
const TO_INT: f64 = 6755399441055744.0;
const HALF_PI: f64 = 1.5707963267948966;
const HALF_PI_LOW: f64 = 6.123233995736766e-17;
const MP1: f64 = 1.5707963407039642;
const MP2: f64 = -1.3909067564377153e-8;
const PP3: f64 = -4.97899623147991e-17;
const PP4: f64 = -1.9034889620193266e-25;
const INV_HALF_PI: f64 = 0.6366197723675814;
const SN3: f64 = -1.66666666666664880952546298448555e-01;
const SN5: f64 = 8.33333214285722277379541354343671e-03;
const CS2: f64 = 4.99999999999999999999950396842453e-01;
const CS4: f64 = -4.16666666666664434524222570944589e-02;
const CS6: f64 = 1.38888874007937613028114285595617e-03;

#[inline(always)]
fn table_remainder(x: f64) -> (f64, [f64; 4]) {
    let rounded = BIG + x.abs();
    let values = SIN_COS_TABLE[rounded.to_bits() as u32 as usize].map(f64::from_bits);
    (x.abs() - (rounded - BIG), values)
}

#[inline(always)]
fn do_cos(x: f64, dx: f64) -> f64 {
    let (remainder, [sn, ssn, cs, ccs]) = table_remainder(x);
    let r = remainder + if x < 0.0 { -dx } else { dx };
    let xx = r * r;
    let s = (r * xx).mul_add(xx.mul_add(SN5, SN3), r);
    let c = xx * xx.mul_add(xx.mul_add(CS6, CS4), CS2);
    let correction = (-sn).mul_add(s, (-cs).mul_add(c, (-s).mul_add(ssn, ccs)));
    cs + correction
}

#[inline(always)]
fn do_sin(x: f64, dx: f64) -> f64 {
    if x.abs() < 0.126 {
        let xx = x * x;
        let series = (-2.5022014848318398e-8_f64)
            .mul_add(xx, 2.755729806860771e-6)
            .mul_add(xx, -0.00019841269834414642)
            .mul_add(xx, 0.008333333333332329)
            .mul_add(xx, -0.16666666666666666);
        return x + series.mul_add(x, -0.5 * dx).mul_add(xx, dx);
    }
    let (r, [sn, ssn, cs, ccs]) = table_remainder(x);
    let dx = if x <= 0.0 { -dx } else { dx };
    let xx = r * r;
    let s = r + (r * xx).mul_add(xx.mul_add(SN5, SN3), dx);
    let c = r.mul_add(dx, xx * xx.mul_add(xx.mul_add(CS6, CS4), CS2));
    let correction = cs.mul_add(s, (-sn).mul_add(c, s.mul_add(ccs, ssn)));
    (sn + correction).copysign(x)
}

// Return the quadrant and a double-length remainder after division by pi/2.
#[inline(always)]
fn reduce(x: f64, key: u32) -> (u32, f64, f64) {
    if key >= 0x419921fb {
        return big_reduce(x);
    }
    let rounded = x.mul_add(INV_HALF_PI, TO_INT);
    let xn = rounded - TO_INT;
    let y = (-xn).mul_add(MP2, (-xn).mul_add(MP1, x));
    let t2 = (-xn).mul_add(PP3, y);
    let db = (-xn).mul_add(PP3, y - t2);
    let b = (-xn).mul_add(PP4, t2);
    (
        rounded.to_bits() as u32 & 3,
        b,
        db + (-xn).mul_add(PP4, t2 - b),
    )
}

const SPLIT: f64 = 134217729.0;

#[inline(always)]
fn split_part(x: f64) -> (f64, f64, f64) {
    let exponent = ((x.to_bits() >> 52) & 2047) as i32;
    let k = ((exponent - 450) / 24).max(0) as usize;
    let mut scale = f64::from_bits(0x63f0000000000000 - ((k as u64 * 24) << 52));
    let mut r = [0.0; 6];
    for (i, digit) in r.iter_mut().enumerate() {
        *digit = x * TWO_OVER_PI[k + i] * scale;
        scale *= f64::from_bits(0x3e70000000000000);
    }
    let mut sum = 0.0;
    for digit in &mut r[..3] {
        let integer = (*digit + TO_INT) - TO_INT;
        sum += integer;
        *digit -= integer;
    }
    let mut t: f64 = r.iter().rev().copied().sum();
    let tail = (((((r[0] - t) + r[1]) + r[2]) + r[3]) + r[4]) + r[5];
    let integer = (t + TO_INT) - TO_INT;
    sum += integer;
    t -= integer;
    let high = t + tail;
    let four = TO_INT * 4.0;
    (sum - ((sum + four) - four), high, (t - high) + tail)
}

#[inline(always)]
fn big_reduce(x: f64) -> (u32, f64, f64) {
    let scaled = x * f64::from_bits(0x1a70000000000000);
    let t = scaled * SPLIT;
    let high = t - (t - scaled);
    let (sum1, b1, bb1) = split_part(high);
    let (sum2, b2, bb2) = split_part(scaled - high);
    let mut sum = sum1 + sum2;
    let mut b = b1 + b2;
    let bb = if b1.abs() > b2.abs() {
        (b1 - b) + b2
    } else {
        (b2 - b) + b1
    };
    if b > 0.5 {
        b -= 1.0;
        sum += 1.0;
    } else if b < -0.5 {
        b += 1.0;
        sum -= 1.0;
    }
    let s = b + ((bb + bb1) + bb2);
    let t = ((b - s) + bb) + (bb1 + bb2);
    let split = s * SPLIT;
    let t1 = split - (split - s);
    let t2 = s - t1;
    let b = s * HALF_PI;
    let mp2_br = f64::from_bits(0xbe4dde9740000000);
    let bb = (((t1 * MP1 - b) + t1 * mp2_br) + t2 * MP1)
        + ((t2 * mp2_br + s * HALF_PI_LOW) + t * HALF_PI);
    let high = b + bb;
    (sum as i32 as u32 & 3, high, (b - high) + bb)
}

#[inline(always)]
fn key(x: f64) -> u32 {
    (x.abs().to_bits() >> 32) as u32
}

#[inline(always)]
fn quadrant(n: u32, a: f64, da: f64) -> f64 {
    let y = if n & 1 == 0 {
        do_sin(a, da)
    } else {
        do_cos(a, da)
    };
    if n & 2 == 0 {
        y
    } else {
        -y
    }
}

#[inline(always)]
pub fn sin(x: f64) -> f64 {
    match key(x) {
        0..0x3e500000 => x,
        0x3e500000..0x3feb6000 => do_sin(x, 0.0),
        0x3feb6000..0x400368fd => do_cos(HALF_PI - x.abs(), HALF_PI_LOW).copysign(x),
        k @ 0x400368fd..0x7ff00000 => {
            let (n, a, da) = reduce(x, k);
            quadrant(n, a, da)
        }
        _ => x / x,
    }
}

#[inline(always)]
pub fn cos(x: f64) -> f64 {
    match key(x) {
        0..0x3e400000 => 1.0,
        0x3e400000..0x3feb6000 => do_cos(x, 0.0),
        0x3feb6000..0x400368fd => {
            let y = HALF_PI - x.abs();
            let a = y + HALF_PI_LOW;
            do_sin(a, (y - a) + HALF_PI_LOW)
        }
        k @ 0x400368fd..0x7ff00000 => {
            let (n, a, da) = reduce(x, k);
            quadrant(n + 1, a, da)
        }
        _ => x / x,
    }
}

#[inline(always)]
pub fn sin_cos(x: f64) -> (f64, f64) {
    match key(x) {
        0..0x3e400000 => (x, 1.0),
        0x3e400000..0x3feb6000 => (do_sin(x, 0.0), do_cos(x, 0.0)),
        0x3feb6000..0x400368fd => {
            let y = HALF_PI - x.abs();
            let a = y + HALF_PI_LOW;
            let da = (y - a) + HALF_PI_LOW;
            (do_cos(a, da).copysign(x), do_sin(a, da))
        }
        k @ 0x400368fd..0x7ff00000 => {
            let (n, mut a, mut da) = reduce(x, k);
            if n == 1 || n == 2 {
                a = -a;
                da = -da;
            }
            let s = do_sin(a, da);
            let c = do_cos(a, da);
            let c = if n & 2 != 0 { -c } else { c };
            if n & 1 == 0 {
                (s, c)
            } else {
                (c, s)
            }
        }
        _ => (x / x, x / x),
    }
}
