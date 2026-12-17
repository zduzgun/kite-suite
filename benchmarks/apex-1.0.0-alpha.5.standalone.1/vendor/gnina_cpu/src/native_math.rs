//! Reference float32 rounding for the GNINA CPU search.
//! Polynomial and scale-table coefficients from Arm Optimized Routines v20.02.
//! Copyright (c) 2017–2018, Arm Limited.
//! SPDX-License-Identifier: MIT

#[cfg(any(windows, test))]
mod reference {
    const EXP2_SCALES: [u64; 32] = [
        0x3ff0000000000000,
        0x3fefd9b0d3158574,
        0x3fefb5586cf9890f,
        0x3fef9301d0125b51,
        0x3fef72b83c7d517b,
        0x3fef54873168b9aa,
        0x3fef387a6e756238,
        0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715,
        0x3feef1a7373aa9cb,
        0x3feedea64c123422,
        0x3feece086061892d,
        0x3feebfdad5362a27,
        0x3feeb42b569d4f82,
        0x3feeab07dd485429,
        0x3feea47eb03a5585,
        0x3feea09e667f3bcd,
        0x3fee9f75e8ec5f74,
        0x3feea11473eb0187,
        0x3feea589994cce13,
        0x3feeace5422aa0db,
        0x3feeb737b0cdc5e5,
        0x3feec49182a3f090,
        0x3feed503b23e255d,
        0x3feee89f995ad3ad,
        0x3feeff76f2fb5e47,
        0x3fef199bdd85529c,
        0x3fef3720dcef9069,
        0x3fef5818dcfba487,
        0x3fef7c97337b9b5f,
        0x3fefa4afa2a490da,
        0x3fefd0765b6e4540,
    ];
    const EXP_C3: f64 = 1.6938359250920212e-06;
    const EXP_C2: f64 = 0.00023459809789509004;
    const EXP_C1: f64 = 0.021660849396613134;
    const INV_LN2_SCALED: f64 = 46.16624130844683;
    const INT_ROUNDING_OFFSET: f64 = 6_755_399_441_055_744.0;
    const QUADRANT_SCALE: f64 = 10680707.430881744;
    const COS: [f64; 4] = [
        -0.49999999725108224,
        0.041666623324344516,
        -0.001388676379437604,
        2.4390450703564542e-05,
    ];
    const SIN: [f64; 3] = [
        -0.16666654943701084,
        0.008332178146138854,
        -0.00019517298981385725,
    ];

    #[inline(always)]
    pub(super) fn exp(value: f32) -> f32 {
        if value.is_nan() || value == f32::INFINITY {
            return value;
        }
        if value < -103.97207641601562 {
            return 0.0;
        }
        if value > 88.72283172607422 {
            return f32::INFINITY;
        }
        let x = f64::from(value);
        let rounded = INV_LN2_SCALED.mul_add(x, INT_ROUNDING_OFFSET);
        let fraction = INV_LN2_SCALED.mul_add(x, -(rounded - INT_ROUNDING_OFFSET));
        let index = rounded.to_bits();
        let scale = f64::from_bits(EXP2_SCALES[(index & 31) as usize].wrapping_add(index << 47));
        let quadratic = EXP_C3.mul_add(fraction, EXP_C2);
        let linear = EXP_C1.mul_add(fraction, 1.0);
        (scale * quadratic.mul_add(fraction * fraction, linear)) as f32
    }

    /// Rotation inputs are normalized half angles, with at most one quadrant of reduction.
    #[inline(always)]
    pub(super) fn sin_cos(value: f32) -> (f32, f32) {
        let x = f64::from(value);
        if (value.to_bits() & 0x7ff0_0000) < 0x3980_0000 {
            return (value, 1.0);
        }
        let quadrant = (((x * QUADRANT_SCALE) as i32) + 0x80_0000) >> 24;
        let reduced = (-f64::from(quadrant)).mul_add(std::f64::consts::FRAC_PI_2, x);
        let square = reduced * reduced;
        let cube = reduced * square;
        let fourth = square * square;
        let sine = (cube * square).mul_add(
            SIN[2].mul_add(square, SIN[1]),
            SIN[0].mul_add(cube, reduced),
        );
        let cosine_middle = COS[1].mul_add(fourth, COS[0].mul_add(square, 1.0));
        let cosine = (fourth * square).mul_add(COS[3].mul_add(square, COS[2]), cosine_middle);
        match quadrant {
            -1 => (-cosine as f32, sine as f32),
            0 => (sine as f32, cosine as f32),
            1 => (cosine as f32, -sine as f32),
            _ => unreachable!("normalized half angle"),
        }
    }
}

// Inline the same reference polynomial into FMA-specialized functions. The
// generic Windows target otherwise lowers mul_add to a software library call.
#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn exp_fma(value: f32) -> f32 {
    reference::exp(value)
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "fma")]
unsafe fn sin_cos_fma(angle: f32) -> (f32, f32) {
    reference::sin_cos(angle)
}

#[inline]
/// Reference expf used by both GNINA search and the ensemble softmax.
pub fn exp(value: f32) -> f32 {
    #[cfg(windows)]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the runtime feature check also covers OS AVX state support.
            return unsafe { exp_fma(value) };
        }
        reference::exp(value)
    }
    #[cfg(not(windows))]
    {
        value.exp()
    }
}

#[inline]
pub(crate) fn sin_cos(angle: f32) -> (f32, f32) {
    #[cfg(windows)]
    {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("fma") {
            // SAFETY: the same check guards this FMA-specialized function.
            return unsafe { sin_cos_fma(angle) };
        }
        reference::sin_cos(angle)
    }
    #[cfg(not(windows))]
    {
        (angle.sin(), angle.cos())
    }
}

#[cfg(test)]
mod tests {
    use super::reference;

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn windows_dispatch_preserves_reference_bits() {
        for i in -1024..=1024 {
            let fraction = (i as f32) / 1024.0;
            let exp_input = fraction * 105.0;
            assert_eq!(
                super::exp(exp_input).to_bits(),
                reference::exp(exp_input).to_bits()
            );
            let angle = fraction * std::f32::consts::FRAC_PI_2;
            let (s, c) = super::sin_cos(angle);
            let (sr, cr) = reference::sin_cos(angle);
            assert_eq!((s.to_bits(), c.to_bits()), (sr.to_bits(), cr.to_bits()));
        }
    }

    #[test]
    fn rounding_matches_native_gnina_reference() {
        for (input, expected) in [
            (0xbdc0_3009, 0x3f69_11be),
            (0xbea3_fc08, 0x3f39_d77a),
            (0xbeec_900b, 0x3f21_47a4),
        ] {
            assert_eq!(reference::exp(f32::from_bits(input)).to_bits(), expected);
        }
        for (input, expected) in [
            (0x3c6c_f9e9, 0x3c6c_f7cc),
            (0x3c71_462c, 0x3c71_43f1),
            (0x3cc3_bc03, 0x3cc3_b73f),
        ] {
            assert_eq!(
                reference::sin_cos(f32::from_bits(input)).0.to_bits(),
                expected
            );
        }
        for (input, expected) in [
            (0x3d05_f149, 0x3f7f_dcf7),
            (0x3d6b_6e9c, 0x3f7f_93c6),
            (0x3d93_d55f, 0x3f7f_5556),
        ] {
            assert_eq!(
                reference::sin_cos(f32::from_bits(input)).1.to_bits(),
                expected
            );
        }
    }
}
