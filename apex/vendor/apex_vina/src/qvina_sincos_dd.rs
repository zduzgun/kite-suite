//! Sine and cosine of QVina half angles with compensated binary64 arithmetic.
//! The table knots are exact multiples of 1/128 in the reduced first octant.
#[derive(Clone, Copy)]
struct Double(f64, f64);

impl Double {
    #[inline]
    fn add(self, other: Self) -> Self {
        let sum = self.0 + other.0;
        let v = sum - self.0;
        let error = (self.0 - (sum - v)) + (other.0 - v) + self.1 + other.1;
        let hi = sum + error;
        Self(hi, (sum - hi) + error)
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        let prod = self.0 * other.0;
        let error = self.0.mul_add(other.0, -prod) + self.0 * other.1 + self.1 * other.0;
        let hi = prod + error;
        Self(hi, (prod - hi) + error)
    }

    #[inline]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}

include!("qvina_sincos_table.rs");

#[inline]
pub fn sin_cos_half(angle: f64) -> (f64, f64) {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
    // pi/2 - FRAC_PI_2, rounded independently for compensated reduction.
    const HALF_PI_TAIL: f64 = 6.123233995736766e-17;
    let x = angle.abs();
    if x < 7.450580596923828e-9 {
        return (angle, 1.0);
    }
    if !(x <= FRAC_PI_2) {
        return angle.sin_cos();
    }
    let swap = x > FRAC_PI_4;
    let (high, low) = if swap {
        (FRAC_PI_2 - x, HALF_PI_TAIL)
    } else {
        (x, 0.0)
    };
    let knot = (high * 128.0 + 0.5) as usize;
    let r = Double(high - knot as f64 / 128.0, low);
    let rr = r.mul(r);
    let sine_tail = P3.mul(rr).add(P2).mul(rr).add(P1).mul(rr).add(P0);
    let cos_tail = P7.mul(rr).add(P6).mul(rr).add(P5).mul(rr).add(P4);
    let sine = r.add(r.mul(rr).mul(sine_tail));
    let cosine = Double(1.0, 0.0).add(rr.mul(cos_tail));
    let [s, c] = SINCOS_KNOTS[knot];
    let sin_reduced = sine.mul(c).add(cosine.mul(s)).0;
    let cos_reduced = cosine.mul(c).add(sine.mul(s).neg()).0;
    let (sine, cosine) = if swap {
        (cos_reduced, sin_reduced)
    } else {
        (sin_reduced, cos_reduced)
    };
    (sine.copysign(angle), cosine)
}

#[cfg(test)]
mod tests {
    use super::sin_cos_half;

    #[test]
    fn pinned_4zxy_torsion_has_native_rounding() {
        let angle = f64::from_bits(0x3ff1_b9ad_db10_ca11);
        let (sine, cosine) = sin_cos_half(angle);
        assert_eq!(sine.to_bits(), 0x3fec_a1a5_ff28_228d);
        assert_eq!(cosine.to_bits(), 0x3fdc_9522_aff2_9521);
        assert_eq!(sin_cos_half(-angle), (-sine, cosine));
        assert_eq!(sin_cos_half(-0.0).0.to_bits(), (-0.0f64).to_bits());
    }
}
