//! Double-precision Boost.Random draws used by QVina's C++ search.
use crate::mt19937::BoostMt19937;
#[path = "boost_random_tables.rs"]
mod tables;
use tables::{EXPONENTIAL_X, EXPONENTIAL_Y, NORMAL_X, NORMAL_Y};

pub struct Rng(pub BoostMt19937);

impl Rng {
    pub fn new(seed: u32) -> Self {
        Self(BoostMt19937::from_seed(seed))
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (self.0.next_u32() as f64 / 4294967296.0) * (hi - lo)
    }

    fn bucket(&mut self) -> (f64, usize) {
        let first = self.0.next_u32();
        let second = self.0.next_u32();
        let fraction = ((first >> 8) as f64 * (1.0 / 16777216.0)
            + (second & ((1 << 29) - 1)) as f64) * (1.0 / 536870912.0);
        (fraction, (first & 255) as usize)
    }

    fn exponential(&mut self) -> f64 {
        let mut shift = 0.0;
        loop {
            let (u, i) = self.bucket();
            let x = u * EXPONENTIAL_X[i];
            if x < EXPONENTIAL_X[i + 1] { return shift + x; }
            if i == 0 { shift += EXPONENTIAL_X[1]; continue; }
            let u = self.uniform(0.0, 1.0);
            let y = EXPONENTIAL_Y[i] + u * (EXPONENTIAL_Y[i + 1] - EXPONENTIAL_Y[i]);
            let upper = (EXPONENTIAL_X[i] - EXPONENTIAL_X[i + 1]) * u - (EXPONENTIAL_X[i] - x);
            let lower = y - (EXPONENTIAL_Y[i + 1] + (EXPONENTIAL_X[i + 1] - x) * EXPONENTIAL_Y[i + 1]);
            if upper < 0.0 && (lower < 0.0 || y < (-x).exp()) { return x + shift; }
        }
    }

    pub fn normal(&mut self) -> f64 {
        loop {
            let (u, bits) = self.bucket();
            let sign = if bits & 1 == 0 { -1.0 } else { 1.0 };
            let i = bits >> 1;
            let x = u * NORMAL_X[i];
            if x < NORMAL_X[i + 1] { return sign * x; }
            if i == 0 {
                let tail = NORMAL_X[1];
                loop {
                    let x = self.exponential() / tail;
                    let y = self.exponential();
                    if 2.0 * y > x * x { return sign * (x + tail); }
                }
            }
            let u = self.uniform(0.0, 1.0);
            let y = NORMAL_Y[i] + u * (NORMAL_Y[i + 1] - NORMAL_Y[i]);
            let dx = NORMAL_X[i] - x;
            let diagonal = (NORMAL_X[i] - NORMAL_X[i + 1]) * u - dx;
            let tangent = y - (NORMAL_Y[i] + dx * NORMAL_Y[i] * NORMAL_X[i]);
            let (upper, lower) = if NORMAL_X[i] >= 1.0 { (diagonal, tangent) } else { (tangent, diagonal) };
            if upper < 0.0 && (lower < 0.0 || y < (-(x * x / 2.0)).exp()) { return sign * x; }
        }
    }

    pub fn ball(&mut self) -> [f64; 3] {
        loop {
            let xyz = std::array::from_fn(|_| self.uniform(-1.0, 1.0));
            if crate::prep::dot3(xyz, xyz) < 1.0 { return xyz; }
        }
    }
}
