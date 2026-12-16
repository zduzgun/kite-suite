//! Exact 32-bit Mersenne Twister (`boost::mt19937`) and distributions matching
//! upstream `gnina v1.3.3` (`gninasrc/lib/random.h`, `random.cpp`, `parallel_mc.cpp:192`).

#[path = "boost_random_tables.rs"]
mod tables;
use tables::{EXPONENTIAL_X, EXPONENTIAL_Y, NORMAL_X, NORMAL_Y};

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_B0DF;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7FFF_FFFF;

#[derive(Clone, Debug)]
pub struct BoostMt19937 {
    mt: [u32; N],
    mti: usize,
}

impl BoostMt19937 {
    pub fn from_seed(seed: u32) -> Self {
        let mut mt = [0u32; N];
        mt[0] = seed;
        for i in 1..N {
            let prev = mt[i - 1];
            mt[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            mt,
            mti: N,
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.mti >= N {
            for kk in 0..(N - M) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + M] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            }
            for kk in (N - M)..(N - 1) {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] =
                    self.mt[kk + M - N] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            }
            let y = (self.mt[N - 1] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[N - 1] = self.mt[M - 1] ^ (y >> 1) ^ if (y & 1) != 0 { MATRIX_A } else { 0 };
            self.mti = 0;
        }
        let mut y = self.mt[self.mti];
        self.mti += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    pub fn random_fl(&mut self, a: f32, b: f32) -> f32 {
        loop {
            let u = self.next_u32() as f32 / 4294967296.0;
            let sample = u * (b - a) + a;
            if sample < b {
                return sample;
            }
        }
    }

    #[inline]
    fn magnitude_and_bucket(&mut self) -> (f32, usize) {
        let u = self.next_u32();
        ((u >> 8) as f32 / 16777216.0, (u & 255) as usize)
    }

    /// `random_int(a, b)` inclusive in `[a, b]` (`random.cpp:43`).
    #[inline]
    pub fn random_int(&mut self, a: i32, b: i32) -> i32 {
        if b <= a {
            return a;
        }
        let range = (b as i64 - a as i64) as u64; // >= 1
        let span = range + 1;
        if span >= (1u64 << 32) {
            return a.wrapping_add(self.next_u32() as i32);
        }
        let bucket_size = (1u64 << 32) / span;
        let limit = bucket_size * span;
        loop {
            let v = self.next_u32() as u64;
            if v < limit {
                return a + ((v / bucket_size) as i32);
            }
        }
    }

    #[inline]
    pub fn gen_index(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        self.random_int(0, (upper_exclusive - 1) as i32) as usize
    }

    // Boost.Random 1.83 Ziggurat distributions. Source and tables use BSL-1.0.
    pub fn normal(&mut self) -> f32 {
        loop {
            let (u, bits) = self.magnitude_and_bucket();
            let sign = if bits & 1 == 0 { -1.0 } else { 1.0 };
            let i = bits >> 1;
            let x = u * NORMAL_X[i] as f32;
            if (x as f64) < NORMAL_X[i + 1] {
                return sign * x;
            }
            if i == 0 {
                let tail = NORMAL_X[1] as f32;
                loop {
                    let x = self.exponential() / tail;
                    let y = self.exponential();
                    if 2.0 * y > x * x {
                        return sign * (x + tail);
                    }
                }
            }
            let u = self.random_fl(0.0, 1.0);
            let y = NORMAL_Y[i] as f32 + u * (NORMAL_Y[i + 1] - NORMAL_Y[i]) as f32;
            let dx = NORMAL_X[i] as f32 - x;
            let diagonal = (NORMAL_X[i] - NORMAL_X[i + 1]) as f32 * u - dx;
            let tangent = y - (NORMAL_Y[i] as f32 + dx * NORMAL_Y[i] as f32 * NORMAL_X[i] as f32);
            let (upper, lower) = if NORMAL_X[i] >= 1.0 { (diagonal, tangent) } else { (tangent, diagonal) };
            if upper < 0.0 && (lower < 0.0 || y < crate::native_math::exp(-(x * x / 2.0))) {
                return sign * x;
            }
        }
    }

    fn exponential(&mut self) -> f32 {
        let mut shift = 0.0;
        loop {
            let (u, i) = self.magnitude_and_bucket();
            let x = u * EXPONENTIAL_X[i] as f32;
            if x < EXPONENTIAL_X[i + 1] as f32 {
                return shift + x;
            }
            if i == 0 {
                shift += EXPONENTIAL_X[1] as f32;
                continue;
            }
            let u = self.random_fl(0.0, 1.0);
            let y = EXPONENTIAL_Y[i] as f32 + u * (EXPONENTIAL_Y[i + 1] - EXPONENTIAL_Y[i]) as f32;
            let upper = (EXPONENTIAL_X[i] - EXPONENTIAL_X[i + 1]) as f32 * u
                - (EXPONENTIAL_X[i] as f32 - x);
            let lower = y - (EXPONENTIAL_Y[i + 1] as f32 +
                (EXPONENTIAL_X[i + 1] as f32 - x) * EXPONENTIAL_Y[i + 1] as f32);
            if upper < 0.0 && (lower < 0.0 || y < crate::native_math::exp(-x)) {
                return x + shift;
            }
        }
    }

    /// `random_inside_sphere` (`random.cpp:62-70`): strict `< 1.0`.
    pub fn random_inside_sphere(&mut self) -> [f32; 3] {
        loop {
            let r1 = self.random_fl(-1.0, 1.0);
            let r2 = self.random_fl(-1.0, 1.0);
            let r3 = self.random_fl(-1.0, 1.0);
            if r1 * r1 + r2 * r2 + r3 * r3 < 1.0 {
                return [r1, r2, r3];
            }
        }
    }

    /// `random_orientation` (`quaternion.cpp`): 4D isotropic Gaussian normalized.
    pub fn random_orientation(&mut self) -> [f32; 4] {
        loop {
            let q = [
                self.normal(),
                self.normal(),
                self.normal(),
                self.normal(),
            ];
            let largest = q.into_iter().map(f32::abs).fold(0.0f32, f32::max);
            if largest == 0.0 { continue; }
            let inverse = 1.0 / largest;
            let mut magnitude2 = 0.0f32;
            for component in q {
                let ratio = component * inverse;
                magnitude2 += ratio * ratio;
            }
            let norm = largest * magnitude2.sqrt();
            if norm > f32::EPSILON {
                return q.map(|v| v / norm);
            }
        }
    }
}
