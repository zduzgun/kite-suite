//! NumPy SeedSequence (Melissa E. O'Neill's seed sequence) and Numba's legacy MT19937 draws.
//! SeedSequence portions Copyright (c) 2015 Melissa E. O'Neill and Copyright (c) 2019 NumPy Developers.
//! Those portions are MIT licensed and adapted to Rust. See LICENSE-NUMPY-SEEDSEQUENCE.txt.
use crate::mt19937::BoostMt19937;

const INIT_A: u32 = 0x43b0d7e5;
const MULT_A: u32 = 0x931e8875;
const INIT_B: u32 = 0x8b51f9dd;
const MULT_B: u32 = 0x58f38ded;

fn hash(value: u32, state: &mut u32) -> u32 {
    let x = value ^ *state;
    *state = state.wrapping_mul(MULT_A);
    let x = x.wrapping_mul(*state);
    x ^ (x >> 16)
}

fn mix(a: u32, b: u32) -> u32 {
    let x = 0xca01f9ddu32.wrapping_mul(a).wrapping_sub(0x4973f715u32.wrapping_mul(b));
    x ^ (x >> 16)
}

fn child_pool(seed: u64, index: u32) -> [u32; 4] {
    let lo = seed as u32;
    let hi = (seed >> 32) as u32;
    let entropy = [lo, hi, 0, 0, index];
    let mut state = INIT_A;
    let mut pool = std::array::from_fn::<_, 4, _>(|i| hash(entropy[i], &mut state));
    for src in 0..pool.len() {
        for dst in 0..pool.len() {
            if src != dst {
                pool[dst] = mix(pool[dst], hash(pool[src], &mut state));
            }
        }
    }
    for dst in &mut pool {
        *dst = mix(*dst, hash(entropy[4], &mut state));
    }
    pool
}

fn child_state<const N: usize>(seed: u64, index: u32) -> [u32; N] {
    let pool = child_pool(seed, index);
    let mut state = INIT_B;
    std::array::from_fn(|i| {
        let value = pool[i % pool.len()] ^ state;
        state = state.wrapping_mul(MULT_B);
        let value = value.wrapping_mul(state);
        value ^ (value >> 16)
    })
}

pub fn child_seed(seed: u64, index: u32) -> u32 {
    child_state::<1>(seed, index)[0]
}

// Match numpy.random.SeedSequence(seed).spawn(...)[index].generate_state(8, uint32).
pub fn reference_child_seed(seed: u64, index: u32) -> [u8; 32] {
    let words = child_state::<8>(seed, index);
    let mut result = [0u8; 32];
    for (target, word) in result.chunks_exact_mut(4).zip(words) {
        target.copy_from_slice(&word.to_le_bytes());
    }
    result
}

pub struct LegacyRng(BoostMt19937);

impl LegacyRng {
    pub fn new(seed: u32) -> Self {
        Self(BoostMt19937::from_seed(seed))
    }

    pub fn random(&mut self) -> f64 {
        let a = (self.0.next_u32() >> 5) as u64;
        let b = (self.0.next_u32() >> 6) as u64;
        ((a << 26) | b) as f64 * (1.0 / 9007199254740992.0)
    }

    pub fn randint(&mut self, lo: i64, hi: i64) -> i64 {
        let max = (hi - lo - 1) as u64;
        let bits = u64::BITS - max.leading_zeros();
        if bits == 0 {
            return lo;
        }
        assert!(bits <= 32, "GA random bounds exceed 32 bits");
        loop {
            let value = self.0.next_u32() as u64 & ((1u64 << bits) - 1);
            if value <= max {
                return lo + value as i64;
            }
        }
    }
}
