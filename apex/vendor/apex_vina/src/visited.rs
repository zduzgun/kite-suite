//! Port of QuickVina 2.1 (`QVina_2.1`, tag `0d064d4760f231ca8acec22e3cea63daa25879de`)
//! `Visited` circular parameter-space history filter (`src/lib/visited.h`, `src/lib/visited.cpp:18-114`,
//! `src/lib/bfgs.h:115-154`).
//!
//! Upstream mechanism (`visited.cpp:18-114`):
//! - Circular buffer of `5 * d` entries `ele { x, f, d_zero, d_positive }`.
//! - Until `full` (`len == 5 * d`), `interesting(x, f, g)` returns `true`.
//! - Once `full`, inspects up to `4 * d` nearest neighbors whose squared Euclidean
//!   parameter distance is less than `1e10`. If no entry is that close, checks slot zero:
//!   - `ele::check(x_now, f_now, d_now)` tests coordinates `0..d`:
//!     - Zero gradient is tested by exact equality (`== 0.0`).
//!     - If either gradient is zero (`p_zero || now_zero`) or signs differ (`p_pos != now_pos`),
//!       that coordinate passes (`continue`).
//!     - When both gradients are non-zero with the same sign (`now_positive == p_positive`),
//!       `new_x_bigger = (x_now[i] - self.x[i]) > 0.0`, `new_y_bigger = (f_now - self.f) > 0.0`;
//!       if `now_positive ^ new_x_bigger ^ new_y_bigger` holds, this neighbor fails (`return false`).
//!     - If all coordinates pass without failing, `ele::check` returns `true`.
//!   - If **any single neighbor** among the closest `4 * d` passes `ele::check` (`returns true`),
//!     `Visited::interesting` immediately returns `true`; only when all `4 * d` neighbors return `false`
//!     does `Visited::interesting` return `false` (skipping BFGS in `bfgs.h:115-124`).
//!
//! Documented safe Rust engineering details:
//! - Uses `Vec<u8>` per-coordinate zero/positive flags instead of C++ 64-bit `long long` bitmasks so
//!   high-torsion ligands (`d > 64`) never overflow bit shifts.
//! - Uses deterministic two-wave `VisitedHistory` handoff across chains rather than an unsynchronized
//!   multithreaded global buffer so fixed `seed` outputs remain deterministic across thread counts.

const FLAG_ZERO: u8 = 0b01;
const FLAG_POS: u8 = 0b10;

#[derive(Clone, Debug)]
struct VisitedElem {
    x: Vec<f64>,
    f: f64,
    flags: Vec<u8>,
}

impl VisitedElem {
    fn new(x: &[f64], f: f64, g: &[f64]) -> Self {
        let mut flags = Vec::with_capacity(g.len());
        for &gi in g {
            let mut fl = 0u8;
            if gi == 0.0 {
                fl |= FLAG_ZERO;
            } else if gi > 0.0 {
                fl |= FLAG_POS;
            }
            flags.push(fl);
        }
        Self {
            x: x.to_vec(),
            f,
            flags,
        }
    }

    #[inline]
    fn dist2(&self, x_now: &[f64]) -> f64 {
        let mut s = 0.0;
        for (&a, &b) in self.x.iter().zip(x_now.iter()) {
            let d = a - b;
            s += d * d;
        }
        s
    }

    /// Exact port of `ele::check` (`QVina_2.1` `src/lib/visited.cpp:18-58`).
    #[inline]
    fn check(&self, x_now: &[f64], f_now: f64, d_now: &[f64]) -> bool {
        let new_y_bigger = (f_now - self.f) > 0.0;
        for i in 0..self.x.len() {
            let p_fl = self.flags[i];
            let p_zero = (p_fl & FLAG_ZERO) != 0;
            let gi = d_now[i];
            let now_zero = gi == 0.0;
            if p_zero || now_zero {
                continue;
            }
            let p_positive = (p_fl & FLAG_POS) != 0;
            let now_positive = gi > 0.0;
            if p_positive != now_positive {
                continue;
            }
            let new_x_bigger = (x_now[i] - self.x[i]) > 0.0;
            if now_positive ^ new_x_bigger ^ new_y_bigger {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub struct VisitedHistory {
    n_dims: usize,
    capacity: usize,
    k_nearest: usize,
    list: Vec<VisitedElem>,
    cursor: usize,
    full: bool,
    pub checks: u64,
    pub skips: u64,
}

impl VisitedHistory {
    pub fn new(n_dims: usize) -> Self {
        let d = n_dims.max(1);
        let capacity = 5 * d;
        let k_nearest = 4 * d;
        Self {
            n_dims: d,
            capacity,
            k_nearest,
            list: Vec::with_capacity(capacity),
            cursor: 0,
            full: false,
            checks: 0,
            skips: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.list.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    pub fn add(&mut self, x: &[f64], f: f64, g: &[f64]) {
        debug_assert_eq!(x.len(), self.n_dims);
        debug_assert_eq!(g.len(), self.n_dims);
        let elem = VisitedElem::new(x, f, g);
        if self.list.len() < self.capacity {
            self.list.push(elem);
            if self.list.len() == self.capacity {
                self.full = true;
                self.cursor = 0;
            }
        } else {
            self.list[self.cursor] = elem;
            self.cursor += 1;
            if self.cursor >= self.capacity {
                self.cursor = 0;
            }
            self.full = true;
        }
    }

    pub fn extend_from(&mut self, other: &VisitedHistory) {
        for elem in &other.list {
            if self.list.len() < self.capacity {
                self.list.push(elem.clone());
                if self.list.len() == self.capacity {
                    self.full = true;
                    self.cursor = 0;
                }
            } else {
                self.list[self.cursor] = elem.clone();
                self.cursor = (self.cursor + 1) % self.capacity;
                self.full = true;
            }
        }
    }

    /// Exact port of `Visited::interesting` (`QVina_2.1` `src/lib/visited.cpp:69-114`).
    pub fn interesting(
        &mut self,
        x: &[f64],
        f: f64,
        g: &[f64],
        dist_buf: &mut Vec<(f64, usize)>,
    ) -> bool {
        self.checks += 1;
        if !self.full {
            return true;
        }

        dist_buf.clear();
        dist_buf.reserve(self.list.len());
        for (idx, item) in self.list.iter().enumerate() {
            let distance = item.dist2(x);
            if distance < 1e10 {
                dist_buf.push((distance, idx));
            }
        }
        // The native scan uses strict comparisons and keeps its previous index when
        // no eligible entry remains. Rechecking that index cannot change the result.
        if dist_buf.is_empty() {
            dist_buf.push((0.0, 0));
        }
        dist_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for &(_, idx) in dist_buf.iter().take(self.k_nearest) {
            if self.list[idx].check(x, f, g) {
                return true;
            }
        }
        self.skips += 1;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_distance_ceiling_ignores_far_entries_unless_slot_zero_is_the_fallback() {
        let mut history = VisitedHistory::new(1);
        history.add(&[-1.0], -1.0, &[1.0]);
        for x in 100_000..100_004 {
            history.add(&[f64::from(x)], 0.0, &[0.0]);
        }
        let mut distances = Vec::new();
        assert!(!history.interesting(&[0.0], 0.0, &[1.0], &mut distances));
        assert!(history.interesting(&[-200_000.0], 0.0, &[1.0], &mut distances));
        assert!(!history.interesting(&[200_004.0], 0.0, &[1.0], &mut distances));
    }

    #[test]
    fn qvina2_1_discriminating_fixtures_match_upstream_visited_cpp() {
        // Direct check of the matching-gradient branch in visited.cpp.
        // d = 1, full 5-element history: x = -k, f = -k, g = +1 for k = 1..=5.
        // Query: x = 0, f = 0, g = +1 -> QVina 2.1 returns false.
        let mut vis1 = VisitedHistory::new(1);
        let mut dist_buf = Vec::new();
        for k in 1..=5 {
            let kf = k as f64;
            vis1.add(&[-kf], -kf, &[1.0]);
        }
        assert!(vis1.full);
        assert!(
            !vis1.interesting(&[0.0], 0.0, &[1.0], &mut dist_buf),
            "The native predicate rejects a neighbor when the XOR is true"
        );
        assert_eq!(vis1.skips, 1);

        // d = 1, full 5-element history: x = -k, f = +k, g = +1 for k = 1..=5.
        // Query: x = 0, f = 0, g = +1 -> QVina 2.1 returns true.
        let mut vis2 = VisitedHistory::new(1);
        for k in 1..=5 {
            let kf = k as f64;
            vis2.add(&[-kf], kf, &[1.0]);
        }
        assert!(vis2.full);
        assert!(
            vis2.interesting(&[0.0], 0.0, &[1.0], &mut dist_buf),
            "The native if body continues when the XOR is false"
        );
    }

    #[test]
    fn exact_zero_gradient_passes_coordinate_check() {
        let mut vis = VisitedHistory::new(1);
        let mut dist_buf = Vec::new();
        for k in 1..=5 {
            let kf = k as f64;
            vis.add(&[-kf], kf, &[1.0]);
        }
        // Query with exact zero gradient `g = 0.0` passes `ele::check` (`now_zero == true`):
        assert!(vis.interesting(&[0.0], 0.0, &[0.0], &mut dist_buf));
    }
}
