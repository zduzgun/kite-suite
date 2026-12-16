//! GA çekirdeği: `src/kitedock/ga_core.py::_run` karşılığı (Jones 1997 ada modeli, kopyasız sabit durum). Operatörler,
//! ada sırası, ekleme kuralı ve sayaçlar aynıdır; rastgele akış Numba Mersenne Twister yerine PCG64'tür (DESIGN_E 3).

use crate::decode::{decode, DecodeArgs, MIN_PAIRS};
use crate::score::Scorer;
use rand_core::{RngCore, SeedableRng};
use rand_pcg::Pcg64;

pub const MAX_INIT_TRIES: usize = 1000;
pub const P_NULL: f64 = 0.5;
pub const C_CHILD: usize = 0;
pub const C_INIT: usize = 1;
pub const C_INVALID: usize = 2;
pub const C_DUP: usize = 3;
pub const C_VIOL: usize = 4;
pub const C_INIT_BAD: usize = 5;
pub const C_MIGR_DUP: usize = 6;
pub const C_NICHE: usize = 7;

pub struct Rng(Pcg64);

impl Rng {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Rng(Pcg64::from_seed(seed))
    }
    /// [0, 1)
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.0.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    /// [lo, hi) (Lemire, sapmasız)
    #[inline]
    pub fn randint(&mut self, lo: i64, hi: i64) -> i64 {
        let n = (hi - lo) as u64;
        let mut m = (self.0.next_u64() as u128) * (n as u128);
        let mut l = m as u64;
        if l < n {
            let t = n.wrapping_neg() % n;
            while l < t {
                m = (self.0.next_u64() as u128) * (n as u128);
                l = m as u64;
            }
        }
        lo + (m >> 64) as i64
    }
}

pub struct GaConfig {
    pub n_islands: usize,
    pub pop: usize,
    pub n_ops: usize,
    pub p_cross: f64,
    pub p_mut: f64,
    pub niche_rmsd: f64,
}

pub struct GaProblem<'a> {
    pub d: &'a DecodeArgs,
    pub s: &'a Scorer,
    pub niche_idx: &'a [usize],
    pub mut_genes: &'a [usize],
    pub alpha: &'a [i64],
    pub gene_class: &'a [usize],
    pub cw: &'a [f64],
}

pub struct GaResult {
    pub status: i64,
    pub len: usize,
    pub chroms: Vec<i64>,
    pub scores: Vec<f64>,
    pub niche: Vec<f64>,
    pub rts: Vec<f64>,
    pub cnt: [i64; 8],
    pub ops: [i64; 3],
    pub init_best: f64,
}

struct Work {
    xyz: Vec<[f64; 3]>,
    rt: [[f64; 3]; 4],
    p: Vec<[f64; 3]>,
    q: Vec<[f64; 3]>,
    tors: Vec<f64>,
}

impl Work {
    fn new(n_atoms: usize) -> Self {
        Work { xyz: vec![[0.0; 3]; n_atoms], rt: [[0.0; 3]; 4], p: Vec::new(), q: Vec::new(), tors: Vec::new() }
    }
}

fn repair(c: &mut [i64], n_tors: usize, alpha: &[i64], gene_class: &[usize], rng: &mut Rng) {
    let m = alpha.len();
    let mut amax = 1i64;
    for &a in alpha {
        if a > amax {
            amax = a;
        }
    }
    let amax = amax as usize;
    let mut cnt = vec![0i64; 3 * amax];
    let mut cand = Vec::with_capacity(m);
    loop {
        cnt.iter_mut().for_each(|x| *x = 0);
        let mut used = [0i64; 3];
        let mut distinct = 0usize;
        for g in 0..m {
            let v = c[n_tors + g];
            if v >= 0 {
                let k = gene_class[g];
                if cnt[k * amax + v as usize] == 0 {
                    distinct += 1;
                    used[k] += 1;
                }
                cnt[k * amax + v as usize] += 1;
            }
        }
        if distinct >= MIN_PAIRS {
            return;
        }
        cand.clear();
        for g in 0..m {
            let k = gene_class[g];
            if alpha[g] > used[k] {
                let v = c[n_tors + g];
                if v < 0 || cnt[k * amax + v as usize] > 1 {
                    cand.push(g);
                }
            }
        }
        let g = cand[rng.randint(0, cand.len() as i64) as usize];
        let k = gene_class[g];
        let mut j = rng.randint(0, alpha[g] - used[k]);
        for v in 0..alpha[g] {
            if cnt[k * amax + v as usize] == 0 {
                if j == 0 {
                    c[n_tors + g] = v;
                    break;
                }
                j -= 1;
            }
        }
    }
}

fn random_chrom(c: &mut [i64], n_tors: usize, alpha: &[i64], gene_class: &[usize], rng: &mut Rng) {
    for k in 0..n_tors {
        c[k] = rng.randint(0, 256);
    }
    for g in 0..alpha.len() {
        if alpha[g] > 0 && rng.random() >= P_NULL {
            c[n_tors + g] = rng.randint(0, alpha[g]);
        } else {
            c[n_tors + g] = -1;
        }
    }
    repair(c, n_tors, alpha, gene_class, rng);
}

#[inline]
fn is_dup(chroms: &[i64], n: usize, l: usize, child: &[i64]) -> bool {
    (0..n).any(|i| &chroms[i * l..(i + 1) * l] == child)
}

/// Çocuğu ada bloğuna ekler. 2 kopya, 1 nişin en kötüsü yerine, 0 adanın en kötüsü yerine.
#[allow(clippy::too_many_arguments)]
fn insert(chroms: &mut [i64], scores: &mut [f64], niche: &mut [f64], rts: &mut [f64], l: usize, k3: usize,
          child: &[i64], child_score: f64, child_niche: &[f64], child_rt: &[f64], niche_rmsd: f64) -> i64 {
    let pop = scores.len();
    if is_dup(chroms, pop, l, child) {
        return 2;
    }
    let kk = k3 / 3;
    let thr = niche_rmsd * niche_rmsd * kk as f64;
    let mut worst = 0usize;
    let mut worst_n: isize = -1;
    let mut n_in = 0;
    for i in 0..pop {
        if scores[i] > scores[worst] {
            worst = i;
        }
        let mut dsum = 0.0;
        for k in 0..kk {
            for a in 0..3 {
                let e = niche[i * k3 + k * 3 + a] - child_niche[k * 3 + a];
                dsum += e * e;
            }
        }
        if dsum < thr {
            n_in += 1;
            if worst_n < 0 || scores[i] > scores[worst_n as usize] {
                worst_n = i as isize;
            }
        }
    }
    let (code, tgt) = if n_in > 1 { (1, worst_n as usize) } else { (0, worst) };
    chroms[tgt * l..(tgt + 1) * l].copy_from_slice(child);
    scores[tgt] = child_score;
    niche[tgt * k3..(tgt + 1) * k3].copy_from_slice(child_niche);
    rts[tgt * 12..(tgt + 1) * 12].copy_from_slice(child_rt);
    code
}

#[inline]
fn eval(c: &[i64], pr: &GaProblem, w: &mut Work) -> f64 {
    let n = decode(c, pr.d, &mut w.xyz, &mut w.rt, &mut w.p, &mut w.q, &mut w.tors);
    if n < 0 {
        return f64::INFINITY;
    }
    pr.s.score_seq(&w.xyz)
}

#[inline]
fn select(order: &[usize], cw: &[f64], rng: &mut Rng) -> usize {
    let u = rng.random() * cw[cw.len() - 1];
    for r in 0..cw.len() {
        if u < cw[r] {
            return order[r];
        }
    }
    order[cw.len() - 1]
}

#[allow(clippy::too_many_arguments)]
fn crossover(p1: &[i64], p2: &[i64], c1: &mut [i64], c2: &mut [i64], n_tors: usize, o_don: usize, o_hyd: usize,
             l: usize, rng: &mut Rng) {
    c1.copy_from_slice(p1);
    c2.copy_from_slice(p2);
    let nbits = 8 * n_tors as i64;
    if nbits > 0 {
        let cut = rng.randint(1, nbits);
        for g in 0..n_tors {
            let g8 = (g * 8) as i64;
            if g8 + 8 <= cut {
                continue;
            }
            if g8 >= cut {
                c1[g] = p2[g];
                c2[g] = p1[g];
            } else {
                let k = cut - g8;
                let hi = (0xFFi64 << (8 - k)) & 0xFF;
                let lo = 0xFF ^ hi;
                c1[g] = (p1[g] & hi) | (p2[g] & lo);
                c2[g] = (p2[g] & hi) | (p1[g] & lo);
            }
        }
    }
    for seg in 0..3 {
        let a = if seg == 0 { n_tors } else if seg == 1 { o_don } else { o_hyd };
        let b = if seg == 0 { o_don } else if seg == 1 { o_hyd } else { l };
        let m = b - a;
        if m == 0 {
            continue;
        }
        if m == 1 {
            if rng.random() < 0.5 {
                c1[a] = p2[a];
                c2[a] = p1[a];
            }
            continue;
        }
        let cut = a + rng.randint(1, m as i64) as usize;
        for g in cut..b {
            c1[g] = p2[g];
            c2[g] = p1[g];
        }
    }
}

fn mutate(c: &mut [i64], n_tors: usize, alpha: &[i64], mut_genes: &[usize], rng: &mut Rng) {
    let g = mut_genes[rng.randint(0, mut_genes.len() as i64) as usize];
    if g < n_tors {
        c[g] ^= 1i64 << rng.randint(0, 8);
    } else {
        c[g] = rng.randint(0, alpha[g - n_tors] + 1) - 1;
    }
}

fn niche_of(xyz: &[[f64; 3]], niche_idx: &[usize], out: &mut [f64]) {
    for (k, &i) in niche_idx.iter().enumerate() {
        out[k * 3..k * 3 + 3].copy_from_slice(&xyz[i]);
    }
}

fn rt_flat(rt: &[[f64; 3]; 4]) -> [f64; 12] {
    let mut o = [0.0; 12];
    for r in 0..4 {
        o[r * 3..r * 3 + 3].copy_from_slice(&rt[r]);
    }
    o
}

#[allow(clippy::too_many_arguments)]
fn child(c: &[i64], isl: usize, res: &mut GaResult, pr: &GaProblem, w: &mut Work, cn: &mut [f64], pop: usize, k3: usize,
         niche_rmsd: f64) {
    let l = res.len;
    res.cnt[C_CHILD] += 1;
    let (o, e) = (isl * pop, (isl + 1) * pop);
    if is_dup(&res.chroms[o * l..e * l], pop, l, c) {
        res.cnt[C_DUP] += 1;
        return;
    }
    let sc = eval(c, pr, w);
    if !sc.is_finite() {
        res.cnt[C_INVALID] += 1;
        return;
    }
    niche_of(&w.xyz, pr.niche_idx, cn);
    let rt = rt_flat(&w.rt);
    if insert(&mut res.chroms[o * l..e * l], &mut res.scores[o..e], &mut res.niche[o * k3..e * k3],
              &mut res.rts[o * 12..e * 12], l, k3, c, sc, cn, &rt, niche_rmsd) == 1 {
        res.cnt[C_NICHE] += 1;
    }
}

fn argsort_stable(s: &[f64], order: &mut Vec<usize>) {
    order.clear();
    order.extend(0..s.len());
    order.sort_by(|&a, &b| s[a].partial_cmp(&s[b]).unwrap_or(std::cmp::Ordering::Equal));
}

fn island_min(s: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &v in s {
        if v < m {
            m = v;
        }
    }
    m
}

pub fn run(seed: [u8; 32], cfg: &GaConfig, pr: &GaProblem) -> GaResult {
    let mut rng = Rng::from_seed(seed);
    let d = pr.d;
    let l = d.n_tors + pr.alpha.len();
    let (ni, pop) = (cfg.n_islands, cfg.pop);
    let k3 = pr.niche_idx.len() * 3;
    let n_atoms = d.pose.xyz0.len();
    let mut res = GaResult { status: 0, len: l, chroms: vec![0; ni * pop * l], scores: vec![0.0; ni * pop],
                             niche: vec![0.0; ni * pop * k3], rts: vec![0.0; ni * pop * 12], cnt: [0; 8], ops: [0; 3],
                             init_best: f64::INFINITY };
    let mut w = Work::new(n_atoms);
    let mut cn = vec![0.0f64; k3];
    let mut c1 = vec![0i64; l];
    let mut c2 = vec![0i64; l];
    for isl in 0..ni {
        let o = isl * pop;
        for i in 0..pop {
            let mut tries = 0;
            let sc;
            loop {
                tries += 1;
                if tries > MAX_INIT_TRIES {
                    res.status = -1;
                    return res;
                }
                random_chrom(&mut c1, d.n_tors, pr.alpha, pr.gene_class, &mut rng);
                if is_dup(&res.chroms[o * l..(o + pop) * l], i, l, &c1) {
                    continue;
                }
                res.cnt[C_INIT] += 1;
                let s = eval(&c1, pr, &mut w);
                if s.is_finite() {
                    sc = s;
                    break;
                }
                res.cnt[C_INIT_BAD] += 1;
            }
            let j = o + i;
            res.chroms[j * l..(j + 1) * l].copy_from_slice(&c1);
            res.scores[j] = sc;
            res.rts[j * 12..(j + 1) * 12].copy_from_slice(&rt_flat(&w.rt));
            niche_of(&w.xyz, pr.niche_idx, &mut res.niche[j * k3..(j + 1) * k3]);
        }
    }
    res.init_best = island_min(&res.scores);
    let mut best: Vec<f64> = (0..ni).map(|isl| island_min(&res.scores[isl * pop..(isl + 1) * pop])).collect();
    let mut order = Vec::with_capacity(pop);
    let mut tmp_c = vec![0i64; l];
    let mut tmp_n = vec![0.0f64; k3];
    let mut tmp_r = [0.0f64; 12];
    for op in 0..cfg.n_ops {
        let isl = op % ni;
        let o = isl * pop;
        argsort_stable(&res.scores[o..o + pop], &mut order);
        let u = rng.random();
        let mut dst = isl;
        if u < cfg.p_cross {
            res.ops[0] += 1;
            let a = select(&order, pr.cw, &mut rng);
            let mut b = select(&order, pr.cw, &mut rng);
            while b == a && pop > 1 {
                b = select(&order, pr.cw, &mut rng);
            }
            crossover(&res.chroms[(o + a) * l..(o + a + 1) * l].to_vec(), &res.chroms[(o + b) * l..(o + b + 1) * l].to_vec(),
                      &mut c1, &mut c2, d.n_tors, d.o_don, d.o_hyd, l, &mut rng);
            repair(&mut c1, d.n_tors, pr.alpha, pr.gene_class, &mut rng);
            repair(&mut c2, d.n_tors, pr.alpha, pr.gene_class, &mut rng);
            child(&c1, isl, &mut res, pr, &mut w, &mut cn, pop, k3, cfg.niche_rmsd);
            child(&c2, isl, &mut res, pr, &mut w, &mut cn, pop, k3, cfg.niche_rmsd);
        } else if u < cfg.p_cross + cfg.p_mut {
            res.ops[1] += 1;
            let a = select(&order, pr.cw, &mut rng);
            c1.copy_from_slice(&res.chroms[(o + a) * l..(o + a + 1) * l]);
            mutate(&mut c1, d.n_tors, pr.alpha, pr.mut_genes, &mut rng);
            repair(&mut c1, d.n_tors, pr.alpha, pr.gene_class, &mut rng);
            child(&c1, isl, &mut res, pr, &mut w, &mut cn, pop, k3, cfg.niche_rmsd);
        } else {
            res.ops[2] += 1;
            let a = select(&order, pr.cw, &mut rng);
            dst = (isl + 1) % ni;
            let od = dst * pop;
            tmp_c.copy_from_slice(&res.chroms[(o + a) * l..(o + a + 1) * l]);
            tmp_n.copy_from_slice(&res.niche[(o + a) * k3..(o + a + 1) * k3]);
            tmp_r.copy_from_slice(&res.rts[(o + a) * 12..(o + a + 1) * 12]);
            let sa = res.scores[o + a];
            let code = insert(&mut res.chroms[od * l..(od + pop) * l], &mut res.scores[od..od + pop],
                              &mut res.niche[od * k3..(od + pop) * k3], &mut res.rts[od * 12..(od + pop) * 12], l, k3,
                              &tmp_c, sa, &tmp_n, &tmp_r, cfg.niche_rmsd);
            if code == 2 {
                res.cnt[C_MIGR_DUP] += 1;
            }
        }
        for j in 0..2 {
            let t = if j == 0 { isl } else { dst };
            if j == 1 && dst == isl {
                break;
            }
            let mn = island_min(&res.scores[t * pop..(t + 1) * pop]);
            if mn > best[t] {
                res.cnt[C_VIOL] += 1;
            }
            best[t] = mn;
        }
    }
    res
}
