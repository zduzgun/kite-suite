//! Single-ligand, rigid-receptor QuickVina 2.1 physical search.
use crate::qvina_sincos_dd::sin_cos_half;
use crate::box_json::DockingBox;
use crate::prep::{dist_sq3, dot3, scale3, Conf, PreparedLigand, ReceptorAtom, TreeScratch};
use crate::qvina_rng::Rng;
use crate::qvina_score::{Cache, Score, Tables};
use crate::qvina_tree::{normalized_approx, quaternion_product, Kinematics};
use crate::visited::VisitedHistory;
use std::f64::consts::PI;

/// QVina's output after its native PDBQT coordinate formatting.
pub struct Pose {
    pub coordinates: Vec<[f64; 3]>,
    pub native_score: f64,
}

#[derive(Clone)]
struct Candidate {
    conf: Conf,
    xyz: Vec<[f64; 3]>,
    energy: f64,
}

#[derive(Default)]
struct Counts {
    calls: u64,
    iterations: u64,
    skips: u64,
}

struct Minimize<'a> {
    score: &'a Score<'a>,
    scratch: TreeScratch,
    tried: VisitedHistory,
    params: Vec<f64>,
    distances: Vec<(f64, usize)>,
    counts: Counts,
    g: Vec<f64>,
    next_g: Vec<f64>,
    direction: Vec<f64>,
    minus_hy: Vec<f64>,
    diff: Vec<f64>,
    inv: Vec<f64>,
    next: Conf,
    trace_first: bool,
    trace_limit: usize,
    trace_index: usize,
    trace_detail: Vec<usize>,
}

fn trace_eval(
    i: usize, conf: &Conf, energy: f64, gradient: &[f64], cap: f64, scratch: &TreeScratch, score: &Score, detail: bool,
) {
    let mut c = Vec::from(conf.position);
    c.extend(conf.orientation);
    c.extend(&conf.torsions);
    let coordinates = if detail {
        let grid: Vec<_> = scratch.heavy_xyz.iter().zip(&score.lig.heavy_atoms)
            .flat_map(|(&p, a)| score.cache.atom(p, a.xs, cap).1).collect();
        if i == 0 { eprintln!("GRID {grid:?}"); }
        format!(",\"xyz\":{:?},\"forces\":{:?},\"grid\":{grid:?}",
                scratch.heavy_xyz.iter().flatten().copied().collect::<Vec<_>>(),
                scratch.atom_forces.iter().flatten().copied().collect::<Vec<_>>())
    } else { String::new() };
    eprintln!("EVAL {{\"i\":{i},\"conf\":{c:?},\"cap\":{cap},\"e\":{energy:?},\"g\":{gradient:?}{coordinates}}}");
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (&x, &y)| sum + x * y)
}

fn rotation_vector(q: [f64; 4]) -> [f64; 3] {
    if !(-1.0 < q[0] && q[0] < 1.0) { return [0.0; 3]; }
    let mut angle = 2.0 * q[0].acos();
    if angle > PI { angle -= 2.0 * PI; }
    let sine = sin_cos_half(angle / 2.0).0;
    if sine.abs() < f64::EPSILON { [0.0; 3] } else {
        scale3([q[1], q[2], q[3]], angle / sine)
    }
}

fn normalize_angle(mut x: f64) -> f64 {
    if x.abs() > 3.0 * PI {
        x -= (((x.abs() - PI) / (2.0 * PI)).ceil() * (2.0 * PI)).copysign(x);
    }
    if x > PI { x -= 2.0 * PI; }
    if x < -PI { x += 2.0 * PI; }
    x
}

fn rotate(q: &mut [f64; 4], dir: [f64; 3]) {
    let angle = dot3(dir, dir).sqrt();
    if angle <= f64::EPSILON { return; }
    let axis = scale3(dir, 1.0 / angle);
    let (s, c) = sin_cos_half(normalize_angle(angle) / 2.0);
    *q = normalized_approx(quaternion_product([c, s * axis[0], s * axis[1], s * axis[2]], *q));
}

fn apply_step(conf: &Conf, direction: &[f64], alpha: f64, next: &mut Conf) {
    next.clone_from(conf);
    for a in 0..3 {
        next.position[a] += alpha * direction[a];
    }
    rotate(&mut next.orientation, [alpha * direction[3], alpha * direction[4], alpha * direction[5]]);
    for (t, &d) in next.torsions.iter_mut().zip(&direction[6..]) {
        *t = normalize_angle(*t + normalize_angle(alpha * d));
    }
}

impl<'a> Minimize<'a> {
    fn new(score: &'a Score) -> Self {
        let conf = Conf::reference(score.lig);
        let d = conf.dim();
        Self {
            score, scratch: TreeScratch::new(score.lig), tried: VisitedHistory::new(d),
            counts: Counts::default(), params: Vec::with_capacity(d), distances: Vec::new(),
            g: vec![0.0; d], next_g: vec![0.0; d], direction: vec![0.0; d], minus_hy: vec![0.0; d],
            diff: vec![0.0; d], inv: vec![0.0; d * d], next: conf,
            trace_first: false,
            trace_limit: 0,
            trace_index: 0,
            trace_detail: Vec::new(),
        }
    }

    fn parameters(&mut self, c: &Conf) {
        self.params.clear();
        self.params.extend_from_slice(&c.position);
        self.params.extend_from_slice(&rotation_vector(c.orientation));
        self.params.extend_from_slice(&c.torsions);
    }

    fn minimize(&mut self, conf: &mut Conf, steps: usize, cap: f64, slope: Option<f64>) -> f64 {
        self.counts.calls += 1;
        let mut e = self.score.eval(conf, &mut self.scratch, &mut self.g, cap, slope);
        if self.trace_index < self.trace_limit {
            trace_eval(self.trace_index, conf, e, &self.g, cap, &self.scratch, self.score, self.trace_detail.contains(&self.trace_index));
            self.trace_index += 1;
        }
        if self.trace_first {
            self.trace_first = false;
            eprintln!("first_bfgs energy={e:.17} conf={conf:?} gradient={:?}", self.g);
        }
        self.parameters(conf);
        if !self.tried.interesting(&self.params, e, &self.g, &mut self.distances) {
            self.counts.skips += 1;
            return e;
        }
        self.tried.add(&self.params, e, &self.g);
        let orig_e = e;
        let orig = conf.clone();
        let d = conf.dim();
        self.inv.fill(0.0);
        for a in 0..d { self.inv[a * d + a] = 1.0; }
        for step in 0..steps {
            self.counts.iterations += 1;
            for a in 0..d { self.direction[a] = -dot(&self.inv[a * d..(a + 1) * d], &self.g); }
            let pg = dot(&self.direction, &self.g);
            let mut alpha = 1.0;
            let mut next_e = e;
            for _ in 0..10 {
                apply_step(conf, &self.direction, alpha, &mut self.next);
                next_e = self.score.eval(&self.next, &mut self.scratch, &mut self.next_g, cap, slope);
                if self.trace_index < self.trace_limit {
                    trace_eval(self.trace_index, &self.next, next_e, &self.next_g, cap, &self.scratch, self.score, self.trace_detail.contains(&self.trace_index));
                    self.trace_index += 1;
                }
                if next_e - e < 0.0001 * alpha * pg { break; }
                alpha *= 0.5;
            }
            for a in 0..d { self.diff[a] = self.next_g[a] - self.g[a]; }
            conf.clone_from(&self.next);
            e = next_e;
            self.g.copy_from_slice(&self.next_g);
            let norm = dot(&self.g, &self.g).sqrt();
            if !norm.is_finite() || norm < 1e-5 { break; }
            let yp = dot(&self.diff, &self.direction);
            if step == 0 {
                let yy = dot(&self.diff, &self.diff);
                if yy.abs() > f64::EPSILON {
                    for a in 0..d { self.inv[a * d + a] = alpha * yp / yy; }
                }
            }
            if alpha * yp >= f64::EPSILON {
                for a in 0..d { self.minus_hy[a] = -dot(&self.inv[a * d..(a + 1) * d], &self.diff); }
                let yhy = -dot(&self.diff, &self.minus_hy);
                let r = 1.0 / (alpha * yp);
                for a in 0..d {
                    for b in a..d {
                        let value = self.inv[a * d + b]
                            + (alpha * r * (self.minus_hy[a] * self.direction[b] + self.minus_hy[b] * self.direction[a])
                                + alpha * alpha * (r * r * yhy + r) * self.direction[a] * self.direction[b]);
                        self.inv[a * d + b] = value;
                        self.inv[b * d + a] = value;
                    }
                }
            }
            self.parameters(conf);
            self.tried.add(&self.params, e, &self.g);
        }
        if e.is_nan() || e > orig_e {
            *conf = orig;
            return orig_e;
        }
        e
    }
}

fn rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    (a.iter().zip(b).fold(0.0, |sum, (l, r)| sum + dist_sq3(*l, *r)) / a.len() as f64).sqrt()
}

fn save(pool: &mut Vec<Candidate>, candidate: Candidate, threshold: f64, limit: usize) {
    let best = pool.iter().enumerate().map(|(i, current)| (i, rmsd(&candidate.xyz, &current.xyz)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    if let Some((index, _)) = best.filter(|(_, r)| *r < threshold) {
        if candidate.energy < pool[index].energy { pool[index] = candidate; }
    } else if pool.len() < limit {
        pool.push(candidate);
    } else if candidate.energy < pool[limit - 1].energy {
        pool[limit - 1] = candidate;
    }
    pool.sort_by(|a, b| a.energy.total_cmp(&b.energy));
}

fn chain(score: &Score, seed: u32, steps: usize, local_budget: usize) -> (Vec<Candidate>, Counts) {
    let mut rng = Rng::new(seed);
    let mut opt = Minimize::new(score);
    opt.trace_first = std::env::var("QVINA_TRACE_CHAIN_SEED").ok().and_then(|s| s.parse().ok()) == Some(seed);
    if opt.trace_first {
        opt.trace_limit = std::env::var("QV_TRACE_LIMIT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        opt.trace_detail = std::env::var("QV_TRACE_DETAIL").unwrap_or_else(|_| "0".into()).split(',').filter_map(|i| i.parse().ok()).collect();
    }
    let mut cur = Conf::reference(score.lig);
    cur.position = [0, 1, 2].map(|a| rng.uniform(score.cache.lo[a], score.cache.hi[a]));
    let mut q = [rng.normal(), rng.normal(), rng.normal(), rng.normal()];
    q.reverse(); // C++ evaluates the quaternion constructor's arguments from right to left.
    let norm_scale = q.iter().copied().map(f64::abs).fold(0.0, f64::max);
    let inv_scale = 1.0 / norm_scale;
    let scaled = q.map(|x| x * inv_scale);
    let length = norm_scale * dot(&scaled, &scaled).sqrt();
    cur.orientation = q.map(|x| x / length);
    for a in &mut cur.torsions { *a = rng.uniform(-PI, PI); }
    let mut current_energy = 0.0;
    let mut best = f64::MAX;
    let mut pool = Vec::with_capacity(20);
    let mut trial = cur.clone();
    // The native model starts the first mutation with its input PDBQT coordinates.
    opt.scratch.seg_origins[0] = score.lig.segments[0].ref_origin;
    for (xyz, atom) in opt.scratch.heavy_xyz.iter_mut().zip(&score.lig.heavy_atoms) {
        *xyz = atom.ref_xyz;
    }
    for step in 0..steps {
        trial.clone_from(&cur);
        match rng.0.gen_index(2 + trial.torsions.len()) {
            0 => {
                let delta = rng.ball();
                for (p, a) in trial.position.iter_mut().zip(delta) { *p += 2.0 * a; }
            }
            1 => {
                let gr = (opt.scratch.heavy_xyz.iter().map(|&p| dist_sq3(p, opt.scratch.seg_origins[0])).sum::<f64>()
                    / score.lig.heavy_atoms.len() as f64).sqrt();
                if gr > f64::EPSILON { rotate(&mut trial.orientation, scale3(rng.ball(), 2.0 / gr)); }
            }
            n => trial.torsions[n - 2] = rng.uniform(-PI, PI),
        }
        let e = opt.minimize(&mut trial, local_budget, 10.0, None);
        if step == 0 || e < current_energy || rng.uniform(0.0, 1.0) < ((current_energy - e) / 1.2).exp() {
            cur.clone_from(&trial);
            current_energy = e;
            score.tree.forward(score.lig, &cur, &mut opt.scratch);
            if e < best || pool.len() < 20 {
                current_energy = opt.minimize(&mut cur, local_budget, 1000.0, None);
                score.tree.forward(score.lig, &cur, &mut opt.scratch);
                save(&mut pool, Candidate { conf: cur.clone(), xyz: opt.scratch.heavy_xyz.clone(), energy: current_energy }, 1.0, 20);
                best = best.min(current_energy);
            }
        }
    }
    (pool, opt.counts)
}

pub fn search(
    rec: &[ReceptorAtom], lig: &PreparedLigand, bounds: &DockingBox, atoms: usize,
    torsion_term: f64, seed: u32, chains: usize, workers: usize, modes: usize,
) -> (Vec<Pose>, String) {
    let tables = Tables::new();
    let cache = Cache::build(bounds, rec, lig, &tables);
    let score = Score { lig, receptor: rec, tables: &tables, cache: &cache, tree: Kinematics::new(lig) };
    let steps = 105 * (50 + atoms + 10 * (6 + lig.num_torsions()));
    let local_budget = (25 + atoms) / 3;
    let mut rng = Rng::new(seed);
    let seeds: Vec<_> = (0..chains).map(|_| rng.0.random_int(0, 1_000_000) as u32).collect();
    let mut merged = Vec::new();
    let mut counts = Counts::default();
    for seeds in seeds.chunks(workers) {
        let batch = std::thread::scope(|scope| {
            let score = &score;
            let tasks: Vec<_> = seeds.iter().map(|&seed| scope.spawn(move || chain(score, seed, steps, local_budget))).collect();
            tasks.into_iter().map(|t| t.join().expect("QVina search worker")).collect::<Vec<_>>()
        });
        for (result, c) in batch {
            counts.calls += c.calls;
            counts.iterations += c.iterations;
            counts.skips += c.skips;
            for candidate in result { save(&mut merged, candidate, 2.0, 20); }
        }
    }
    let mut opt = Minimize::new(&score);
    for pose in &mut merged {
        let mut slope = 100.0;
        for _ in 0..5 {
            pose.energy = opt.minimize(&mut pose.conf, local_budget, 1000.0, Some(slope));
            score.tree.forward(lig, &pose.conf, &mut opt.scratch);
            pose.xyz.clone_from(&opt.scratch.heavy_xyz);
            if score.cache.within(&pose.xyz) { break; }
            slope *= 100.0;
        }
        if !score.cache.within(&pose.xyz) { pose.energy = f64::INFINITY; }
    }
    merged.retain(|p| p.energy.is_finite());
    merged.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let mut final_pool = Vec::new();
    if let Some(best) = merged.first() {
        let best_intra = score.final_energies(&best.xyz).1;
        let cap = merged.len();
        for candidate in &mut merged {
            let (inter, intra) = score.final_energies(&candidate.xyz);
            candidate.energy = (inter + intra - best_intra) / (1.0 + 0.05846 * torsion_term);
        }
        merged.sort_by(|a, b| a.energy.total_cmp(&b.energy));
        for candidate in merged {
            save(&mut final_pool, candidate, 1.0, cap);
        }
    }
    let first_e = final_pool.first().map(|p| p.energy).unwrap_or(0.0);
    let result = final_pool.into_iter().take(modes).take_while(|p| p.energy <= first_e + 3.0)
        .map(|p| {
            score.tree.forward(lig, &p.conf, &mut opt.scratch);
            let coordinates = lig.sdf_coordinates(&opt.scratch)
                .map(|xyz| xyz.map(|x| format!("{x:.3}").parse().expect("formatted f64 coordinate")))
                .collect();
            Pose { coordinates, native_score: p.energy }
        }).collect();
    let diag = format!(
        "{{\"seed\":{seed},\"chain_seeds\":{seeds:?},\"workers\":{workers},\"chains\":{chains},\"movable_atoms\":{atoms},\"torsions\":{},\"mc_steps_per_chain\":{steps},\"local_iters\":{local_budget},\"bfgs_calls\":{},\"bfgs_iterations\":{},\"visited_skips\":{}}}\n",
        lig.num_torsions(), counts.calls + opt.counts.calls, counts.iterations + opt.counts.iterations, counts.skips + opt.counts.skips,
    );
    (result, diag)
}
