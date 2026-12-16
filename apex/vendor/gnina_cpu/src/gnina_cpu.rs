//! Rigid-receptor CPU docking with the Vina score and no CNN during search.
//! Port of GNINA v1.3.3 monte_carlo.cpp, bfgs.h, coords.cpp and main/main.cpp.
//! Portions Copyright 2006–2010 The Scripps Research Institute, Apache-2.0.

use crate::box_json::DockingBox;
use crate::grid::{
    eval_conf_and_grad_upstream_grid, native_grid_axes, GridCache, NonCachePocket, PrecalcTables,
};
use crate::mt19937::BoostMt19937;
use crate::prep::{multiply_native_quaternion, Conf, PreparedLigand, ReceptorAtom, TreeScratch};
use crate::sdf_io::PoseRecord;
use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const PI: f32 = std::f32::consts::PI;
const AUTHENTIC: f64 = 1000.0;

pub struct Budget {
    pub seed: u32,
    pub threads: usize,
    pub chains: usize,
    pub steps: usize,
    pub pre_iters: usize,
    pub full_iters: usize,
    pub saved: usize,
    pub modes: usize,
    pub trace_steps: usize,
    pub trace_chain: usize,
}

#[derive(Default)]
struct Counts {
    gradients: usize,
    accepts: usize,
    second_minimizations: usize,
}

pub struct Output {
    pub ordered: Vec<PoseRecord>,
    pub trace: String,
    pub diagnostics: String,
    /// Every merged candidate after the final refinement, in pool order (before any selection).
    /// Out-of-box candidates are kept with `energy == f32::MAX`, as in GNINA v1.3.3 `out_cont`.
    pub refined: Vec<Refined>,
}

/// One refined candidate of the merged pool (GNINA `output_type` after `refine_structure`).
pub struct Refined {
    /// All input-SDF atoms in original order (explicit hydrogens included), `f32` as carried by the search.
    pub coordinates: Vec<[f32; 3]>,
    /// Movable heavy-atom coordinates, the GNINA `output_type::coords` used for the 1 Å redundancy test.
    pub heavy: Vec<[f64; 3]>,
    /// Vina energy normalised by the rotor divisor, `f32::MAX` when the pose stayed outside the box.
    pub energy: f32,
    pub intra: f32,
}

impl Refined {
    pub fn valid(&self) -> bool {
        self.energy.is_finite() && self.energy != f32::MAX
    }
}

fn rms_f32(a: &[[f64; 3]], b: &[[f64; 3]]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b) {
        let delta = std::array::from_fn(|i| x[i] as f32 - y[i] as f32);
        sum += square_norm(delta);
    }
    if a.is_empty() { 0.0 } else { (sum / a.len() as f32).sqrt() }
}

/// GNINA v1.3.3 `main.cpp` selection after `refine_structure`: sort every refined candidate by the
/// CNN score (descending), keep a candidate only when its heavy-atom RMSD to every kept candidate is
/// above `min_rmsd` (`remove_redundant`, out-of-box candidates take part), then write the first `modes`
/// candidates whose energy is not `max_fl`. Returns indices into `refined` in output order.
pub fn select_native(refined: &[Refined], cnn_score: &[f32], min_rmsd: f32, modes: usize) -> Vec<usize> {
    assert_eq!(refined.len(), cnn_score.len());
    let mut order: Vec<usize> = (0..refined.len()).collect();
    order.sort_by(|&a, &b| cnn_score[b].total_cmp(&cnn_score[a]));
    let mut kept: Vec<usize> = Vec::new();
    for &i in &order {
        let closest = kept.iter().map(|&k| rms_f32(&refined[i].heavy, &refined[k].heavy)).min_by(f32::total_cmp);
        if closest.is_none_or(|rms| rms > min_rmsd) { kept.push(i); }
    }
    kept.into_iter().filter(|&i| refined[i].valid()).take(modes).collect()
}

#[derive(Clone)]
struct Candidate {
    conf: Conf,
    xyz: Vec<[f64; 3]>,
    energy: f32,
    intra: f32,
}

fn normalized_angle(mut x: f32) -> f32 {
    if !x.is_finite() { return 0.0; }
    while x > 3.0 * PI || x < -3.0 * PI {
        let delta = ((x.abs() - PI) / (2.0 * PI)).ceil() * (2.0 * PI);
        x -= delta.copysign(x);
    }
    if x > PI { x -= 2.0 * PI; }
    if x < -PI { x += 2.0 * PI; }
    if (-PI - f32::EPSILON..=PI + f32::EPSILON).contains(&x) { x } else { 0.0 }
}

fn square_norm(x: [f32; 3]) -> f32 {
    x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
}

fn perturb_orientation(conf: &mut Conf, delta: [f32; 3]) {
    let angle = square_norm(delta).sqrt();
    let rotation = if angle > f32::EPSILON {
        let inv = 1.0 / angle;
        let half = normalized_angle(angle) / 2.0;
        let (s, c) = crate::native_math::sin_cos(half);
        [c, s * (inv * delta[0]), s * (inv * delta[1]), s * (inv * delta[2])]
    } else { [1.0, 0.0, 0.0, 0.0] };
    let mut q = multiply_native_quaternion(rotation, conf.orientation.map(|x| x as f32));
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (n2 - 1.0).abs() >= 1e-6 {
        let inv = 1.0 / n2.sqrt();
        for x in &mut q { *x *= inv; }
    }
    conf.orientation = q.map(|x| x as f64);
}

fn apply_step(base: &Conf, change: &[f32], alpha: f32, target: &mut Conf) {
    target.clone_from(base);
    for a in 0..3 {
        target.position[a] = (base.position[a] as f32 + alpha * change[a]) as f64;
    }
    perturb_orientation(target, [alpha * change[3], alpha * change[4], alpha * change[5]]);
    for (angle, &rate) in target.torsions.iter_mut().zip(&change[6..]) {
        *angle = normalized_angle(*angle as f32 + normalized_angle(alpha * rate)) as f64;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0.0, |acc, (&x, &y)| acc + x * y)
}

struct Optimizer {
    scratch: TreeScratch,
    h: Vec<f32>,
    g: Vec<f32>,
    g_new: Vec<f32>,
    p: Vec<f32>,
    y: Vec<f32>,
    minus_hy: Vec<f32>,
    gradient: Vec<f64>,
    trial: Conf,
}

impl Optimizer {
    fn new(ligand: &PreparedLigand) -> Self {
        let n = 6 + ligand.num_torsions();
        Self {
            scratch: TreeScratch::new(ligand), h: vec![0.0; n * n], g: vec![0.0; n],
            g_new: vec![0.0; n], p: vec![0.0; n], y: vec![0.0; n],
            minus_hy: vec![0.0; n], gradient: vec![0.0; n], trial: Conf::reference(ligand),
        }
    }

    fn set_diagonal(&mut self, val: f32) {
        let n = self.g.len();
        for i in 0..n { self.h[i * (n + 1)] = val; }
    }

    fn minimize(
        &mut self, conf: &mut Conf, iterations: usize, counts: &mut Counts,
        mut eval: impl FnMut(&Conf, &mut TreeScratch, &mut [f64]) -> f64,
    ) {
        let n = self.g.len();
        self.h.fill(0.0);
        self.set_diagonal(1.0);
        let original = conf.clone();
        let initial = eval(conf, &mut self.scratch, &mut self.gradient) as f32;
        counts.gradients += 1;
        for (dst, &g) in self.g.iter_mut().zip(&self.gradient) { *dst = g as f32; }
        let mut value = initial;
        for step in 0..iterations {
            for (out, row) in self.p.iter_mut().zip(self.h.chunks_exact(n)) {
                *out = -dot(row, &self.g);
            }
            let pg = dot(&self.p, &self.g);
            let mut alpha = 1.0;
            let mut next = 0.0;
            for _ in 0..10 {
                apply_step(conf, &self.p, alpha, &mut self.trial);
                next = eval(&self.trial, &mut self.scratch, &mut self.gradient) as f32;
                counts.gradients += 1;
                if next - value < 0.0001 * alpha * pg { break; }
                alpha *= 0.5;
            }
            // The reference retains the last evaluated trial on line-search exhaustion.
            value = next;
            conf.clone_from(&self.trial);
            for i in 0..n {
                self.g_new[i] = self.gradient[i] as f32;
                self.y[i] = self.g_new[i] - self.g[i];
            }
            std::mem::swap(&mut self.g, &mut self.g_new);
            let norm2 = dot(&self.g, &self.g) as f64;
            if !norm2.is_finite() || norm2 < 1e-4 { break; }
            let yp = dot(&self.y, &self.p);
            if step == 0 {
                let yy = dot(&self.y, &self.y);
                if yy.abs() > f32::EPSILON { self.set_diagonal(alpha * yp / yy); }
            }
            if alpha * yp < f32::EPSILON { continue; }
            for (out, row) in self.minus_hy.iter_mut().zip(self.h.chunks_exact(n)) {
                *out = -dot(row, &self.y);
            }
            let yhy = -dot(&self.y, &self.minus_hy);
            let r = 1.0 / (alpha * yp);
            for i in 0..n {
                for j in i..n {
                    let increase = alpha * r
                        * (self.minus_hy[i] * self.p[j] + self.minus_hy[j] * self.p[i])
                        + alpha * alpha * (r * r * yhy + r) * self.p[i] * self.p[j];
                    self.h[i * n + j] += increase;
                    self.h[j * n + i] = self.h[i * n + j];
                }
            }
        }
        if !(value <= initial) { *conf = original; }
    }
}

fn distance(a: &[[f64; 3]], b: &[[f64; 3]]) -> f32 {
    let mut sum = 0.0;
    for (x, y) in a.iter().zip(b) {
        let delta = std::array::from_fn(|i| x[i] as f32 - y[i] as f32);
        sum += square_norm(delta);
    }
    (sum / a.len() as f32).sqrt()
}

fn closest(pose: &Candidate, pool: &[Candidate]) -> Option<(usize, f32)> {
    pool.iter().enumerate().map(|(i, old)| (i, distance(&pose.xyz, &old.xyz)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
}

fn insert(pool: &mut Vec<Candidate>, pose: Candidate, cutoff: f32, capacity: usize) {
    if let Some((i, _)) = closest(&pose, pool).filter(|&(_, rms)| rms < cutoff) {
        if pose.energy < pool[i].energy { pool[i] = pose; }
    } else if pool.len() < capacity {
        pool.push(pose);
    } else if let Some(last) = pool.last_mut() {
        if pose.energy < last.energy { *last = pose; }
    }
    pool.sort_by(|a, b| a.energy.total_cmp(&b.energy));
}

fn mutate(conf: &mut Conf, scratch: &TreeScratch, rng: &mut BoostMt19937) {
    match rng.gen_index(2 + conf.torsions.len()) {
        0 => {
            let delta = rng.random_inside_sphere();
            for i in 0..3 { conf.position[i] = (conf.position[i] as f32 + 2.0 * delta[i]) as f64; }
        }
        1 => {
            let origin = scratch.seg_origins[0];
            let mut sum = 0.0;
            for xyz in &scratch.heavy_xyz {
                sum += square_norm(std::array::from_fn(|i| xyz[i] as f32 - origin[i] as f32));
            }
            let radius = (sum / scratch.heavy_xyz.len() as f32).sqrt();
            if radius > f32::EPSILON {
                perturb_orientation(conf, rng.random_inside_sphere().map(|x| (2.0 / radius) * x));
            }
        }
        torsion => conf.torsions[torsion - 2] = rng.random_fl(-PI, PI) as f64,
    }
}

fn log_conf(log: &mut String, step: usize, event: &str, conf: &Conf) {
    writeln!(log, "{{\"event\":\"{event}\",\"step\":{step},\"position\":{:?},\"orientation\":{:?},\"torsions\":{:?}}}",
             conf.position, conf.orientation, conf.torsions).unwrap();
}

fn search_chain(
    ligand: &PreparedLigand, grid: &GridCache, budget: &Budget, seed: u32, trace_steps: usize,
) -> (Vec<Candidate>, Counts, String) {
    let mut rng = BoostMt19937::from_seed(seed);
    let mut opt = Optimizer::new(ligand);
    ligand.forward_kinematics(&Conf::reference(ligand), &mut opt.scratch);
    let mut current = Conf {
        position: std::array::from_fn(|i| rng.random_fl(grid.origin[i] as f32, grid.upper[i] as f32) as f64),
        orientation: rng.random_orientation().map(|x| x as f64),
        torsions: (0..ligand.num_torsions()).map(|_| rng.random_fl(-PI, PI) as f64).collect(),
    };
    let mut pool = Vec::new();
    let mut best = f32::MAX;
    let mut current_e = 0.0;
    let mut counts = Counts::default();
    let mut trace = String::new();
    if trace_steps != 0 { writeln!(trace, "{{\"event\":\"chain_seed\",\"seed\":{seed}}}").unwrap(); }
    for step in 0..budget.steps {
        let mut candidate = current.clone();
        if step < trace_steps { log_conf(&mut trace, step, "before_mutation", &candidate); }
        mutate(&mut candidate, &opt.scratch, &mut rng);
        if step < trace_steps { log_conf(&mut trace, step, "after_mutation", &candidate); }
        let mut gradients = 0;
        profile_region!(BfgsStage1, opt.minimize(&mut candidate, budget.pre_iters, &mut counts, |c, scratch, grad| {
            let e = eval_conf_and_grad_upstream_grid(ligand, grid, c, 10.0, scratch, grad);
            if step < trace_steps && gradients < 6 {
                log_conf(&mut trace, step, "gradient_enter", c);
                writeln!(trace, "{{\"event\":\"gradient_return\",\"step\":{step},\"energy\":{e}}}").unwrap();
            }
            gradients += 1;
            e
        }));
        let candidate_e = profile_region!(GridEnergy, grid.eval_inter_upstream(ligand, &opt.scratch.heavy_xyz, AUTHENTIC)) as f32;
        let accepted = step == 0 || candidate_e < current_e
            || rng.random_fl(0.0, 1.0) < crate::native_math::exp((current_e - candidate_e) / 1.2);
        if step < trace_steps {
            writeln!(trace, "{{\"event\":\"inter_return\",\"step\":{step},\"energy\":{candidate_e},\"accepted\":{accepted}}}").unwrap();
        }
        if !accepted { continue; }
        counts.accepts += 1;
        current = candidate;
        current_e = candidate_e;
        ligand.forward_kinematics(&current, &mut opt.scratch);
        if current_e < best || pool.len() < budget.saved {
            counts.second_minimizations += 1;
            profile_region!(BfgsStage2, opt.minimize(&mut current, budget.full_iters, &mut counts, |c, scratch, grad|
                eval_conf_and_grad_upstream_grid(ligand, grid, c, AUTHENTIC, scratch, grad)));
            current_e = profile_region!(GridEnergy, grid.eval_inter_upstream(ligand, &opt.scratch.heavy_xyz, AUTHENTIC)) as f32;
            ligand.forward_kinematics(&current, &mut opt.scratch);
            insert(&mut pool, Candidate {
                conf: current.clone(), xyz: opt.scratch.heavy_xyz.clone(), energy: current_e, intra: 0.0,
            }, 1.0, budget.saved);
            if current_e < best { best = current_e; }
        }
    }
    (pool, counts, trace)
}

pub fn dock(
    ligand: &PreparedLigand, receptor: &[ReceptorAtom], dbox: &DockingBox, budget: &Budget,
) -> Result<Output, String> {
    let started = Instant::now();
    let tables = PrecalcTables::new();
    let grid = GridCache::build_upstream(dbox, receptor, ligand, &tables, budget.threads);
    let direct = NonCachePocket::build(dbox, receptor, &tables);
    let mut master = BoostMt19937::from_seed(budget.seed);
    let seeds: Vec<_> = (0..budget.chains).map(|_| master.random_int(0, 1_000_000) as u32).collect();
    let grid_seconds = started.elapsed().as_secs_f64();
    let index = AtomicUsize::new(0);
    let mut runs = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..budget.threads.min(budget.chains)).map(|_| {
            let (seeds, index, grid) = (&seeds, &index, &grid);
            scope.spawn(move || {
                let mut results = Vec::new();
                loop {
                    let task = index.fetch_add(1, Ordering::Relaxed);
                    let Some(&seed) = seeds.get(task) else { break; };
                    let trace = if task == budget.trace_chain { budget.trace_steps } else { 0 };
                    results.push((task, search_chain(ligand, grid, budget, seed, trace)));
                }
                #[cfg(feature = "search-profile")]
                crate::search_profile::flush_thread();
                results
            })
        }).collect();
        let mut results = Vec::new();
        for worker in workers { results.extend(worker.join().map_err(|_| "GNINA chain failed")?); }
        Ok::<_, String>(results)
    })?;
    runs.sort_by_key(|row| row.0);
    let mut trace = String::new();
    let mut pool = Vec::new();
    let mut total = Counts::default();
    for (chain, (saved, c, log)) in runs {
        trace.push_str(&log);
        total.gradients += c.gradients;
        total.accepts += c.accepts;
        total.second_minimizations += c.second_minimizations;
        for (rank, pose) in saved.into_iter().enumerate() {
            if budget.trace_steps != 0 {
                let seed = seeds[chain];
                let seed_state_id = 1812433253u32.wrapping_mul(seed ^ (seed >> 30)).wrapping_add(1);
                writeln!(trace, "{{\"event\":\"chain_candidate\",\"chain\":{chain},\"seed_state_id\":{seed_state_id},\"rank\":{rank},\"energy\":{},\"position\":{:?},\"orientation\":{:?},\"torsions\":{:?}}}",
                    pose.energy as f64, pose.conf.position, pose.conf.orientation, pose.conf.torsions).unwrap();
            }
            insert(&mut pool, pose, 2.0, budget.saved);
        }
    }
    let merged = pool.len();
    let search_seconds = started.elapsed().as_secs_f64() - grid_seconds;
    let mut opt = Optimizer::new(ligand);
    let w = (0.1f64 * ((5.0f64 * 0.05846 / 0.1 - 1.0) as f32 + 1.0) as f64) as f32;
    let rot_divisor = (1.0 + (w * ligand.num_torsions() as f32) as f64 / 5.0) as f32;
    for (index, pose) in pool.iter_mut().enumerate() {
        if budget.trace_steps != 0 { log_conf(&mut trace, index, "refine_enter", &pose.conf); }
        let mut slope = 10.0;
        let mut valid = false;
        for _ in 0..5 {
            profile_region!(BfgsRefinement, opt.minimize(&mut pose.conf, budget.full_iters, &mut total, |c, scratch, grad|
                profile_region!(DirectGradient, direct.eval_conf_and_grad(ligand, c, AUTHENTIC, slope, scratch, grad))));
            ligand.forward_kinematics(&pose.conf, &mut opt.scratch);
            // non_cache::within() default margin of GNINA v1.3.3 (non_cache.h), used by refine_structure.
            if direct.within(&opt.scratch.heavy_xyz, 0.0001) {
                valid = true;
                break;
            }
            slope *= 10.0;
        }
        pose.xyz.clone_from(&opt.scratch.heavy_xyz);
        if budget.trace_steps != 0 { log_conf(&mut trace, index, "refine_return", &pose.conf); }
        pose.energy = f32::MAX;
        if valid {
            pose.intra = direct.exact_intra(ligand, &pose.xyz);
            let inter = direct.eval_inter(ligand, &pose.xyz, AUTHENTIC, 1000.0) as f32;
            let adjusted = (inter + pose.intra) - pose.intra;
            pose.energy = if adjusted.abs() < f32::EPSILON { 0.0 } else { adjusted / rot_divisor };
        }
    }
    let refined: Vec<Refined> = pool.iter().map(|pose| {
        ligand.forward_kinematics(&pose.conf, &mut opt.scratch);
        Refined {
            coordinates: ligand.render_original_sdf_coords(&opt.scratch),
            heavy: pose.xyz.clone(), energy: pose.energy, intra: pose.intra,
        }
    }).collect();
    pool.sort_by(|a, b| a.energy.total_cmp(&b.energy));
    let mut filtered = Vec::new();
    for pose in pool {
        if !pose.energy.is_finite() || pose.energy == f32::MAX { continue; }
        if closest(&pose, &filtered).is_none_or(|(_, rms)| rms > 1.0) {
            filtered.push(pose);
            if filtered.len() == budget.modes { break; }
        }
    }
    let ordered: Vec<_> = filtered.into_iter().map(|pose| {
        ligand.forward_kinematics(&pose.conf, &mut opt.scratch);
        PoseRecord {
            coordinates: ligand.render_original_sdf_coords(&opt.scratch),
            minimized_affinity: pose.energy as f64, minimized_intramol: pose.intra as f64,
        }
    }).collect();
    if ordered.is_empty() { return Err("no valid in-box GNINA poses".into()); }
    let (grid_min, dimensions) = native_grid_axes(dbox);
    let diagnostics = format!(
        "{{\"mode\":\"v133\",\"seed\":{},\"chain_seeds\":{:?},\"threads\":{},\"chains\":{},\"mc_steps_per_chain\":{},\"pre_bfgs_steps\":{},\"full_bfgs_steps\":{},\"saved_per_chain\":{},\"returned_poses\":{},\"heavy_atoms\":{},\"polar_h\":{},\"active_torsions\":{},\"grid_min\":{:?},\"grid_dimensions\":{:?},\"merged_candidates\":{merged},\"gradient_evaluations\":{},\"metropolis_accepts\":{},\"stage2_calls\":{},\"grid_seconds\":{grid_seconds},\"search_seconds\":{search_seconds},\"wall_seconds\":{}}}\n",
        budget.seed, seeds, budget.threads, budget.chains, budget.steps, budget.pre_iters,
        budget.full_iters, budget.saved, ordered.len(), ligand.heavy_atoms.len(), ligand.perceived_polar_h,
        ligand.num_torsions(), grid_min, dimensions, total.gradients, total.accepts,
        total.second_minimizations, started.elapsed().as_secs_f64(),
    );
    Ok(Output { ordered, trace, diagnostics, refined })
}

#[cfg(test)]
mod original_selection_tests {
    use super::*;

    fn pose(x: f64, energy: f32) -> Refined {
        Refined { coordinates: vec![], heavy: vec![[x, 0.0, 0.0], [x + 1.5, 0.0, 0.0]], energy, intra: 0.0 }
    }

    #[test]
    fn cnn_sort_then_one_angstrom_filter_then_valid_poses() {
        // 1 is 0.5 A from 0 and is dropped. 2 is outside the box, still shadows 3 (0.9 A away),
        // and is not written. 4 is far and valid.
        let refined = vec![pose(0.0, -7.0), pose(0.5, -7.5), pose(5.0, f32::MAX), pose(5.9, -6.0), pose(20.0, -5.0)];
        let cnn = [0.9, 0.8, 0.7, 0.6, 0.5];
        assert_eq!(select_native(&refined, &cnn, 1.0, 9), vec![0, 4]);
        assert_eq!(select_native(&refined, &cnn, 1.0, 1), vec![0]);
    }

    #[test]
    fn cnn_score_not_energy_decides_the_order() {
        let refined = vec![pose(0.0, -9.0), pose(10.0, -1.0), pose(20.0, -5.0)];
        assert_eq!(select_native(&refined, &[0.1, 0.9, 0.5], 1.0, 9), vec![1, 2, 0]);
    }
}
