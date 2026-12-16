//! Monte Carlo + BFGS physical global search policies:
//! - `Policy::Qvina2`: QuickVina 2.1 (`QVina_2.1`, `0d064d4760f231ca8acec22e3cea63daa25879de`)
//!   with `VisitedHistory` (`5*d` ring buffer, `4*d` nearest neighbors, secant/gradient-sign
//!   `interesting(x, f, g)` filter at BFGS entry), classical single-DOF Vina mutation,
//!   `max_saved_mins = 20`, `min_rmsd = 1.0 A`, and `energy_range = 3.0 kcal/mol`.
//! - `Policy::Gnina`: GNINA v1.3.3 (`v1.3.3`, `6fe1ce2bb9c35c8067de9f49bb9169857dfbad70`, `smina`
//!   physical Monte Carlo) with two-stage truncated BFGS pre-evaluation -> Metropolis gate ->
//!   full `AccurateQuadratic` BFGS refinement, `num_mc_saved = 50`, `min_rmsd_filter = 1.0 A`,
//!   and no `3.0 kcal/mol` energy-window truncation.

use crate::bfgs::{bfgs_minimize, BfgsWorkspace, LineSearchMode};
use crate::box_json::DockingBox;
use crate::grid::{eval_conf_and_grad, eval_exact_pose, GridCache, PrecalcTables};
use crate::prep::{
    dist_sq3, quat_increment_world, quat_normalize, wrap_angle, Conf, PreparedLigand, ReceptorAtom,
    TreeScratch,
};
use crate::visited::VisitedHistory;
use crate::{Policy, Pose, SearchDiagnostics};
use std::f64::consts::{PI, TAU};

const METROPOLIS_TEMP: f64 = 1.2;
const MIN_RMSD_FILTER: f64 = 1.0;
const QVINA2_ENERGY_RANGE: f64 = 3.0;
const EXHAUSTIVENESS: usize = 8;

/// Deterministic 64-bit PRNG (`SplitMix64` seeding + `Xoshiro256++` core).
#[derive(Clone, Debug)]
pub struct Rng64 {
    s: [u64; 4],
}

impl Rng64 {
    pub fn from_seed(seed: u64, stream: u64) -> Self {
        let mut sm = seed ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next_sm = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            s: [next_sm(), next_sm(), next_sm(), next_sm()],
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    #[inline]
    pub fn gen_index(&mut self, upper_exclusive: usize) -> usize {
        if upper_exclusive <= 1 {
            return 0;
        }
        ((self.next_u64() as u128 * (upper_exclusive as u128)) >> 64) as usize
    }

    /// Uniform point inside the 3D unit ball (`||v|| <= 1.0`, `random_inside_sphere` in Vina).
    pub fn random_inside_ball(&mut self) -> [f64; 3] {
        loop {
            let x = self.uniform(-1.0, 1.0);
            let y = self.uniform(-1.0, 1.0);
            let z = self.uniform(-1.0, 1.0);
            if x * x + y * y + z * z <= 1.0 {
                return [x, y, z];
            }
        }
    }

    /// Haar-uniform unit quaternion on `SO(3)` (Shoemake, 1992).
    pub fn random_quaternion(&mut self) -> [f64; 4] {
        let u1 = self.next_f64();
        let u2 = self.next_f64() * TAU;
        let u3 = self.next_f64() * TAU;
        let r1 = (1.0 - u1).sqrt();
        let r2 = u1.sqrt();
        quat_normalize([u3.cos() * r2, u2.sin() * r1, u2.cos() * r1, u3.sin() * r2])
    }
}

pub fn resolve_worker_threads() -> usize {
    for var in ["APEX_VINA_THREADS", "RAYON_NUM_THREADS"] {
        if let Ok(val) = std::env::var(var) {
            if let Ok(n) = val.trim().parse::<usize>() {
                if n >= 1 {
                    return n;
                }
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
}

#[derive(Clone, Debug)]
struct SavedCandidate {
    conf: Conf,
    heavy_xyz: Vec<[f64; 3]>,
    total_energy: f64,
}

#[derive(Clone, Debug)]
struct ChainResult {
    candidates: Vec<SavedCandidate>,
    visited_out: Option<VisitedHistory>,
    mc_steps: u64,
    bfgs_calls: u64,
    bfgs_steps: u64,
    visited_skips: u64,
}

#[inline]
fn heavy_rmsd(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let n = a.len().min(b.len()).max(1);
    let mut sum = 0.0;
    for i in 0..n {
        sum += dist_sq3(a[i], b[i]);
    }
    (sum / (n as f64)).sqrt()
}

/// Inserts a minimized basin into the per-chain `output_container` (`monte_carlo.cpp`),
/// replacing a `< min_rmsd` neighbor if lower in energy, or appending/evicting worst up to `cap`.
fn add_to_saved_container(
    container: &mut Vec<SavedCandidate>,
    cand: SavedCandidate,
    min_rmsd: f64,
    cap: usize,
) {
    if !cand.total_energy.is_finite() || cap == 0 {
        return;
    }

    // Find closest existing saved pose:
    let mut closest: Option<(usize, f64)> = None;
    for (i, ex) in container.iter().enumerate() {
        let r = heavy_rmsd(&cand.heavy_xyz, &ex.heavy_xyz);
        if r < min_rmsd {
            match closest {
                None => closest = Some((i, r)),
                Some((_, best_r)) if r < best_r => closest = Some((i, r)),
                _ => {}
            }
        }
    }

    if let Some((idx, _)) = closest {
        if cand.total_energy < container[idx].total_energy {
            container[idx] = cand;
        }
        return;
    }

    if container.len() < cap {
        container.push(cand);
    } else if let Some((worst_idx, worst_e)) = container
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_energy.total_cmp(&b.1.total_energy))
        .map(|(i, c)| (i, c.total_energy))
    {
        if cand.total_energy < worst_e {
            container[worst_idx] = cand;
        }
    }
}

/// Clash-avoiding random initialization inside `dbox` (`randomize.cpp`).
fn randomize_start_in_box(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    trials: usize,
    rng: &mut Rng64,
    ws: &mut BfgsWorkspace,
) -> (Conf, f64) {
    let lo = dbox.min_corner();
    let hi = dbox.max_corner();
    // Keep initial root placement at least `1.5 A` inside nominal box walls when box permits:
    let margin = [
        (0.15 * dbox.size[0]).min(2.0),
        (0.15 * dbox.size[1]).min(2.0),
        (0.15 * dbox.size[2]).min(2.0),
    ];
    let r_lo = [lo[0] + margin[0], lo[1] + margin[1], lo[2] + margin[2]];
    let r_hi = [hi[0] - margin[0], hi[1] - margin[1], hi[2] - margin[2]];
    let m = lig.num_torsions();

    let mut best_conf: Option<Conf> = None;
    let mut best_e = f64::INFINITY;

    for _ in 0..trials.max(1) {
        let pos = [
            rng.uniform(r_lo[0], r_hi[0]),
            rng.uniform(r_lo[1], r_hi[1]),
            rng.uniform(r_lo[2], r_hi[2]),
        ];
        let ori = rng.random_quaternion();
        let mut tors = Vec::with_capacity(m);
        for _ in 0..m {
            tors.push(rng.uniform(-PI, PI));
        }
        let cand = Conf {
            position: pos,
            orientation: ori,
            torsions: tors,
        };
        let e = eval_conf_and_grad(lig, grid, dbox, &cand, &mut ws.scratch, &mut ws.g);
        if e.is_finite() && e < best_e {
            best_e = e;
            best_conf = Some(cand);
        }
    }

    let chosen = best_conf.unwrap_or_else(|| Conf {
        position: dbox.center,
        orientation: [1.0, 0.0, 0.0, 0.0],
        torsions: vec![0.0; m],
    });
    (chosen, best_e)
}

/// Classical Vina / QuickVina 2.1 single-category mutation (`src/lib/mutate.cpp`).
fn mutate_qvina2(conf: &mut Conf, gyration_radius: f64, amplitude: f64, rng: &mut Rng64) {
    let m = conf.torsions.len();
    let which = rng.gen_index(2 + m);
    if which == 0 {
        let delta = rng.random_inside_ball();
        conf.position[0] += amplitude * delta[0];
        conf.position[1] += amplitude * delta[1];
        conf.position[2] += amplitude * delta[2];
    } else if which == 1 {
        let gr = gyration_radius.max(1.0);
        let rot_amp = amplitude / gr;
        let delta = rng.random_inside_ball();
        conf.orientation = quat_increment_world(
            conf.orientation,
            [rot_amp * delta[0], rot_amp * delta[1], rot_amp * delta[2]],
        );
    } else {
        let idx = which - 2;
        conf.torsions[idx] = rng.uniform(-PI, PI);
    }
}

/// GNINA v1.3.3 / smina physical mutation (`gninasrc/lib/mutate.cpp` at `6fe1ce2`):
/// Single-DOF Vina/smina `mutate_conf` (`position` ball, `orientation` ball scaled by
/// `gyration_radius`, or uniform `[-pi, pi]` torsion jump).
#[inline]
fn mutate_gnina(conf: &mut Conf, gyration_radius: f64, amplitude: f64, rng: &mut Rng64) {
    mutate_qvina2(conf, gyration_radius, amplitude, rng);
}

#[inline]
fn metropolis_accept(old_e: f64, new_e: f64, temperature: f64, rng: &mut Rng64) -> bool {
    if new_e < old_e {
        return true;
    }
    let dt = (new_e - old_e) / temperature;
    if dt > 50.0 {
        return false;
    }
    rng.next_f64() < (-dt).exp()
}

/// Runs a single QuickVina 2.1 (`Policy::Qvina2`) Monte Carlo + `Visited`-gated BFGS chain.
fn run_qvina2_chain(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    seed: u64,
    chain_idx: usize,
    initial_visited: Option<VisitedHistory>,
) -> ChainResult {
    let d = 6 + lig.num_torsions();
    let bfgs_steps = ((25 + lig.heavy_atoms.len()) / 3).clamp(12, 34);
    let mc_steps = (220 + 42 * d).min(1250);
    let mut rng = Rng64::from_seed(seed ^ 0x5156_494E_4132_0001, chain_idx as u64);
    let mut ws = BfgsWorkspace::new(lig);
    let mut tried = initial_visited.unwrap_or_else(|| VisitedHistory::new(d));
    let mut saved: Vec<SavedCandidate> = Vec::with_capacity(20);

    let (mut cur_conf, _) = randomize_start_in_box(lig, grid, dbox, 96, &mut rng, &mut ws);
    let mut bfgs_calls = 1u64;
    let init_out = bfgs_minimize(
        lig,
        grid,
        dbox,
        &mut cur_conf,
        bfgs_steps,
        LineSearchMode::FastArmijo,
        Some(&mut tried),
        &mut ws,
    );
    let mut cur_e = init_out.energy;
    let mut total_bfgs_steps = init_out.steps_taken as u64;
    let mut best_e = cur_e;

    lig.forward_kinematics(&cur_conf, &mut ws.scratch);
    add_to_saved_container(
        &mut saved,
        SavedCandidate {
            conf: cur_conf.clone(),
            heavy_xyz: ws.scratch.heavy_xyz.clone(),
            total_energy: cur_e,
        },
        MIN_RMSD_FILTER,
        20,
    );

    for _step in 0..mc_steps {
        let mut cand = cur_conf.clone();
        mutate_qvina2(&mut cand, lig.gyration_radius, 2.0, &mut rng);

        bfgs_calls += 1;
        let out = bfgs_minimize(
            lig,
            grid,
            dbox,
            &mut cand,
            bfgs_steps,
            LineSearchMode::FastArmijo,
            Some(&mut tried),
            &mut ws,
        );
        total_bfgs_steps += out.steps_taken as u64;

        // In QVina 2.1, if `tried.interesting` returned `false`, BFGS was skipped (`out.skipped_by_visited`);
        // only minimized or genuinely competitive states advance the Markov chain and saved container.
        if out.skipped_by_visited && out.energy >= cur_e {
            continue;
        }

        if out.energy < best_e || metropolis_accept(cur_e, out.energy, METROPOLIS_TEMP, &mut rng) {
            cur_conf = cand;
            cur_e = out.energy;
            if cur_e < best_e {
                best_e = cur_e;
            }
            lig.forward_kinematics(&cur_conf, &mut ws.scratch);
            add_to_saved_container(
                &mut saved,
                SavedCandidate {
                    conf: cur_conf.clone(),
                    heavy_xyz: ws.scratch.heavy_xyz.clone(),
                    total_energy: cur_e,
                },
                MIN_RMSD_FILTER,
                20,
            );
        }
    }

    let visited_skips = tried.skips;
    ChainResult {
        candidates: saved,
        visited_out: Some(tried),
        mc_steps: mc_steps as u64,
        bfgs_calls,
        bfgs_steps: total_bfgs_steps,
        visited_skips,
    }
}

/// Runs a single GNINA v1.3.3 (`Policy::Gnina`) physical Monte Carlo chain (`!minimize_single_full`
/// in `gninasrc/lib/monte_carlo.cpp`: `(25 + N_heavy)/3` truncated BFGS pre-evaluation ->
/// Metropolis gate (`T = 1.2`) -> full `AccurateQuadratic` BFGS refinement).
fn run_gnina_chain(
    lig: &PreparedLigand,
    grid: &GridCache,
    dbox: &DockingBox,
    seed: u64,
    chain_idx: usize,
) -> ChainResult {
    let d = 6 + lig.num_torsions();
    let pre_bfgs_steps = ((25 + lig.heavy_atoms.len()) / 3).clamp(12, 34);
    let full_bfgs_steps = (pre_bfgs_steps * 2).max(48);
    let mc_steps = (240 + 46 * d).min(1350);
    let mut rng = Rng64::from_seed(seed ^ 0x474E_494E_4131_3333, chain_idx as u64);
    let mut ws = BfgsWorkspace::new(lig);
    let mut saved: Vec<SavedCandidate> = Vec::with_capacity(50);

    let (mut cur_conf, _) = randomize_start_in_box(lig, grid, dbox, 144, &mut rng, &mut ws);
    let mut bfgs_calls = 1u64;
    let init_out = bfgs_minimize(
        lig,
        grid,
        dbox,
        &mut cur_conf,
        full_bfgs_steps,
        LineSearchMode::AccurateQuadratic,
        None,
        &mut ws,
    );
    let mut cur_e = init_out.energy;
    let mut total_bfgs_steps = init_out.steps_taken as u64;
    let mut best_e = cur_e;

    lig.forward_kinematics(&cur_conf, &mut ws.scratch);
    add_to_saved_container(
        &mut saved,
        SavedCandidate {
            conf: cur_conf.clone(),
            heavy_xyz: ws.scratch.heavy_xyz.clone(),
            total_energy: cur_e,
        },
        MIN_RMSD_FILTER,
        50,
    );

    for _step in 0..mc_steps {
        let mut cand = cur_conf.clone();
        mutate_gnina(&mut cand, lig.gyration_radius, 2.0, &mut rng);

        // Stage 1 (`!minimize_single_full`): truncated BFGS pre-evaluation
        bfgs_calls += 1;
        let pre_out = bfgs_minimize(
            lig,
            grid,
            dbox,
            &mut cand,
            pre_bfgs_steps,
            LineSearchMode::FastArmijo,
            None,
            &mut ws,
        );
        total_bfgs_steps += pre_out.steps_taken as u64;

        // Metropolis check on truncated pre-evaluation (`T = 1.2`)
        if pre_out.energy < best_e
            || metropolis_accept(cur_e, pre_out.energy, METROPOLIS_TEMP, &mut rng)
        {
            // Stage 2: full `AccurateQuadratic` BFGS refinement
            bfgs_calls += 1;
            let full_out = bfgs_minimize(
                lig,
                grid,
                dbox,
                &mut cand,
                full_bfgs_steps,
                LineSearchMode::AccurateQuadratic,
                None,
                &mut ws,
            );
            total_bfgs_steps += full_out.steps_taken as u64;

            cur_conf = cand;
            cur_e = full_out.energy;
            if cur_e < best_e {
                best_e = cur_e;
            }
            lig.forward_kinematics(&cur_conf, &mut ws.scratch);
            add_to_saved_container(
                &mut saved,
                SavedCandidate {
                    conf: cur_conf.clone(),
                    heavy_xyz: ws.scratch.heavy_xyz.clone(),
                    total_energy: cur_e,
                },
                MIN_RMSD_FILTER,
                50,
            );
        }
    }

    ChainResult {
        candidates: saved,
        visited_out: None,
        mc_steps: mc_steps as u64,
        bfgs_calls,
        bfgs_steps: total_bfgs_steps,
        visited_skips: 0,
    }
}

fn execute_chains_in_parallel<F>(
    indices: &[usize],
    num_threads: usize,
    run_one: F,
) -> Result<Vec<(usize, ChainResult)>, String>
where
    F: Fn(usize) -> ChainResult + Sync,
{
    let workers = num_threads.max(1).min(indices.len().max(1));
    if workers <= 1 {
        return Ok(indices.iter().map(|&idx| (idx, run_one(idx))).collect());
    }
    let chunk_size = indices.len().div_ceil(workers);
    let mut results = Vec::with_capacity(indices.len());
    let mut worker_failed = false;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for chunk in indices.chunks(chunk_size) {
            let run_ref = &run_one;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &idx in chunk {
                    local.push((idx, run_ref(idx)));
                }
                local
            }));
        }
        for h in handles {
            match h.join() {
                Ok(sub) => results.extend(sub),
                Err(_) => worker_failed = true,
            }
        }
    });
    if worker_failed || results.len() != indices.len() {
        return Err("apex_vina worker thread failed during Monte Carlo chain execution".to_string());
    }
    results.sort_by_key(|(idx, _)| *idx);
    Ok(results)
}

pub fn run_search_pipeline(
    receptor: &[ReceptorAtom],
    ligand: &PreparedLigand,
    dbox: &DockingBox,
    policy: Policy,
    seed: u64,
    max_poses: usize,
) -> Result<(Vec<Pose>, SearchDiagnostics), String> {
    let num_threads = resolve_worker_threads();
    let precalc = PrecalcTables::new();
    let grid = GridCache::build(dbox, receptor, ligand, &precalc, num_threads);

    let chain_results: Vec<(usize, ChainResult)> = match policy {
        Policy::Qvina2 => {
            // Deterministic two-wave execution (`chains 0..4` then `4..8`):
            // Wave 1 chains inherit a deterministic merged `VisitedHistory` from Wave 0,
            // providing genuine cross-chain `Visited` acceleration while remaining 100%
            // bit-for-bit deterministic independent of `num_threads`!
            let wave0_ids: Vec<usize> = (0..(EXHAUSTIVENESS / 2)).collect();
            let wave1_ids: Vec<usize> = ((EXHAUSTIVENESS / 2)..EXHAUSTIVENESS).collect();

            let mut out = execute_chains_in_parallel(&wave0_ids, num_threads, |c| {
                run_qvina2_chain(ligand, &grid, dbox, seed, c, None)
            })?;

            let d = 6 + ligand.num_torsions();
            let mut shared_visited = VisitedHistory::new(d);
            for (_, cr) in &out {
                if let Some(ref v) = cr.visited_out {
                    shared_visited.extend_from(v);
                }
            }

            let wave1 = execute_chains_in_parallel(&wave1_ids, num_threads, |c| {
                let mut v_seed = shared_visited.clone();
                // Reset per-chain skip counter so diagnostics sum cleanly without double-counting Wave 0 skips:
                v_seed.skips = 0;
                v_seed.checks = 0;
                run_qvina2_chain(ligand, &grid, dbox, seed, c, Some(v_seed))
            })?;
            out.extend(wave1);
            out.sort_by_key(|(idx, _)| *idx);
            out
        }
        Policy::Gnina => {
            let all_ids: Vec<usize> = (0..EXHAUSTIVENESS).collect();
            execute_chains_in_parallel(&all_ids, num_threads, |c| {
                run_gnina_chain(ligand, &grid, dbox, seed, c)
            })?
        }
    };

    let mut total_mc_steps = 0u64;
    let mut total_bfgs_calls = 0u64;
    let mut total_bfgs_steps = 0u64;
    let mut total_visited_skips = 0u64;
    let mut raw_candidates: Vec<SavedCandidate> = Vec::new();

    for (_, cr) in chain_results {
        total_mc_steps += cr.mc_steps;
        total_bfgs_calls += cr.bfgs_calls;
        total_bfgs_steps += cr.bfgs_steps;
        total_visited_skips += cr.visited_skips;
        raw_candidates.extend(cr.candidates);
    }

    if raw_candidates.is_empty() {
        return Err("search produced no finite candidate poses".to_string());
    }

    // Score every candidate with exact pairwise Vina scoring (`E_inter / (1 + 0.05846 * N_rot)` + intra check):
    // Note: in Vina, candidates across chains are ranked by total energy `E_inter + E_intra` (subtracting best `E_intra`),
    // while reported `native_score` is `E_inter / (1 + 0.05846 * N_rot)`.
    struct EvaluatedCand {
        conf: Conf,
        heavy_xyz: Vec<[f64; 3]>,
        rank_energy: f64,
        affinity_kcal: f64,
    }

    let mut evaluated = Vec::with_capacity(raw_candidates.len());
    for cand in raw_candidates {
        let exact = eval_exact_pose(ligand, receptor, &cand.heavy_xyz);
        if exact.affinity_kcal_mol.is_finite() && exact.intra_energy_curled.is_finite() {
            evaluated.push(EvaluatedCand {
                conf: cand.conf,
                heavy_xyz: cand.heavy_xyz,
                rank_energy: exact.inter_energy_curled + exact.intra_energy_curled,
                affinity_kcal: exact.affinity_kcal_mol,
            });
        }
    }

    if evaluated.is_empty() {
        return Err("no finite exact Vina poses survived evaluation".to_string());
    }

    // Sort ascending by Vina total energy (`E_inter + E_intra`), tie-breaking by `affinity_kcal`:
    evaluated.sort_by(|a, b| {
        a.rank_energy
            .total_cmp(&b.rank_energy)
            .then_with(|| a.affinity_kcal.total_cmp(&b.affinity_kcal))
    });

    // Cluster by heavy-atom RMSD `>= 1.0 A`:
    let mut clustered: Vec<EvaluatedCand> = Vec::with_capacity(max_poses.min(evaluated.len()));
    let best_affinity = evaluated
        .iter()
        .map(|c| c.affinity_kcal)
        .fold(f64::INFINITY, f64::min);

    for cand in evaluated {
        if policy == Policy::Qvina2 && !clustered.is_empty() {
            if cand.affinity_kcal > best_affinity + QVINA2_ENERGY_RANGE {
                continue;
            }
        }
        let distinct = clustered
            .iter()
            .all(|kept| heavy_rmsd(&cand.heavy_xyz, &kept.heavy_xyz) >= MIN_RMSD_FILTER);
        if distinct {
            clustered.push(cand);
            if clustered.len() >= max_poses {
                break;
            }
        }
    }

    // Sort final output poses strictly ascending by `native_score` (`affinity_kcal`):
    clustered.sort_by(|a, b| a.affinity_kcal.total_cmp(&b.affinity_kcal));

    let mut scratch = TreeScratch::new(ligand);
    let mut poses = Vec::with_capacity(clustered.len());
    for c in &clustered {
        ligand.forward_kinematics(&c.conf, &mut scratch);
        let coordinates = ligand.render_original_sdf_coords(&scratch);
        let native_score = c.affinity_kcal as f32;
        if !native_score.is_finite()
            || coordinates
                .iter()
                .any(|xyz| !xyz[0].is_finite() || !xyz[1].is_finite() || !xyz[2].is_finite())
        {
            return Err("non-finite coordinate or score generated during pose rendering".to_string());
        }
        poses.push(Pose {
            coordinates,
            native_score,
        });
    }

    let diag = SearchDiagnostics {
        policy,
        chains: EXHAUSTIVENESS,
        worker_threads: num_threads,
        ligand_sdf_atoms: ligand.num_sdf_atoms,
        ligand_heavy_atoms: ligand.heavy_atoms.len(),
        active_torsions: ligand.num_active_torsions,
        receptor_pocket_atoms: receptor.len(),
        mc_steps: total_mc_steps,
        bfgs_calls: total_bfgs_calls,
        bfgs_steps: total_bfgs_steps,
        visited_skips: total_visited_skips,
    };

    Ok((poses, diag))
}
