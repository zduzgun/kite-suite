//! KITE-GA as a plain Rust library.
//!
//! The search itself is based on the frozen KITE motor A run core from
//! `KITE/rust/kite_core/src` (see `NOTICE.md`): the Jones 1997 island GA, the two-pass Kabsch chromosome
//! decoding, the grid ChemPLP terms and the Nelder-Mead polish. This research build uses the
//! Numba motor's MT19937 stream and SeedSequence sub-seeds. This file provides
//! `kitedock` used to do in Python around that core, minus Python: building the GA problem from a prepared
//! ChemPLP scorer, running the independent runs, and clustering their candidates into poses.
//!
//! Atom order is the caller's from end to end. `Pose::coordinates[i]` is the caller's atom `i`, so poses
//! come back in the original SDF order without a permutation step that could silently go wrong.
//!
//! Two conventions the pool merger has to know:
//!
//! * `native_score` is the polished grid ChemPLP total, and **lower is better**. It is not a binding free
//!   energy and must never be compared against another engine's raw score.
//! * The GA is seeded from a `u64`; runs of the same case with the same seed, settings and prepared problem
//!   give the same candidates whatever the thread count, because results are collected in run order.

pub mod decode;
pub mod ga;
pub mod lapack_svd;
mod legacy_rng;
#[cfg(feature = "mmff94")]
mod mmff_types;
#[cfg(feature = "mmff94")]
mod mmff_params;
#[cfg(feature = "mmff94")]
mod mmff_energy;
#[allow(dead_code)]
mod mt19937;
pub mod polish;
pub mod pose;
pub mod prepare;
pub mod runs;
pub mod score;
pub mod topology;

pub use decode::DecodeArgs;
pub use score::Scorer;
pub use topology::LigandTopology;

use decode::MIN_PAIRS;

/// A selected GA pose in the caller's atom order, at search precision.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub coordinates: Vec<[f64; 3]>,
    pub native_score: f64,
}

/// GA settings. The defaults are the ones KITE motor A runs with (Jones 1997 plus the KITE plan values).
#[derive(Clone, Copy, Debug)]
pub struct GaSettings {
    pub n_islands: usize,
    pub pop: usize,
    pub n_ops: usize,
    pub p_cross: f64,
    pub p_mut: f64,
    pub p_migr: f64,
    pub sel_pressure: f64,
    pub niche_rmsd: f64,
    /// Niche-distinct candidates kept per run.
    pub n_keep: usize,
    /// Independent GA runs of the case.
    pub n_runs: usize,
    /// Nelder-Mead evaluation budget per candidate.
    pub polish_evals: i64,
    /// Rayon threads for the runs; 4 is what the KITE comparisons fix every engine to.
    pub threads: usize,
    pub cluster_rmsd: f64,
    pub max_poses: usize,
}

impl Default for GaSettings {
    fn default() -> Self {
        Self {
            n_islands: 5,
            pop: 100,
            n_ops: 100_000,
            p_cross: 0.475,
            p_mut: 0.475,
            p_migr: 0.05,
            sel_pressure: 1.1,
            niche_rmsd: 1.0,
            n_keep: 10,
            n_runs: 20,
            polish_evals: 5_000,
            threads: 4,
            cluster_rmsd: 1.0,
            max_poses: 9,
        }
    }
}

impl GaSettings {
    pub fn validate(&self) -> Result<(), String> {
        if (self.p_cross + self.p_mut + self.p_migr - 1.0).abs() > 1e-12 {
            return Err("operator probabilities must sum to 1".into());
        }
        if self.n_islands == 0 || self.pop == 0 {
            return Err("islands and population must be positive".into());
        }
        if self.n_runs == 0 {
            return Err("at least one GA run is required".into());
        }
        if self.n_keep == 0 || self.max_poses == 0 {
            return Err("n_keep and max_poses must be positive".into());
        }
        if self.polish_evals < 1 {
            return Err("polish_evals must be positive".into());
        }
        if !(self.niche_rmsd.is_finite() && self.niche_rmsd > 0.0) {
            return Err("niche_rmsd must be a positive number".into());
        }
        if !(self.cluster_rmsd.is_finite() && self.cluster_rmsd > 0.0) {
            return Err("cluster_rmsd must be a positive number".into());
        }
        Ok(())
    }

    fn ga_config(&self) -> ga::GaConfig {
        ga::GaConfig {
            n_islands: self.n_islands,
            pop: self.pop,
            n_ops: self.n_ops,
            p_cross: self.p_cross,
            p_mut: self.p_mut,
            niche_rmsd: self.niche_rmsd,
        }
    }
}

/// A prepared case: the ChemPLP scorer and the chromosome definition the GA searches over.
///
/// Built from raw receptor PDB, ligand SDF V2000, and docking box specifications via [`prepare::case::prepare_case`]
/// or top-level [`search_files`].
pub struct Problem {
    pub decode: DecodeArgs,
    pub scorer: Scorer,
    niche_idx: Vec<usize>,
    mut_genes: Vec<usize>,
    alpha: Vec<i64>,
    gene_class: Vec<usize>,
}

impl Problem {
    /// Derives the GA problem the way `kitedock.ga_core.GAProblem.build` and `chromosome.ChromSpec` do, and
    /// refuses a chromosome layout the decoder could never satisfy.
    ///
    /// `heavy` is the ligand's heavy atoms in the caller's order; it is the niche fallback when the ligand
    /// has fewer than three polar atoms.
    pub fn new(decode: DecodeArgs, scorer: Scorer, heavy: &[usize]) -> Result<Self, String> {
        let d = &decode;
        if d.acc_idx.len() != d.n_acc || d.don_h.len() != d.n_don || (d.n_hyd != 0 && d.apolar_idx.len() != d.n_hyd) {
            return Err("chromosome feature counts disagree with the feature lists".into());
        }
        if d.o_acc != d.n_tors || d.o_don != d.o_acc + d.n_acc || d.o_hyd != d.o_don + d.n_don {
            return Err("chromosome segment offsets are not contiguous".into());
        }
        if d.pose.mv_ptr.len() != d.n_tors + 1 {
            return Err("torsion count disagrees with the pose arrays".into());
        }
        let n_atoms = d.pose.xyz0.len();
        let out_of_range = d.acc_idx.iter().chain(d.apolar_idx.iter()).any(|&a| a >= n_atoms)
            || d.don_h.iter().flatten().any(|&a| a >= n_atoms);
        if out_of_range {
            return Err("a chromosome feature points outside the ligand".into());
        }
        if heavy.iter().any(|&a| a >= n_atoms) {
            return Err("a heavy atom index is outside the ligand".into());
        }

        let alpha: Vec<i64> = std::iter::repeat(d.don_pts.len() as i64)
            .take(d.n_acc)
            .chain(std::iter::repeat(d.acc_pts.len() as i64).take(d.n_don))
            .chain(std::iter::repeat(d.hyd_pts.len() as i64).take(d.n_hyd))
            .collect();
        let gene_class: Vec<usize> = std::iter::repeat(0usize)
            .take(d.n_acc)
            .chain(std::iter::repeat(1usize).take(d.n_don))
            .chain(std::iter::repeat(2usize).take(d.n_hyd))
            .collect();
        // Reachable distinct targets per class, as ChromSpec counts them.
        let mut reachable = 0usize;
        for class in 0..3 {
            let genes = gene_class.iter().filter(|&&k| k == class).count();
            if genes == 0 {
                continue;
            }
            let targets = alpha[gene_class.iter().position(|&k| k == class).unwrap()] as usize;
            reachable += genes.min(targets);
        }
        if reachable < MIN_PAIRS {
            return Err(format!(
                "E_NO_FIT: {reachable} reachable distinct fitting targets, {MIN_PAIRS} required"
            ));
        }

        let mut niche_idx: Vec<usize> = d
            .acc_idx
            .iter()
            .copied()
            .chain(d.don_h.iter().map(|&[_, parent]| parent))
            .collect();
        niche_idx.sort_unstable();
        niche_idx.dedup();
        if niche_idx.len() < MIN_PAIRS {
            niche_idx = heavy.to_vec();
        }
        if niche_idx.is_empty() {
            return Err("niche atom set is empty".into());
        }
        let mut mut_genes: Vec<usize> = (0..d.n_tors).collect();
        mut_genes.extend(
            (0..alpha.len())
                .filter(|&g| alpha[g] > 0)
                .map(|g| d.n_tors + g),
        );
        if mut_genes.is_empty() {
            return Err("no mutable gene: the ligand is rigid and has no fitting targets".into());
        }
        Ok(Self {
            decode,
            scorer,
            niche_idx,
            mut_genes,
            alpha,
            gene_class,
        })
    }

    /// Diagnostic run with the same NumPy-derived PCG64 seed bytes as the original Rust engine.
    pub fn trace_run(&self, settings: &GaSettings, run_seed: [u8; 32]) -> ga::GaResult {
        let cw = cumulative_rank_weights(settings.pop, settings.sel_pressure);
        let config = settings.ga_config();
        let mut ga_problem = self.ga_problem();
        ga_problem.cw = &cw;
        ga::run(run_seed, &config, &ga_problem)
    }

    /// Diagnostic hook: decode and score one chromosome exactly like the GA evaluation, returning
    /// (score, rt, pairs used).
    pub fn trace_eval(&self, chrom: &[i64]) -> (f64, [[f64; 3]; 4], i64) {
        let d = &self.decode;
        let mut xyz = vec![[0.0; 3]; d.pose.xyz0.len()];
        let mut rt = [[0.0; 3]; 4];
        let (mut p, mut q, mut tors) = (Vec::new(), Vec::new(), Vec::new());
        let n = decode::decode(chrom, d, &mut xyz, &mut rt, &mut p, &mut q, &mut tors);
        let score = if n < 0 { f64::INFINITY } else { self.scorer.score_seq(&xyz) };
        (score, rt, n)
    }

    pub fn chromosome_length(&self) -> usize {
        self.decode.n_tors + self.alpha.len()
    }

    pub fn niche_atoms(&self) -> &[usize] {
        &self.niche_idx
    }

    fn ga_problem(&self) -> ga::GaProblem<'_> {
        ga::GaProblem {
            d: &self.decode,
            s: &self.scorer,
            niche_idx: &self.niche_idx,
            mut_genes: &self.mut_genes,
            alpha: &self.alpha,
            gene_class: &self.gene_class,
            cw: &[],
        }
    }
}

/// One polished candidate pose, in the caller's atom order, full precision.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub run: usize,
    /// Polished grid ChemPLP total; lower is better.
    pub score: f64,
    /// The same individual's score before the polish.
    pub ga_score: f64,
    pub coords: Vec<[f64; 3]>,
    pub rotvec: [f64; 3],
    pub trans: [f64; 3],
    pub tors: Vec<f64>,
    pub polish_evals: i64,
    pub hit_budget: bool,
}

/// Per-run counters, kept so a run that found nothing can be told apart from one that was never tried.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunStats {
    pub run: usize,
    pub status: i64,
    pub n_candidates: usize,
    pub n_evals: i64,
    pub n_invalid: i64,
    pub n_dup: i64,
    pub ga_best: f64,
    pub ga_seconds: f64,
    pub polish_seconds: f64,
}

/// Everything one case produced.
pub struct Outcome {
    pub candidates: Vec<Candidate>,
    pub runs: Vec<RunStats>,
    pub seconds: f64,
}

/// NumPy SeedSequence.spawn followed by generate_state(1), as used by the Numba motor A.
pub fn run_seeds(seed: u64, n_runs: usize) -> Vec<u32> {
    (0..n_runs)
        .map(|index| legacy_rng::child_seed(seed, index.try_into().expect("run index exceeds NumPy seed limit")))
        .collect()
}

/// NumPy SeedSequence child states for the original Rust KITE-GA PCG64 engine.
pub fn reference_run_seeds(seed: u64, runs: usize) -> Vec<[u8; 32]> {
    (0..runs)
        .map(|index| legacy_rng::reference_child_seed(seed, index.try_into().expect("run index exceeds NumPy seed limit")))
        .collect()
}

/// Linear ranking weights, cumulated: `w_r = (2 - s) + 2 (s - 1) (n - 1 - r) / (n - 1)`, best rank first.
pub fn cumulative_rank_weights(n: usize, s: f64) -> Vec<f64> {
    if n == 1 {
        return vec![1.0];
    }
    let mut out = Vec::with_capacity(n);
    let mut acc = 0.0;
    for r in 0..n {
        acc += (2.0 - s) + 2.0 * (s - 1.0) * (n - 1 - r) as f64 / (n - 1) as f64;
        out.push(acc);
    }
    out
}

/// Runs the independent GA runs of one case and polishes their candidates.
///
/// Fails loudly: a case where every run failed, or where no run produced a finite candidate, is an error,
/// never an empty pose list.
pub fn run(problem: &Problem, settings: &GaSettings, seed: u64) -> Result<Outcome, String> {
    settings.validate()?;
    let start = std::time::Instant::now();
    let cw = cumulative_rank_weights(settings.pop, settings.sel_pressure);
    let config = settings.ga_config();
    let seeds = reference_run_seeds(seed, settings.n_runs);
    let mut ga_problem = problem.ga_problem();
    ga_problem.cw = &cw;
    let n_keep = settings.n_keep;
    let polish_evals = settings.polish_evals;
    let one = |s: &[u8; 32]| runs::one_run(*s, &config, &ga_problem, n_keep, polish_evals);

    #[cfg(feature = "parallel")]
    let outs: Vec<runs::RunOut> = {
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(settings.threads.max(1))
            .build()
            .map_err(|e| format!("thread pool: {e}"))?;
        pool.install(|| seeds.par_iter().map(one).collect())
    };
    #[cfg(not(feature = "parallel"))]
    let outs: Vec<runs::RunOut> = seeds.iter().map(one).collect();

    let mut candidates = Vec::new();
    let mut stats = Vec::with_capacity(outs.len());
    for (run_index, out) in outs.into_iter().enumerate() {
        stats.push(RunStats {
            run: run_index,
            status: out.status,
            n_candidates: out.cands.len(),
            n_evals: out.n_evals,
            n_invalid: out.n_invalid,
            n_dup: out.n_dup,
            ga_best: out.ga_best,
            ga_seconds: out.ga_s,
            polish_seconds: out.polish_s,
        });
        for c in out.cands {
            candidates.push(Candidate {
                run: run_index,
                score: c.grid,
                ga_score: c.ga_grid,
                coords: c.xyz,
                rotvec: c.rotvec,
                trans: c.trans,
                tors: c.tors,
                polish_evals: c.polish_evals,
                hit_budget: c.hit_budget,
            });
        }
    }
    if stats.iter().all(|s| s.status != 0) {
        return Err(format!(
            "every one of the {} GA runs failed to seed a decodable population (E_NO_FIT)",
            stats.len()
        ));
    }
    if !candidates.iter().any(|c| c.score.is_finite()) {
        return Err(format!(
            "{} GA runs produced no candidate with a finite score",
            stats.len()
        ));
    }
    Ok(Outcome {
        candidates,
        runs: stats,
        seconds: start.elapsed().as_secs_f64(),
    })
}

/// Symmetry-corrected heavy-atom RMSD: `min over maps of sqrt(mean |a[q] - b[map[q]]|^2)`.
///
/// `a` and `b` are full poses in the caller's atom order, `heavy` picks the heavy atoms out of them, and
/// each map is a permutation of positions within `heavy`.
pub fn symmetry_rmsd(
    a: &[[f64; 3]],
    b: &[[f64; 3]],
    heavy: &[usize],
    maps: &[Vec<usize>],
) -> Result<f64, String> {
    if heavy.is_empty() {
        return Err("no heavy atoms to compare".into());
    }
    let mut best = f64::INFINITY;
    for map in maps {
        if map.len() != heavy.len() {
            return Err("symmetry map length does not match the heavy atom count".into());
        }
        let mut total = 0.0;
        for (q, &hq) in heavy.iter().enumerate() {
            let other = *heavy
                .get(map[q])
                .ok_or("symmetry map points outside the heavy atoms")?;
            for d in 0..3 {
                let e = a[hq][d] - b[other][d];
                total += e * e;
            }
        }
        let rmsd = (total / heavy.len() as f64).sqrt();
        if rmsd < best {
            best = rmsd;
        }
    }
    if !best.is_finite() {
        return Err("symmetry RMSD is not finite".into());
    }
    Ok(best)
}

/// The identity map, for a ligand whose automorphisms the caller has not computed.
pub fn identity_maps(heavy_count: usize) -> Vec<Vec<usize>> {
    vec![(0..heavy_count).collect()]
}

/// Greedy clustering, as `kitedock.dock.cluster_poses`: candidates in ascending score (ties by run, then by
/// order found), each kept only if it is at least `cluster_rmsd` from every pose already kept.
pub fn cluster(
    candidates: &[Candidate],
    heavy: &[usize],
    maps: &[Vec<usize>],
    settings: &GaSettings,
) -> Result<Vec<Pose>, String> {
    let mut order: Vec<usize> = (0..candidates.len())
        .filter(|&i| candidates[i].score.is_finite())
        .collect();
    order.sort_by(|&a, &b| {
        candidates[a]
            .score
            .total_cmp(&candidates[b].score)
            .then(candidates[a].run.cmp(&candidates[b].run))
            .then(a.cmp(&b))
    });
    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        let far_enough = kept.iter().try_fold(true, |ok, &j| {
            let rmsd = symmetry_rmsd(&candidates[i].coords, &candidates[j].coords, heavy, maps)?;
            Ok::<bool, String>(ok && rmsd >= settings.cluster_rmsd)
        })?;
        if far_enough {
            kept.push(i);
            if kept.len() == settings.max_poses {
                break;
            }
        }
    }
    if kept.is_empty() {
        return Err("clustering kept no pose".into());
    }
    Ok(kept
        .into_iter()
        .map(|i| Pose {
            coordinates: candidates[i].coords.clone(),
            native_score: candidates[i].score,
        })
        .collect())
}

/// Telemetry and freshly generated poses from [`search_files`].
#[derive(Clone, Debug)]
pub struct SearchReport {
    pub poses: Vec<Pose>,
    pub candidate_count: usize,
    pub n_runs: usize,
    pub n_ops: usize,
    pub polish_evals: i64,
    pub threads: usize,
    pub n_torsions: usize,
    pub grid_seconds: f64,
    pub ga_seconds: f64,
    pub elapsed_seconds: f64,
}

/// Parses a `box.json` file into [`prepare::case::BoxSpec`] (supports `"center_A"`/`"center"`,
/// `"size_A"`/`"size"`, nested `"box"` object, or scalar `"center_x/y/z"` + `"size_x/y/z"`).
pub fn parse_box_json(text: &str) -> Result<prepare::case::BoxSpec, String> {
    fn extract_array3(s: &str, keys: &[&str]) -> Option<[f64; 3]> {
        for key in keys {
            let pat = format!("\"{key}\"");
            let mut search_from = 0usize;
            while let Some(rel) = s[search_from..].find(&pat) {
                let pos = search_from + rel + pat.len();
                let rest = s[pos..].trim_start();
                if let Some(after_colon) = rest.strip_prefix(':') {
                    let after_colon = after_colon.trim_start();
                    if let Some(inner_start) = after_colon.strip_prefix('[') {
                        if let Some(close) = inner_start.find(']') {
                            let nums: Result<Vec<f64>, _> = inner_start[..close]
                                .split(',')
                                .map(|tok| tok.trim().parse::<f64>())
                                .collect();
                            if let Ok(v) = nums {
                                if v.len() == 3 && v.iter().all(|x| x.is_finite()) {
                                    return Some([v[0], v[1], v[2]]);
                                }
                            }
                        }
                    }
                }
                search_from = pos;
            }
        }
        None
    }

    fn extract_scalar(s: &str, key: &str) -> Option<f64> {
        let pat = format!("\"{key}\"");
        let pos = s.find(&pat)? + pat.len();
        let after = s[pos..].trim_start().strip_prefix(':')?.trim_start();
        let end = after
            .find(|c: char| !(c.is_ascii_digit() || matches!(c, '+' | '-' | '.' | 'e' | 'E')))
            .unwrap_or(after.len());
        after[..end].parse::<f64>().ok().filter(|v| v.is_finite())
    }

    let center = extract_array3(text, &["center_A", "center"]).or_else(|| {
        Some([
            extract_scalar(text, "center_x")?,
            extract_scalar(text, "center_y")?,
            extract_scalar(text, "center_z")?,
        ])
    }).ok_or_else(|| "box JSON missing center_A / center / center_x,y,z".to_string())?;

    let size = extract_array3(text, &["size_A", "size"]).or_else(|| {
        Some([
            extract_scalar(text, "size_x")?,
            extract_scalar(text, "size_y")?,
            extract_scalar(text, "size_z")?,
        ])
    }).ok_or_else(|| "box JSON missing size_A / size / size_x,y,z".to_string())?;

    if size.iter().any(|&x| x <= 0.0) {
        return Err("box JSON sizes must be strictly positive".into());
    }
    Ok(prepare::case::BoxSpec { center, size })
}

/// Resolves worker thread count from `APEX_GA_THREADS`, `RAYON_NUM_THREADS`, or `fallback`.
pub fn resolve_worker_threads(fallback: usize) -> usize {
    for var in ["APEX_GA_THREADS", "RAYON_NUM_THREADS"] {
        if let Ok(val) = std::env::var(var) {
            if let Ok(n) = val.trim().parse::<usize>() {
                if n >= 1 {
                    return n;
                }
            }
        }
    }
    fallback.max(1)
}

/// End-to-end pure-Rust KITE-GA search from raw `.pdb` receptor, `.sdf` V2000 ligand, and `box.json`.
///
/// Returned [`Pose`] coordinates contain the exact `0..n_input` atoms in the caller's original SDF atom order
/// (explicit hydrogens added internally for ChemPLP typing on heavy-atom SDFs are stripped from the output).
pub fn search_files(
    receptor: &std::path::Path,
    ligand: &std::path::Path,
    box_json: &std::path::Path,
    seed: u64,
    settings: &GaSettings,
) -> Result<SearchReport, String> {
    let t0 = std::time::Instant::now();
    let rec_text = std::fs::read_to_string(receptor)
        .map_err(|e| format!("failed to read receptor {}: {e}", receptor.display()))?;
    let lig_text = std::fs::read_to_string(ligand)
        .map_err(|e| format!("failed to read ligand {}: {e}", ligand.display()))?;
    let box_text = std::fs::read_to_string(box_json)
        .map_err(|e| format!("failed to read box {}: {e}", box_json.display()))?;
    let bx = parse_box_json(&box_text)?;
    let prepared = prepare::case::prepare_case(&rec_text, &lig_text, &bx, &prepare::case::PrepOptions::default())?;
    let outcome = run(&prepared.problem, settings, seed)?;
    let heavy = prepared.ligand.topology.heavy();
    let maps = identity_maps(heavy.len());
    let mut poses = cluster(&outcome.candidates, heavy, &maps, settings)?;
    let n_input = prepared.ligand.n_input;
    for p in &mut poses {
        if p.coordinates.len() < n_input {
            return Err(format!(
                "KITE-GA candidate atom count {} smaller than input SDF atom count {}",
                p.coordinates.len(),
                n_input
            ));
        }
        p.coordinates.truncate(n_input);
    }
    Ok(SearchReport {
        poses,
        candidate_count: outcome.candidates.len(),
        n_runs: settings.n_runs,
        n_ops: settings.n_ops,
        polish_evals: settings.polish_evals,
        threads: settings.threads,
        n_torsions: prepared.stats.n_torsions,
        grid_seconds: prepared.stats.grid_seconds,
        ga_seconds: outcome.seconds,
        elapsed_seconds: t0.elapsed().as_secs_f64(),
    })
}

/// Verify that the external MMFF94 data can be loaded before starting a search.
#[cfg(feature = "mmff94")]
pub fn validate_mmff94_data() -> Result<(), String> {
    mmff_params::load_tables().map(|_| ())
}

/// End-to-end pure-Rust KITE-GA search with MMFF94 ligand torsion potentials, exact final grid-free PLP
/// candidate rescoring before clustering, and caller-supplied heavy-atom symmetry maps.
///
/// * When `archived_pdbqt` is `true`, `receptor` is parsed via validated archived PDBQT preparation
///   ([`prepare::case::prepare_case_mmff94`]).
/// * When `archived_pdbqt` is `false`, `receptor` is parsed as a raw `.pdb` with standard product PDB
///   normalization (`keep_waters = false`, [`prepare::case::prepare_case_raw_mmff94`]).
/// * Never silently falls back to Tripos: if compiled without `feature = "mmff94"`, returns `Err`.
pub fn search_mmff94_files(
    receptor: &std::path::Path,
    ligand: &std::path::Path,
    box_json: &std::path::Path,
    seed: u64,
    settings: &GaSettings,
    archived_pdbqt: bool,
    symmetry_maps: &[Vec<usize>],
) -> Result<SearchReport, String> {
    #[cfg(not(feature = "mmff94"))]
    {
        let _ = (receptor, ligand, box_json, seed, settings, archived_pdbqt, symmetry_maps);
        Err("apex_ga was built without feature `mmff94`; refusing to fall back to Tripos".into())
    }

    #[cfg(feature = "mmff94")]
    {
        if symmetry_maps.is_empty() {
            return Err("symmetry_maps must contain at least one heavy-atom permutation".into());
        }
        let t0 = std::time::Instant::now();
        let rec_text = std::fs::read_to_string(receptor)
            .map_err(|e| format!("failed to read receptor {}: {e}", receptor.display()))?;
        let lig_text = std::fs::read_to_string(ligand)
            .map_err(|e| format!("failed to read ligand {}: {e}", ligand.display()))?;
        let box_text = std::fs::read_to_string(box_json)
            .map_err(|e| format!("failed to read box {}: {e}", box_json.display()))?;
        let bx = parse_box_json(&box_text)?;

        let prepared = if archived_pdbqt {
            prepare::case::prepare_case_mmff94(&rec_text, &lig_text, &bx)?
        } else {
            prepare::case::prepare_case_raw_mmff94(
                &rec_text,
                &lig_text,
                &bx,
                &prepare::case::PrepOptions::default(),
            )?
        };

        search_prepared_mmff94(&prepared, seed, settings, symmetry_maps, t0)
    }
}

/// Run the original GA search using the archived receptor and ligand torsion tree.
#[cfg(feature = "mmff94")]
pub fn search_archived_mmff94(
    receptor_pdbqt: &str,
    ligand_sdf: &str,
    ligand_pdbqt: &str,
    bounds: &prepare::case::BoxSpec,
    seed: u64,
    settings: &GaSettings,
    symmetry_maps: &[Vec<usize>],
) -> Result<SearchReport, String> {
    if symmetry_maps.is_empty() {
        return Err("symmetry_maps must contain at least one heavy-atom permutation".into());
    }
    let started = std::time::Instant::now();
    let prepared = prepare::case::prepare_case_archived_mmff94(
        receptor_pdbqt,
        ligand_sdf,
        ligand_pdbqt,
        bounds,
    )?;
    search_prepared_mmff94(&prepared, seed, settings, symmetry_maps, started)
}

#[cfg(feature = "mmff94")]
fn search_prepared_mmff94(
    prepared: &prepare::case::PreparedCase,
    seed: u64,
    settings: &GaSettings,
    symmetry_maps: &[Vec<usize>],
    t0: std::time::Instant,
) -> Result<SearchReport, String> {
    let protein: Vec<([f64; 3], i8)> = prepared
        .receptor
        .xyz
        .iter()
        .copied()
        .zip(prepared.receptor.ptype.iter().copied())
        .filter(|&(_, class)| class >= 0)
        .collect();

    let mut outcome = run(&prepared.problem, settings, seed)?;
    let scorer = &prepared.problem.scorer;
    for candidate in &mut outcome.candidates {
        let mut terms = scorer.terms(&candidate.coords);
        terms[0] = prepare::grid::exact_plp(
            &candidate.coords,
            &scorer.heavy,
            &scorer.cls,
            &protein,
            scorer.cov_lo,
            scorer.cov_hi,
        );
        candidate.score = terms.iter().copied().fold(0.0, |sum, term| sum + term);
    }

    let n_input = prepared.ligand.n_input;
    let heavy = &scorer.heavy;
    let projected_storage: Vec<Vec<usize>>;
    let heavy_maps: &[Vec<usize>] = if symmetry_maps.iter().all(|m| m.len() == heavy.len()) {
        symmetry_maps
    } else if n_input > heavy.len() && symmetry_maps.iter().all(|m| m.len() == n_input) {
        let mut unique: Vec<Vec<usize>> = Vec::with_capacity(symmetry_maps.len());
        for m in symmetry_maps {
            let mut proj = Vec::with_capacity(heavy.len());
            for &ha in heavy {
                let target = *m
                    .get(ha)
                    .ok_or_else(|| "symmetry map index out of input atom bounds".to_string())?;
                let pos = heavy
                    .binary_search(&target)
                    .map_err(|_| "symmetry map maps heavy atom to non-heavy atom".to_string())?;
                proj.push(pos);
            }
            if !unique.contains(&proj) {
                unique.push(proj);
            }
        }
        projected_storage = unique;
        &projected_storage
    } else {
        symmetry_maps
    };

    let mut poses = cluster(&outcome.candidates, heavy, heavy_maps, settings)?;
    for p in &mut poses {
        if p.coordinates.len() < n_input {
            return Err(format!(
                "KITE-GA candidate atom count {} smaller than input SDF atom count {}",
                p.coordinates.len(),
                n_input
            ));
        }
        p.coordinates.truncate(n_input);
    }

    Ok(SearchReport {
        poses,
        candidate_count: outcome.candidates.len(),
        n_runs: settings.n_runs,
        n_ops: settings.n_ops,
        polish_evals: settings.polish_evals,
        threads: settings.threads,
        n_torsions: prepared.stats.n_torsions,
        grid_seconds: prepared.stats.grid_seconds,
        ga_seconds: outcome.seconds,
        elapsed_seconds: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_weights_follow_linear_ranking() {
        let cw = cumulative_rank_weights(4, 1.1);
        // Raw weights: 1.1, 1.0333..., 0.9666..., 0.9; they sum to n.
        assert!((cw[3] - 4.0).abs() < 1e-12);
        assert!((cw[0] - 1.1).abs() < 1e-12);
        for pair in cw.windows(2) {
            assert!(pair[1] > pair[0], "cumulative weights must increase");
        }
        assert_eq!(cumulative_rank_weights(1, 1.1), vec![1.0]);
    }

    #[test]
    fn seeds_are_deterministic_and_distinct() {
        let a = run_seeds(20_261_119, 20);
        assert_eq!(a, run_seeds(20_261_119, 20));
        assert_ne!(a[0], a[1]);
        assert_ne!(a, run_seeds(20_261_120, 20));
        assert_eq!(a.len(), 20);
        // The first n seeds of a longer request are the same seeds.
        assert_eq!(a[..5], run_seeds(20_261_119, 5)[..]);
    }

    #[test]
    fn dev10_seeds_match_numpy_seed_sequence() {
        assert_eq!(
            run_seeds(20_261_201, 10),
            [1260926274, 4160066401, 3518846384, 1039629802, 2447285369,
             4238089366, 2122289600, 1724807437, 859945133, 820128927]
        );
    }

    #[test]
    fn settings_reject_operator_probabilities_that_do_not_sum_to_one() {
        let mut s = GaSettings::default();
        s.validate().unwrap();
        s.p_migr = 0.2;
        assert!(s.validate().unwrap_err().contains("sum to 1"));
    }

    #[test]
    fn symmetry_rmsd_uses_the_best_map() {
        // Two atoms swapped: the identity map sees a big deviation, the swap map sees none.
        let a = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let b = vec![[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let heavy = [0usize, 1];
        let identity = identity_maps(2);
        assert!((symmetry_rmsd(&a, &b, &heavy, &identity).unwrap() - 2.0).abs() < 1e-12);
        let both = vec![vec![0, 1], vec![1, 0]];
        assert!(symmetry_rmsd(&a, &b, &heavy, &both).unwrap() < 1e-12);
        let bad = vec![vec![0, 1, 2]];
        assert!(symmetry_rmsd(&a, &b, &heavy, &bad)
            .unwrap_err()
            .contains("does not match"));
    }

    fn candidate(run: usize, score: f64, x: f64) -> Candidate {
        Candidate {
            run,
            score,
            ga_score: score,
            coords: vec![[x, 0.0, 0.0], [x + 1.5, 0.0, 0.0]],
            rotvec: [0.0; 3],
            trans: [0.0; 3],
            tors: Vec::new(),
            polish_evals: 1,
            hit_budget: false,
        }
    }

    #[test]
    fn clustering_keeps_the_best_of_each_neighbourhood_and_caps_the_count() {
        let heavy = [0usize, 1];
        let maps = identity_maps(2);
        let settings = GaSettings {
            cluster_rmsd: 1.0,
            max_poses: 2,
            ..GaSettings::default()
        };
        let cands = vec![
            candidate(1, -5.0, 0.0),
            candidate(0, -9.0, 0.2),  // best, wins its neighbourhood
            candidate(0, -7.0, 5.0),  // far away, kept
            candidate(0, -6.0, 50.0), // would be third: cut by max_poses
            candidate(0, f64::NAN, 9.0),
        ];
        let poses = cluster(&cands, &heavy, &maps, &settings).unwrap();
        assert_eq!(poses.len(), 2);
        assert!((poses[0].native_score - -9.0).abs() < 1e-6);
        assert!((poses[1].native_score - -7.0).abs() < 1e-6);
        assert_eq!(poses[0].coordinates[0], [0.2f64, 0.0, 0.0]);

        let only_nan = vec![candidate(0, f64::NAN, 0.0)];
        assert!(cluster(&only_nan, &heavy, &maps, &settings)
            .unwrap_err()
            .contains("no pose"));
    }
}
