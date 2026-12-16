#![allow(non_snake_case)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use kite3::engine::{DockingResult, EnsembleMode, KITE3Engine, NativeTraceJobMeta, SelectorMode};
use kite3::io::{
    compute_adaptive_pocket_cutoff, compute_adaptive_pocket_radius,
    compute_strict_symmetry_rmsd_checked,
    compute_symmetry_rmsd, load_box_json, load_crystal_from_sdf, load_ligand_from_sdf,
    load_receptor_pocket_from_pdb, write_complex_to_pdb, write_poses_to_sdf_with_affinity,
};
use kite3::manifold::{dot3, sub3};
use kite3::native_s03_parity_and_validator::{
    sha256_bytes_hex, sha256_file_hex, FrozenS03PilotConfig,
};
use kite3::optimizer::OptimizerConfig;
use kite3::scoring::{
    CandidatePoolReranker, PhysicalAffinityPrediction, PoolRerankerWeights, PoseRerankFeatures,
    ScoringWeights,
};
use kite3::seeder::DeterministicRng;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkCaseRecord {
    pub pdb_id: String,
    pub num_lig_atoms: usize,
    pub num_torsions: usize,
    pub num_rec_pocket_atoms: usize,
    pub top1_score_kcal: f64,
    pub top1_rerank_score: f64,
    pub affinity_dg_kcal: f64,
    pub predicted_pkd: f64,
    pub congeneric_rank_dg_kcal: f64,
    pub vina_damped_dg_kcal: f64,
    pub s_basin_shannon: f64,
    pub affinity_prediction: PhysicalAffinityPrediction,
    pub top1_rmsd_A: f64,
    pub strict_top1_rmsd_A: Option<f64>,
    pub strict_top1_status: String,
    pub best_top5_rmsd_A: f64,
    pub best_top10_rmsd_A: f64,
    pub posebusters_valid: bool,
    pub max_bond_dev_A: f64,
    pub chirality_ok: bool,
    pub min_inter_dist_A: f64,
    pub min_rel_intra_vdw: f64,
    pub min_rel_inter_vdw: f64,
    pub elapsed_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSummary {
    pub engine: String,
    pub ensemble_mode: String,
    pub num_cases: usize,
    pub walkers: usize,
    pub steps_per_cycle: usize,
    pub bpmc_cycles: usize,
    pub top1_success_rate_2A: f64,
    pub strict_top1_success_rate_2A: f64,
    pub top5_success_rate_2A: f64,
    pub top10_success_rate_2A: f64,
    pub posebusters_valid_rate: f64,
    pub mean_top1_rmsd_A: f64,
    pub median_top1_rmsd_A: f64,
    pub mean_best_top5_rmsd_A: f64,
    pub mean_best_top10_rmsd_A: f64,
    pub mean_affinity_dg_kcal: f64,
    pub mean_predicted_pkd: f64,
    pub mean_elapsed_sec: f64,
    pub per_case_results: Vec<BenchmarkCaseRecord>,
}

fn print_usage() {
    eprintln!(
        "KITE3 v1.1.0 Native Rust Molecular Docking Engine (Dual-Head Affinity + Full-Shell PoseBusters Gate + TOR_MINUS3 Default)\n\
         \n\
         USAGE:\n\
           1) Single-complex docking:\n\
              kite3 --receptor <receptor.pdb|pdbqt> --ligand <query.sdf> --box <box.json> \\\n\
                    [--out <poses.sdf>] [--out-complex <complex.pdb>] [--crystal <kristal_ligand.sdf>] \\\n\
                    [--json <result.json>] [--ensemble-mode <fast|strategy-b>] \\\n\
                    [--selector-mode <tor_prior_alpha_minus3_trace|r8_tor_minus3_eclipsed_brake_trace|baseline_b0_trace|b0_strategy_b_trace|s03_native_trace>] \\\n\
                    [--tor-prior-alpha <-3.0|0.0>] [--eclipsed-rotor-beta <0.0|6.0>] [--eclipsed-rotor-tau <1.0>] [--s03-beta <0.0|0.35>] \\\n\
                    [--walkers <192>] [--steps <50>] [--cycles <3>]\n\
         \n\
           2) Dev benchmark evaluation:\n\
              kite3 benchmark [--num-cases <62>] [--data-dir <path>] [--splits-file <path>] \\\n\
                              [--out <summary.json>] [--save-poses-dir <dir>] [--box-jitter <0.0>] \\\n\
                              [--ensemble-mode <fast|strategy-b>] [--selector-mode <tor_prior_alpha_minus3_trace|r8_tor_minus3_eclipsed_brake_trace|baseline_b0_trace>] \\\n\
                              [--tor-prior-alpha <-3.0|0.0>] [--eclipsed-rotor-beta <0.0|6.0>] [--eclipsed-rotor-tau <1.0>] [--scramble-input] \\\n\
                              [--walkers <192>] [--steps <50>] [--cycles <3>]\n\
         \n\
           3) Full-scale prepared_pb1 Pairwise RankNet weight calibration:\n\
              kite3 calibrate [--num-cases <124>] [--data-dir <path>] [--splits-file <path>] \\\n\
                              [--out <src/calibrated_weights.json>] [--walkers <192>] [--steps <50>] [--cycles <3>]\n"
    );
}

fn resolve_default_path(candidates: &[&str]) -> PathBuf {
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(candidates[0])
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn parse_selector_mode_cli(s: &str) -> Result<SelectorMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "baseline_b0_trace" | "baseline-b0-trace" | "b0_trace" | "baseline_b0" => {
            Ok(SelectorMode::B0StrategyBTrace)
        }
        _ => SelectorMode::from_cli_str(s),
    }
}

fn run_benchmark(args: &[String]) -> Result<(), String> {
    let mut num_cases = 62usize;
    let mut walkers = 192usize;
    let mut steps = 50usize;
    let mut cycles = 3usize;
    let mut data_dir = resolve_default_path(&[
        "../KITE2/data/prepared_pb1/cases",
        "KITE2/data/prepared_pb1/cases",
    ]);
    let mut splits_file = resolve_default_path(&[
        "../KITE2/data/splits_kite/motorB/val_ids.txt",
        "KITE2/data/splits_kite/motorB/val_ids.txt",
    ]);
    let mut out_json: Option<PathBuf> = None;
    let mut save_poses_dir: Option<PathBuf> = None;
    let mut scramble_input = false;
    let mut box_jitter = 0.0_f64;
    let mut ensemble_mode = EnsembleMode::Fast;
    let mut selector_mode = SelectorMode::TorPriorAlphaMinus3Trace;
    let mut explicit_selector_mode = false;
    let mut s03_beta_override: Option<f64> = None;
    let mut tor_prior_alpha_override: Option<f64> = None;
    let mut eclipsed_rotor_beta_override: Option<f64> = None;
    let mut eclipsed_rotor_tau_override: Option<f64> = None;
    let mut cli_seed = 2026u64;
    let mut ablation_mode = 0u8;
    let mut enable_reranker = true;
    let mut enable_c1_late_union = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--num-cases" => {
                i += 1;
                num_cases = args
                    .get(i)
                    .ok_or("Missing value for --num-cases")?
                    .parse()
                    .map_err(|_| "Invalid --num-cases")?;
            }
            "--walkers" => {
                i += 1;
                walkers = args
                    .get(i)
                    .ok_or("Missing value for --walkers")?
                    .parse()
                    .map_err(|_| "Invalid --walkers")?;
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("Missing value for --steps")?
                    .parse()
                    .map_err(|_| "Invalid --steps")?;
            }
            "--cycles" => {
                i += 1;
                cycles = args
                    .get(i)
                    .ok_or("Missing value for --cycles")?
                    .parse()
                    .map_err(|_| "Invalid --cycles")?;
            }
            "--data-dir" => {
                i += 1;
                data_dir = PathBuf::from(args.get(i).ok_or("Missing value for --data-dir")?);
            }
            "--splits-file" => {
                i += 1;
                splits_file = PathBuf::from(args.get(i).ok_or("Missing value for --splits-file")?);
            }
            "--out" => {
                i += 1;
                out_json = Some(PathBuf::from(args.get(i).ok_or("Missing value for --out")?));
            }
            "--save-poses-dir" => {
                i += 1;
                save_poses_dir = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --save-poses-dir")?,
                ));
            }
            "--scramble-input" => {
                scramble_input = true;
            }
            "--box-jitter" => {
                i += 1;
                box_jitter = args
                    .get(i)
                    .ok_or("Missing value for --box-jitter")?
                    .parse()
                    .map_err(|_| "Invalid --box-jitter")?;
            }
            "--ensemble-mode" | "--mode" => {
                i += 1;
                let m_str = args.get(i).ok_or("Missing value for --ensemble-mode")?;
                ensemble_mode = EnsembleMode::from_cli_str(m_str)?;
            }
            "--selector-mode" | "--selector-arm" => {
                i += 1;
                let s_str = args.get(i).ok_or("Missing value for --selector-mode")?;
                explicit_selector_mode = true;
                selector_mode = parse_selector_mode_cli(s_str)?;
            }
            "--s03-beta" => {
                i += 1;
                s03_beta_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --s03-beta")?
                        .parse()
                        .map_err(|_| "Invalid --s03-beta")?,
                );
            }
            "--tor-prior-alpha" => {
                i += 1;
                tor_prior_alpha_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --tor-prior-alpha")?
                        .parse()
                        .map_err(|_| "Invalid --tor-prior-alpha")?,
                );
            }
            "--eclipsed-rotor-beta" => {
                i += 1;
                eclipsed_rotor_beta_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --eclipsed-rotor-beta")?
                        .parse()
                        .map_err(|_| "Invalid --eclipsed-rotor-beta")?,
                );
            }
            "--eclipsed-rotor-tau" => {
                i += 1;
                eclipsed_rotor_tau_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --eclipsed-rotor-tau")?
                        .parse()
                        .map_err(|_| "Invalid --eclipsed-rotor-tau")?,
                );
            }
            "--seed" => {
                i += 1;
                cli_seed = args
                    .get(i)
                    .ok_or("Missing value for --seed")?
                    .parse()
                    .map_err(|_| "Invalid --seed")?;
            }
            "--ablation" => {
                i += 1;
                let a_str = args.get(i).ok_or("Missing value for --ablation")?;
                ablation_mode = kite3::seeder::parse_ablation_str(a_str)?;
            }
            "--no-reranker" => {
                enable_reranker = false;
                ablation_mode = 2;
            }
            "--disable-c1-late-union" => {
                enable_c1_late_union = false;
            }
            "--enable-c1-late-union" => {
                enable_c1_late_union = true;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => {
                return Err(format!("Unknown benchmark argument: {}", other));
            }
        }
        i += 1;
    }

    let split_text = fs::read_to_string(&splits_file)
        .map_err(|e| format!("Failed to read splits file {:?}: {}", splits_file, e))?;
    let dev_ids: Vec<String> = split_text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .filter(|pid| {
            let mut d = data_dir.join(pid);
            if !d.exists() && data_dir.join("inputs").join(pid).exists() {
                d = data_dir.join("inputs").join(pid);
            } else if !d.exists() && data_dir.join("cases").join(pid).exists() {
                d = data_dir.join("cases").join(pid);
            }
            d.join("docking_girdileri/box.json").exists()
                || d.join("result.json").exists()
                || d.join("box.json").exists()
        })
        .take(num_cases)
        .collect();

    if !explicit_selector_mode {
        if tor_prior_alpha_override.map_or(false, |a| a.abs() <= 1e-12)
            && s03_beta_override.unwrap_or(0.0).abs() <= 1e-12
            && eclipsed_rotor_beta_override.unwrap_or(0.0).abs() <= 1e-12
        {
            selector_mode = SelectorMode::B0StrategyBTrace;
        } else if s03_beta_override.map_or(false, |b| b.abs() > 1e-12) {
            selector_mode = SelectorMode::S03NativeTrace;
        } else if eclipsed_rotor_beta_override.map_or(false, |b| b.abs() > 1e-12) {
            selector_mode = SelectorMode::R8TorMinus3EclipsedBrakeTrace;
        }
    }
    let mut s03_cfg = FrozenS03PilotConfig::default();
    if selector_mode == SelectorMode::B0StrategyBTrace {
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = 0.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 0.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;
    } else if selector_mode == SelectorMode::TorPriorAlphaMinus3Trace {
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = -3.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 0.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;
    } else if selector_mode == SelectorMode::R8TorMinus3EclipsedBrakeTrace {
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = -3.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 6.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;
    }
    if let Some(v) = s03_beta_override {
        s03_cfg.beta_score_units = v;
    }
    if let Some(v) = tor_prior_alpha_override {
        s03_cfg.tor_prior_alpha_score_units = v;
    }
    if let Some(v) = eclipsed_rotor_beta_override {
        s03_cfg.eclipsed_rotor_beta_score_units = v;
    }
    if let Some(v) = eclipsed_rotor_tau_override {
        s03_cfg.eclipsed_rotor_tau_unit = v;
    }
    if !s03_cfg.beta_score_units.is_finite()
        || !s03_cfg.tor_prior_alpha_score_units.is_finite()
        || !s03_cfg.eclipsed_rotor_beta_score_units.is_finite()
        || !s03_cfg.eclipsed_rotor_tau_unit.is_finite()
    {
        return Err("NonFiniteSelectorConfigParameterRejectedFailClosed".to_string());
    }

    let mut opt_cfg = OptimizerConfig::default();
    opt_cfg.num_walkers = walkers;
    opt_cfg.adadelta_steps = steps;
    opt_cfg.bpmc_cycles = cycles;
    opt_cfg.lbfgs_top_k = 16;

    kite3::seeder::set_cli_seed(cli_seed);
    kite3::track2::seeder::set_cli_seed(cli_seed);
    kite3::seeder::set_ablation_mode(ablation_mode);
    let engine = KITE3Engine::new(None, Some(opt_cfg), None, enable_reranker && ablation_mode != 2, true, false)
        .with_c1_late_union(enable_c1_late_union)
        .with_ensemble_mode(ensemble_mode)
        .with_selector_mode(selector_mode, s03_cfg, NativeTraceJobMeta::default());
    if let Some(ref pdir) = save_poses_dir {
        let _ = fs::create_dir_all(pdir);
    }

    println!("==========================================================================");
    println!(
        "KITE3 v1.1.0 (Native Rust) Benchmark ({} complexes | Walkers={} | Mode={})",
        dev_ids.len(),
        walkers,
        ensemble_mode.as_str()
    );
    println!("==========================================================================");

    let mut cases = Vec::with_capacity(dev_ids.len());
    let mut raw_top1_ok_cnt = 0usize;
    let mut raw_strict_top1_ok_cnt = 0usize;
    let mut raw_top5_ok_cnt = 0usize;
    let mut raw_top10_ok_cnt = 0usize;
    let mut sum_raw_top1 = 0.0_f64;
    let mut sum_raw_best5 = 0.0_f64;
    let mut sum_raw_best10 = 0.0_f64;
    let mut raw_top1_list = Vec::with_capacity(dev_ids.len());

    let mut jitter_rng = DeterministicRng::new(202607);
    for (idx, pdb_id) in dev_ids.iter().enumerate() {
        let mut case_dir = data_dir.join(pdb_id);
        if !case_dir.exists() && data_dir.join("inputs").join(pdb_id).exists() {
            case_dir = data_dir.join("inputs").join(pdb_id);
        } else if !case_dir.exists() && data_dir.join("cases").join(pdb_id).exists() {
            case_dir = data_dir.join("cases").join(pdb_id);
        }
        let rec_pdb = if case_dir.join("receptor.pdbqt").exists() {
            case_dir.join("receptor.pdbqt")
        } else if case_dir.join("reseptor_hazirlanmis.pdb").exists() {
            case_dir.join("reseptor_hazirlanmis.pdb")
        } else if case_dir.join("receptor.pdb").exists() {
            case_dir.join("receptor.pdb")
        } else {
            case_dir.join("docking_girdileri/receptor.pdb")
        };
        let query_sdf = if case_dir.join("query.sdf").exists() {
            case_dir.join("query.sdf")
        } else if case_dir.join("docking_girdileri/query.sdf").exists() {
            case_dir.join("docking_girdileri/query.sdf")
        } else {
            case_dir.join("sorgu_ligand.sdf")
        };
        let box_json = if case_dir.join("result.json").exists() {
            case_dir.join("result.json")
        } else if case_dir.join("box.json").exists() {
            case_dir.join("box.json")
        } else {
            case_dir.join("docking_girdileri/box.json")
        };
        let crystal_sdf = if case_dir.join("reference_ligand.sdf").exists() {
            case_dir.join("reference_ligand.sdf")
        } else if case_dir.join("kristal_ligand.sdf").exists() {
            case_dir.join("kristal_ligand.sdf")
        } else {
            case_dir.join("referans_cevap/kristal_ligand.sdf")
        };

        let (res, query_lig): (DockingResult, kite3::io::MoleculeTopology) =
            if scramble_input || box_jitter > 0.0 {
                let t_start = Instant::now();
                let box_spec = load_box_json(&box_json)?;
                let mut pocket_center = box_spec.center;
                if box_jitter > 0.0 {
                    let mut u = [
                        jitter_rng.randn(),
                        jitter_rng.randn(),
                        jitter_rng.randn(),
                    ];
                    let nm = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt().max(1e-8);
                    let r_j = box_jitter * (0.65 + 0.35 * jitter_rng.next_f64());
                    u = [u[0] / nm * r_j, u[1] / nm * r_j, u[2] / nm * r_j];
                    pocket_center = [
                        pocket_center[0] + u[0],
                        pocket_center[1] + u[1],
                        pocket_center[2] + u[2],
                    ];
                }
                let box_size = box_spec.size;
                let raw_pocket_radius = 0.5 * box_size[0].max(box_size[1]).max(box_size[2]);
                let base_cutoff = 12.0 + box_jitter;
                let mut rec_topo =
                    load_receptor_pocket_from_pdb(&rec_pdb, &pocket_center, base_cutoff, true)?;
                let mut lig_topo = load_ligand_from_sdf(&query_sdf)?;
                if scramble_input {
                    lig_topo.canonicalize_conformation_and_frame();
                }
                let has_catalytic_metal = rec_topo.has_catalytic_metal_near(&pocket_center, 10.0);
                let effective_radius = if !has_catalytic_metal {
                    let adaptive_cutoff = compute_adaptive_pocket_cutoff(
                        &box_size,
                        base_cutoff,
                        Some(&lig_topo),
                    );
                    if adaptive_cutoff > base_cutoff + 1e-4 {
                        rec_topo = load_receptor_pocket_from_pdb(
                            &rec_pdb,
                            &pocket_center,
                            adaptive_cutoff,
                            true,
                        )?;
                    }
                    compute_adaptive_pocket_radius(raw_pocket_radius, Some(&lig_topo))
                } else {
                    if lig_topo.num_atoms() >= 40 && base_cutoff < 12.05 {
                        rec_topo = load_receptor_pocket_from_pdb(
                            &rec_pdb,
                            &pocket_center,
                            12.05,
                            true,
                        )?;
                    }
                    raw_pocket_radius.min(9.5)
                };
                let mut r = engine.dock(&rec_topo, &lig_topo, pocket_center, effective_radius);
                r.elapsed_seconds = t_start.elapsed().as_secs_f64();
                (r, lig_topo)
            } else {
                let (r, _rec_topo, ql) =
                    engine.dock_from_files(&rec_pdb, &query_sdf, &box_json, 12.0)?;
                (r, ql)
            };
        if let Some(ref pdir) = save_poses_dir {
            let out_sdf = pdir.join(format!("{}_top1.sdf", pdb_id));
            let rr_slice = if !res.rerank_scores.is_empty() {
                Some(&res.rerank_scores[..1])
            } else {
                None
            };
            let aff_slice = if !res.pose_affinity_dg_kcal.is_empty() {
                Some(&res.pose_affinity_dg_kcal[..1])
            } else {
                None
            };
            let cong_slice = if !res.pose_congeneric_dg_kcal.is_empty() {
                Some(&res.pose_congeneric_dg_kcal[..1])
            } else {
                None
            };
            write_poses_to_sdf_with_affinity(
                &out_sdf,
                &query_lig,
                &res.poses[..1],
                &res.energies[..1],
                rr_slice,
                aff_slice,
                cong_slice,
            )?;
        }
        let crys_topo = load_crystal_from_sdf(&crystal_sdf)?;

        let mut pose_rmsds = Vec::with_capacity(res.poses.len());
        for pose_c in &res.poses {
            let rmsd = compute_symmetry_rmsd(
                pose_c,
                &query_lig,
                &crys_topo.coords_ref,
                &crys_topo,
            );
            pose_rmsds.push(rmsd);
        }

        let top1_rmsd = pose_rmsds.first().copied().unwrap_or(f64::NAN);
        let (strict_top1_rmsd_opt, strict_top1_status) = if let Some(p0) = res.poses.first() {
            match compute_strict_symmetry_rmsd_checked(p0, &query_lig, &crys_topo.coords_ref, &crys_topo) {
                Ok(r) if r.is_finite() => (Some(r), "OK".to_string()),
                Ok(_) => (None, "ERR_NONFINITE".to_string()),
                Err(e) => (None, e.status_code().to_string()),
            }
        } else {
            (None, "ERR_NO_POSE".to_string())
        };
        let strict_top1_rmsd = strict_top1_rmsd_opt.unwrap_or(f64::NAN);
        let best_top5_rmsd = pose_rmsds
            .iter()
            .take(5)
            .copied()
            .fold(99.9f64, f64::min);
        let best_top10_rmsd = pose_rmsds.iter().copied().fold(99.9f64, f64::min);
        let pb = &res.top_pose_validity;
        let top1_rerank = res
            .rerank_scores
            .first()
            .copied()
            .unwrap_or_else(|| res.energies.first().copied().unwrap_or(0.0));
        let aff = &res.affinity_prediction;

        if top1_rmsd < 2.0_f64 {
            raw_top1_ok_cnt += 1;
        }
        if strict_top1_rmsd < 2.0_f64 {
            raw_strict_top1_ok_cnt += 1;
        }
        if best_top5_rmsd < 2.0_f64 {
            raw_top5_ok_cnt += 1;
        }
        if best_top10_rmsd < 2.0_f64 {
            raw_top10_ok_cnt += 1;
        }
        sum_raw_top1 += top1_rmsd;
        sum_raw_best5 += best_top5_rmsd;
        sum_raw_best10 += best_top10_rmsd;
        raw_top1_list.push(top1_rmsd);

        println!(
            "[{:02}/{}] {} | Atoms={:2} Tor={:2} | Top1={:6.2} A (Strict={:6.2} A) | Top5={:6.2} A | Top10={:6.2} A | E={:7.2} (RR={:6.2}) | dG={:6.2} (pKd={:4.2}) | PB={} | {:.2}s",
            idx + 1,
            dev_ids.len(),
            pdb_id,
            res.num_ligand_atoms,
            res.num_rotatable_bonds,
            top1_rmsd,
            strict_top1_rmsd,
            best_top5_rmsd,
            best_top10_rmsd,
            res.energies[0],
            top1_rerank,
            aff.calibrated_dg_kcal,
            aff.predicted_pkd,
            pb.all_valid,
            res.elapsed_seconds
        );

        cases.push(BenchmarkCaseRecord {
            pdb_id: pdb_id.clone(),
            num_lig_atoms: res.num_ligand_atoms,
            num_torsions: res.num_rotatable_bonds,
            num_rec_pocket_atoms: res.num_rec_pocket_atoms,
            top1_score_kcal: round3(res.energies[0]),
            top1_rerank_score: round3(top1_rerank),
            affinity_dg_kcal: round3(aff.calibrated_dg_kcal),
            predicted_pkd: round3(aff.predicted_pkd),
            congeneric_rank_dg_kcal: round3(aff.congeneric_rank_dg_kcal),
            vina_damped_dg_kcal: round3(aff.vina_damped_dg_kcal),
            s_basin_shannon: round3(aff.s_basin_shannon),
            affinity_prediction: aff.clone(),
            top1_rmsd_A: round3(top1_rmsd),
            strict_top1_rmsd_A: strict_top1_rmsd_opt.map(round3),
            strict_top1_status,
            best_top5_rmsd_A: round3(best_top5_rmsd),
            best_top10_rmsd_A: round3(best_top10_rmsd),
            posebusters_valid: pb.all_valid,
            max_bond_dev_A: (pb.max_bond_length_dev * 100000.0).round() / 100000.0,
            chirality_ok: pb.chirality_preserved,
            min_inter_dist_A: round3(pb.min_intermolecular_dist),
            min_rel_intra_vdw: round3(pb.min_rel_intra_vdw),
            min_rel_inter_vdw: round3(pb.min_rel_inter_vdw),
            elapsed_sec: round3(res.elapsed_seconds),
        });
    }

    let n = cases.len().max(1) as f64;
    let top1_success = (raw_top1_ok_cnt as f64) / n;
    let strict_top1_success = (raw_strict_top1_ok_cnt as f64) / n;
    let top5_success = (raw_top5_ok_cnt as f64) / n;
    let top10_success = (raw_top10_ok_cnt as f64) / n;
    let pb_pass_rate = cases.iter().filter(|r| r.posebusters_valid).count() as f64 / n;
    let mean_top1_rmsd = sum_raw_top1 / n;

    raw_top1_list.sort_by(|a, b| a.total_cmp(b));
    let median_top1_rmsd = if raw_top1_list.is_empty() {
        0.0
    } else if raw_top1_list.len() % 2 == 1 {
        raw_top1_list[raw_top1_list.len() / 2]
    } else {
        0.5 * (raw_top1_list[raw_top1_list.len() / 2 - 1] + raw_top1_list[raw_top1_list.len() / 2])
    };

    let mean_best_top5 = sum_raw_best5 / n;
    let mean_best_top10 = sum_raw_best10 / n;
    let mean_affinity_dg = cases.iter().map(|r| r.affinity_dg_kcal).sum::<f64>() / n;
    let mean_pred_pkd = cases.iter().map(|r| r.predicted_pkd).sum::<f64>() / n;
    let mean_runtime_sec = cases.iter().map(|r| r.elapsed_sec).sum::<f64>() / n;

    println!("--------------------------------------------------------------------------");
    println!(
        "Top-1  < 2.0 A Success Rate : {:5.1}% ({}/{}) [Strict: {:5.1}% ({}/{})]",
        top1_success * 100.0,
        raw_top1_ok_cnt,
        cases.len(),
        strict_top1_success * 100.0,
        raw_strict_top1_ok_cnt,
        cases.len()
    );
    println!(
        "Top-5  < 2.0 A Success Rate : {:5.1}% ({}/{})",
        top5_success * 100.0,
        raw_top5_ok_cnt,
        cases.len()
    );
    println!(
        "Top-10 < 2.0 A Success Rate : {:5.1}% ({}/{})",
        top10_success * 100.0,
        raw_top10_ok_cnt,
        cases.len()
    );
    println!(
        "PoseBusters Top-1 Pass Rate : {:5.1}% ({}/{})",
        pb_pass_rate * 100.0,
        cases.iter().filter(|r| r.posebusters_valid).count(),
        cases.len()
    );
    println!(
        "Mean Top-1 RMSD             : {:5.2} A (Median: {:.2} A)",
        mean_top1_rmsd, median_top1_rmsd
    );
    println!("Mean Best (Top-5)  RMSD     : {:5.2} A", mean_best_top5);
    println!("Mean Best (Top-10) RMSD     : {:5.2} A", mean_best_top10);
    println!(
        "Mean Physical Affinity dG   : {:6.2} kcal/mol (Mean pKd: {:.2})",
        mean_affinity_dg, mean_pred_pkd
    );
    println!("Mean Runtime per Complex    : {:5.2} s", mean_runtime_sec);
    println!("==========================================================================");

    let summary = BenchmarkSummary {
        engine: "KITE3 v1.1.0 Native Rust".to_string(),
        ensemble_mode: ensemble_mode.as_str().to_string(),
        num_cases: cases.len(),
        walkers,
        steps_per_cycle: steps,
        bpmc_cycles: cycles,
        top1_success_rate_2A: round3(top1_success),
        strict_top1_success_rate_2A: round3(strict_top1_success),
        top5_success_rate_2A: round3(top5_success),
        top10_success_rate_2A: round3(top10_success),
        posebusters_valid_rate: round3(pb_pass_rate),
        mean_top1_rmsd_A: round3(mean_top1_rmsd),
        median_top1_rmsd_A: round3(median_top1_rmsd),
        mean_best_top5_rmsd_A: round3(mean_best_top5),
        mean_best_top10_rmsd_A: round3(mean_best_top10),
        mean_affinity_dg_kcal: round3(mean_affinity_dg),
        mean_predicted_pkd: round3(mean_pred_pkd),
        mean_elapsed_sec: round3(mean_runtime_sec),
        per_case_results: cases,
    };

    if let Some(out_path) = out_json {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        let json_str = serde_json::to_string_pretty(&summary)
            .map_err(|e| format!("Failed to serialize benchmark JSON: {}", e))?;
        fs::write(&out_path, json_str)
            .map_err(|e| format!("Failed to write {:?}: {}", out_path, e))?;
        println!("Saved benchmark summary to {:?}", out_path);
    }

    Ok(())
}

fn run_single_dock(args: &[String]) -> Result<(), String> {
    let mut receptor_path: Option<PathBuf> = None;
    let mut ligand_path: Option<PathBuf> = None;
    let mut box_path: Option<PathBuf> = None;
    let mut crystal_path: Option<PathBuf> = None;
    let mut out_sdf_path: Option<PathBuf> = None;
    let mut out_complex_pdb_path: Option<PathBuf> = None;
    let mut out_json_path: Option<PathBuf> = None;
    let mut trace_out_path: Option<PathBuf> = None;
    let mut emit_pre_nms_trace = false;
    let mut walkers = 192usize;
    let mut steps = 50usize;
    let mut cycles = 3usize;
    let mut ensemble_mode = EnsembleMode::Fast;
    let mut selector_mode = SelectorMode::TorPriorAlphaMinus3Trace;
    let mut explicit_selector_mode = false;
    let mut s03_beta_override: Option<f64> = None;
    let mut tor_prior_alpha_override: Option<f64> = None;
    let mut eclipsed_rotor_beta_override: Option<f64> = None;
    let mut eclipsed_rotor_tau_override: Option<f64> = None;
    let mut s03_delta_override: Option<f64> = None;
    let mut c_b_override: Option<f64> = None;
    let mut phys_invalid_penalty_override: Option<f64> = None;
    let mut union_dedup_override: Option<f64> = None;
    let mut nms_override: Option<f64> = None;
    let mut max_output_poses_override: Option<usize> = None;
    let mut cli_job_id: Option<String> = None;
    let mut cli_run_id: Option<String> = None;
    let mut cli_complex_id: Option<String> = None;
    let mut cli_panel: Option<String> = None;
    let mut cli_seed = 2026u64;
    let mut ablation_mode = 0u8;
    let mut enable_reranker = true;
    let mut enable_c1_late_union = true;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--receptor" | "-r" => {
                i += 1;
                receptor_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --receptor")?,
                ));
            }
            "--ligand" | "-l" => {
                i += 1;
                ligand_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --ligand")?,
                ));
            }
            "--box" | "-b" => {
                i += 1;
                box_path = Some(PathBuf::from(args.get(i).ok_or("Missing value for --box")?));
            }
            "--crystal" | "-c" => {
                i += 1;
                crystal_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --crystal")?,
                ));
            }
            "--out" | "-o" => {
                i += 1;
                out_sdf_path = Some(PathBuf::from(args.get(i).ok_or("Missing value for --out")?));
            }
            "--out-complex" | "--complex-pdb" => {
                i += 1;
                out_complex_pdb_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --out-complex")?,
                ));
            }
            "--json" | "-j" => {
                i += 1;
                out_json_path =
                    Some(PathBuf::from(args.get(i).ok_or("Missing value for --json")?));
            }
            "--trace-out" => {
                i += 1;
                trace_out_path = Some(PathBuf::from(
                    args.get(i).ok_or("Missing value for --trace-out")?,
                ));
                emit_pre_nms_trace = true;
            }
            "--emit-pre-nms-trace" => {
                emit_pre_nms_trace = true;
            }
            "--selector-mode" | "--selector-arm" => {
                i += 1;
                let s_str = args.get(i).ok_or("Missing value for --selector-mode")?;
                explicit_selector_mode = true;
                selector_mode = parse_selector_mode_cli(s_str)?;
            }
            "--s03-beta" => {
                i += 1;
                s03_beta_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --s03-beta")?
                        .parse()
                        .map_err(|_| "Invalid --s03-beta")?,
                );
            }
            "--tor-prior-alpha" => {
                i += 1;
                tor_prior_alpha_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --tor-prior-alpha")?
                        .parse()
                        .map_err(|_| "Invalid --tor-prior-alpha")?,
                );
            }
            "--eclipsed-rotor-beta" => {
                i += 1;
                eclipsed_rotor_beta_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --eclipsed-rotor-beta")?
                        .parse()
                        .map_err(|_| "Invalid --eclipsed-rotor-beta")?,
                );
            }
            "--eclipsed-rotor-tau" => {
                i += 1;
                eclipsed_rotor_tau_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --eclipsed-rotor-tau")?
                        .parse()
                        .map_err(|_| "Invalid --eclipsed-rotor-tau")?,
                );
            }
            "--s03-delta" => {
                i += 1;
                s03_delta_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --s03-delta")?
                        .parse()
                        .map_err(|_| "Invalid --s03-delta")?,
                );
            }
            "--c-b" => {
                i += 1;
                c_b_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --c-b")?
                        .parse()
                        .map_err(|_| "Invalid --c-b")?,
                );
            }
            "--physical-invalid-penalty" => {
                i += 1;
                phys_invalid_penalty_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --physical-invalid-penalty")?
                        .parse()
                        .map_err(|_| "Invalid --physical-invalid-penalty")?,
                );
            }
            "--union-dedup" => {
                i += 1;
                union_dedup_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --union-dedup")?
                        .parse()
                        .map_err(|_| "Invalid --union-dedup")?,
                );
            }
            "--nms" => {
                i += 1;
                nms_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --nms")?
                        .parse()
                        .map_err(|_| "Invalid --nms")?,
                );
            }
            "--max-output-poses" => {
                i += 1;
                max_output_poses_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --max-output-poses")?
                        .parse()
                        .map_err(|_| "Invalid --max-output-poses")?,
                );
            }
            "--job-id" => {
                i += 1;
                cli_job_id = Some(args.get(i).ok_or("Missing value for --job-id")?.clone());
            }
            "--run-id" => {
                i += 1;
                cli_run_id = Some(args.get(i).ok_or("Missing value for --run-id")?.clone());
            }
            "--complex-id" => {
                i += 1;
                cli_complex_id = Some(args.get(i).ok_or("Missing value for --complex-id")?.clone());
            }
            "--panel" => {
                i += 1;
                cli_panel = Some(args.get(i).ok_or("Missing value for --panel")?.clone());
            }
            "--walkers" => {
                i += 1;
                walkers = args
                    .get(i)
                    .ok_or("Missing value for --walkers")?
                    .parse()
                    .map_err(|_| "Invalid --walkers")?;
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("Missing value for --steps")?
                    .parse()
                    .map_err(|_| "Invalid --steps")?;
            }
            "--cycles" => {
                i += 1;
                cycles = args
                    .get(i)
                    .ok_or("Missing value for --cycles")?
                    .parse()
                    .map_err(|_| "Invalid --cycles")?;
            }
            "--ensemble-mode" | "--mode" => {
                i += 1;
                let m_str = args.get(i).ok_or("Missing value for --ensemble-mode")?;
                ensemble_mode = EnsembleMode::from_cli_str(m_str)?;
            }
            "--seed" => {
                i += 1;
                cli_seed = args
                    .get(i)
                    .ok_or("Missing value for --seed")?
                    .parse()
                    .map_err(|_| "Invalid --seed")?;
            }
            "--ablation" => {
                i += 1;
                let a_str = args.get(i).ok_or("Missing value for --ablation")?;
                ablation_mode = kite3::seeder::parse_ablation_str(a_str)?;
            }
            "--no-reranker" => {
                enable_reranker = false;
                ablation_mode = 2;
            }
            "--disable-c1-late-union" => {
                enable_c1_late_union = false;
            }
            "--enable-c1-late-union" => {
                enable_c1_late_union = true;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => {
                return Err(format!("Unknown argument: {}", other));
            }
        }
        i += 1;
    }

    let rec = receptor_path.ok_or("Missing required --receptor <path>")?;
    let lig = ligand_path.ok_or("Missing required --ligand <path>")?;
    let bx = box_path.ok_or("Missing required --box <path>")?;

    if !explicit_selector_mode {
        if tor_prior_alpha_override.map_or(false, |a| a.abs() <= 1e-12)
            && s03_beta_override.unwrap_or(0.0).abs() <= 1e-12
            && eclipsed_rotor_beta_override.unwrap_or(0.0).abs() <= 1e-12
        {
            selector_mode = SelectorMode::B0StrategyBTrace;
        } else if s03_beta_override.map_or(false, |b| b.abs() > 1e-12) {
            selector_mode = SelectorMode::S03NativeTrace;
        } else if eclipsed_rotor_beta_override.map_or(false, |b| b.abs() > 1e-12) {
            selector_mode = SelectorMode::R8TorMinus3EclipsedBrakeTrace;
        }
    }
    if emit_pre_nms_trace && selector_mode == SelectorMode::LegacyStrategyB {
        selector_mode = SelectorMode::TorPriorAlphaMinus3Trace;
    }

    let mut s03_cfg = FrozenS03PilotConfig::default();
    if selector_mode == SelectorMode::B0StrategyBTrace {
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = 0.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 0.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;
    } else if selector_mode == SelectorMode::TorPriorAlphaMinus3Trace {
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = -3.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 0.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;
    } else if selector_mode == SelectorMode::R8TorMinus3EclipsedBrakeTrace {
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = -3.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 6.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;
    }
    if let Some(v) = s03_beta_override {
        s03_cfg.beta_score_units = v;
    }
    if let Some(v) = tor_prior_alpha_override {
        s03_cfg.tor_prior_alpha_score_units = v;
    }
    if let Some(v) = eclipsed_rotor_beta_override {
        s03_cfg.eclipsed_rotor_beta_score_units = v;
    }
    if let Some(v) = eclipsed_rotor_tau_override {
        s03_cfg.eclipsed_rotor_tau_unit = v;
    }
    if !s03_cfg.beta_score_units.is_finite()
        || !s03_cfg.tor_prior_alpha_score_units.is_finite()
        || !s03_cfg.eclipsed_rotor_beta_score_units.is_finite()
        || !s03_cfg.eclipsed_rotor_tau_unit.is_finite()
    {
        return Err("NonFiniteSelectorConfigParameterRejectedFailClosed".to_string());
    }
    if let Some(v) = s03_delta_override {
        s03_cfg.delta_angstrom = v;
    }
    if let Some(v) = c_b_override {
        s03_cfg.c_b_score_units = v;
    }
    if let Some(v) = phys_invalid_penalty_override {
        s03_cfg.physical_invalid_penalty_score_units = v;
    }
    if let Some(v) = union_dedup_override {
        s03_cfg.union_dedup_angstrom = v;
    }
    if let Some(v) = nms_override {
        s03_cfg.nms_angstrom = v;
    }
    if let Some(v) = max_output_poses_override {
        s03_cfg.max_output_poses = v;
    }

    let inferred_complex_id = cli_complex_id.unwrap_or_else(|| {
        let p1 = lig.parent();
        let name1 = p1.and_then(|p| p.file_name()).and_then(|s| s.to_str());
        if name1 == Some("docking_girdileri") {
            p1.and_then(|p| p.parent())
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("UNKNOWN_COMPLEX")
                .to_string()
        } else {
            name1.unwrap_or("UNKNOWN_COMPLEX").to_string()
        }
    });
    let lig_path_str = lig.to_string_lossy();
    let inferred_panel = cli_panel.unwrap_or_else(|| {
        if lig_path_str.contains("prepared_pb1") {
            "val62".to_string()
        } else if lig_path_str.contains("bench_f") {
            "bench_f_32".to_string()
        } else {
            "custom".to_string()
        }
    });
    let job_id_str = cli_job_id.unwrap_or_else(|| {
        format!(
            "S03P12_{}_s{}_{}",
            inferred_complex_id,
            cli_seed,
            selector_mode.as_str()
        )
    });
    let run_id_str = cli_run_id.unwrap_or_else(|| {
        job_id_str
            .trim_end_matches("_B0_STRATEGY_B_TRACE")
            .trim_end_matches("_S03_NATIVE_TRACE")
            .trim_end_matches("_TOR_PRIOR_ALPHA_MINUS3_TRACE")
            .trim_end_matches("_R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE")
            .to_string()
    });

    let rec_sha256 = sha256_file_hex(&rec).unwrap_or_else(|_| "0".repeat(64));
    let lig_sha256 = sha256_file_hex(&lig).unwrap_or_else(|_| "0".repeat(64));
    let bx_sha256 = sha256_file_hex(&bx).unwrap_or_else(|_| "0".repeat(64));
    let exe_sha256 = env::current_exe()
        .ok()
        .and_then(|p| sha256_file_hex(&p).ok())
        .unwrap_or_else(|| "0".repeat(64));
    let cmd_joined = args.join(" ");
    let cmd_sha256 = sha256_bytes_hex(cmd_joined.as_bytes());

    let trace_meta = NativeTraceJobMeta {
        job_id: job_id_str,
        run_id: run_id_str,
        complex_id: inferred_complex_id,
        panel: inferred_panel,
        seed_id: cli_seed,
        receptor_sha256: rec_sha256,
        ligand_sha256: lig_sha256,
        box_sha256: bx_sha256,
        input_command_sha256: cmd_sha256,
        binary_sha256: exe_sha256,
        ..NativeTraceJobMeta::default()
    };

    let mut opt_cfg = OptimizerConfig::default();
    opt_cfg.num_walkers = walkers;
    opt_cfg.adadelta_steps = steps;
    opt_cfg.bpmc_cycles = cycles;
    opt_cfg.lbfgs_top_k = 16;

    kite3::seeder::set_cli_seed(cli_seed);
    kite3::track2::seeder::set_cli_seed(cli_seed);
    kite3::seeder::set_ablation_mode(ablation_mode);
    let engine = KITE3Engine::new(
        None,
        Some(opt_cfg),
        None,
        enable_reranker && ablation_mode != 2,
        true,
        false,
    )
    .with_c1_late_union(enable_c1_late_union)
    .with_ensemble_mode(ensemble_mode)
    .with_selector_mode(selector_mode, s03_cfg, trace_meta);
    let (mut res, _rec_topo, query_lig) = engine.dock_from_files(&rec, &lig, &bx, 12.0)?;
    let t_out_write = Instant::now();

    let resolved_trace_out = trace_out_path.or_else(|| {
        if emit_pre_nms_trace {
            out_json_path
                .as_ref()
                .and_then(|jp| jp.parent())
                .map(|p| p.join("pre_nms_start_group_trace.json"))
        } else {
            None
        }
    });
    if let Some(ref tr_out) = resolved_trace_out {
        if let Some(ref archive) = res.pre_nms_trace_archive {
            if let Some(parent) = tr_out.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let s = serde_json::to_string_pretty(archive)
                .map_err(|e| format!("Failed to serialize pre-NMS trace archive JSON: {}", e))?;
            fs::write(tr_out, s)
                .map_err(|e| format!("Failed to write trace JSON {:?}: {}", tr_out, e))?;
        }
    }

    if let Some(ref sdf_out) = out_sdf_path {
        let rr_opt = if !res.rerank_scores.is_empty() {
            Some(res.rerank_scores.as_slice())
        } else {
            None
        };
        let aff_opt = if !res.pose_affinity_dg_kcal.is_empty() {
            Some(res.pose_affinity_dg_kcal.as_slice())
        } else {
            None
        };
        let cong_opt = if !res.pose_congeneric_dg_kcal.is_empty() {
            Some(res.pose_congeneric_dg_kcal.as_slice())
        } else {
            None
        };
        write_poses_to_sdf_with_affinity(
            sdf_out,
            &query_lig,
            &res.poses,
            &res.energies,
            rr_opt,
            aff_opt,
            cong_opt,
        )?;
    }
    if let Some(ref cplx_out) = out_complex_pdb_path {
        if let Some(top_pose) = res.poses.first() {
            let top_score = res.energies.first().copied().unwrap_or(0.0);
            write_complex_to_pdb(cplx_out, &rec, &query_lig, top_pose, top_score)?;
        }
    }

    if let Some(ref crys_p) = crystal_path {
        if Path::new(crys_p).exists() {
            let crys_topo = load_crystal_from_sdf(crys_p)?;
            let mut rmsds = Vec::new();
            for pose_c in &res.poses {
                let r = compute_symmetry_rmsd(
                    pose_c,
                    &query_lig,
                    &crys_topo.coords_ref,
                    &crys_topo,
                );
                rmsds.push(r);
            }
            let top1_rmsd = rmsds.first().copied().unwrap_or(99.9);
            let best_top5 = rmsds.iter().take(5).copied().fold(99.9f64, f64::min);
            let best_top10 = rmsds.iter().copied().fold(99.9f64, f64::min);
            println!(
                "KITE3 v1.1.0 Docking Complete ({}) | Walkers: {} | Elapsed: {:.2}s | Top-1 Score: {:.3} (RR: {:.3}) | dG: {:.2} kcal/mol (pKd: {:.2}) | Top-1 RMSD: {:.2} A | Top-5 Best: {:.2} A | Top-10 Best: {:.2} A | PB-Valid: {}",
                ensemble_mode.as_str(),
                res.num_walkers,
                res.elapsed_seconds,
                res.energies.first().copied().unwrap_or(0.0),
                res.rerank_scores.first().copied().unwrap_or(0.0),
                res.affinity_prediction.calibrated_dg_kcal,
                res.affinity_prediction.predicted_pkd,
                top1_rmsd,
                best_top5,
                best_top10,
                res.top_pose_validity.all_valid
            );
        }
    } else {
        println!(
            "KITE3 v1.1.0 Docking Complete ({}) | Walkers: {} | Elapsed: {:.2}s | Top-1 Score: {:.3} (RR: {:.3}) | dG: {:.2} kcal/mol (pKd: {:.2}) | PB-Valid: {}",
            ensemble_mode.as_str(),
            res.num_walkers,
            res.elapsed_seconds,
            res.energies.first().copied().unwrap_or(0.0),
            res.rerank_scores.first().copied().unwrap_or(0.0),
            res.affinity_prediction.calibrated_dg_kcal,
            res.affinity_prediction.predicted_pkd,
            res.top_pose_validity.all_valid
        );
    }

    if let Some(ref json_out) = out_json_path {
        if let Some(parent) = json_out.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        res.stage_timings_ms.output_write_ms = t_out_write.elapsed().as_secs_f64() * 1000.0;
        let mut res_out = res.clone();
        let n_atoms = query_lig.num_atoms();
        if query_lig.orig_atom_indices.len() == n_atoms {
            let mut canon_of_orig = vec![0usize; n_atoms];
            for (canon_i, &orig_i) in query_lig.orig_atom_indices.iter().enumerate() {
                if orig_i < n_atoms {
                    canon_of_orig[orig_i] = canon_i;
                }
            }
            for pose in &mut res_out.poses {
                if pose.len() == n_atoms {
                    let mapped: Vec<[f64; 3]> =
                        (0..n_atoms).map(|orig_i| pose[canon_of_orig[orig_i]]).collect();
                    *pose = mapped;
                }
            }
        }
        let s = serde_json::to_string_pretty(&res_out)
            .map_err(|e| format!("Failed to serialize result JSON: {}", e))?;
        fs::write(json_out, s).map_err(|e| format!("Failed to write {:?}: {}", json_out, e))?;
    }

    Ok(())
}

const NUM_RW_PARAMS: usize = 30;

#[derive(Clone, Serialize, Deserialize)]
struct CalibPoseFeatures {
    rmsd: f64,
    feats: PoseRerankFeatures,
}

#[derive(Clone, Serialize, Deserialize)]
struct CalibComplexPool {
    poses: Vec<CalibPoseFeatures>,
    pair_rmsd_lt_cutoff: Vec<Vec<bool>>,
}

#[derive(Serialize, Deserialize)]
struct CalibPoolCacheFile {
    engine_version: String,
    manifest_hash_hex: String,
    num_cases: usize,
    walkers: usize,
    steps: usize,
    cycles: usize,
    tune_ids: Vec<String>,
    pools: Vec<CalibComplexPool>,
}

fn fnv1a_hash_str(mut hash: u64, s: &str) -> u64 {
    for &b in s.as_bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

impl CalibPoseFeatures {
    #[inline]
    fn score(&self, rw: &PoolRerankerWeights) -> f64 {
        self.feats.score(rw)
    }
}

#[inline]
fn ranknet_sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

fn rw_to_vec(rw: &PoolRerankerWeights) -> [f64; NUM_RW_PARAMS] {
    [
        rw.scale_gauss,
        rw.scale_hbond,
        rw.scale_lipo,
        rw.scale_desolv,
        rw.scale_mdn,
        rw.scale_internal,
        rw.scale_burial,
        rw.scale_pi,
        rw.scale_elec,
        rw.w_polar_sat,
        rw.w_torsion_prior,
        rw.w_hs_pol,
        rw.w_exp_pen,
        rw.rep_buffer,
        rw.w_rep_soft,
        rw.w_rep_hard,
        rw.r_box0,
        rw.w_box,
        rw.r_box_outer,
        rw.w_box_outer,
        rw.r_cl0,
        rw.w_cl,
        rw.w_unsat_polar,
        rw.w_hbond_res_diversity,
        rw.w_contact_tightness,
        rw.w_burial_x_hbond,
        rw.w_burial_x_pi,
        rw.w_cluster_pop,
        rw.w_track_consensus,
        rw.w_basin_flatness,
    ]
}

fn fork12_anchor_rw() -> PoolRerankerWeights {
    PoolRerankerWeights::default()
}

fn vec_to_rw(v: &[f64; NUM_RW_PARAMS]) -> PoolRerankerWeights {
    let prior = rw_to_vec(&fork12_anchor_rw());
    let mut vc = *v;
    for d in 0..NUM_RW_PARAMS {
        let max_dev = 0.12 * STEP_SCALES[d];
        vc[d] = vc[d].clamp(prior[d] - max_dev, prior[d] + max_dev);
    }
    PoolRerankerWeights {
        scale_gauss: vc[0].clamp(0.25, 2.20),
        scale_hbond: vc[1].clamp(0.40, 3.50),
        scale_lipo: vc[2].clamp(0.18, 2.40),
        scale_desolv: vc[3].clamp(0.15, 2.80),
        scale_mdn: vc[4].clamp(0.35, 2.40),
        scale_internal: vc[5].clamp(0.30, 2.80),
        scale_burial: vc[6].clamp(0.35, 2.00),
        scale_pi: vc[7].clamp(0.20, 2.60),
        scale_elec: vc[8].clamp(0.05, 2.40),
        w_polar_sat: vc[9].clamp(-3.00, 0.00),
        w_torsion_prior: vc[10].clamp(0.02, 0.65),
        w_hs_pol: vc[11].clamp(-1.80, 1.65),
        w_exp_pen: vc[12].clamp(-0.40, 3.50),
        rep_buffer: vc[13].clamp(6.0, 22.0),
        w_rep_soft: vc[14].clamp(0.10, 1.15),
        w_rep_hard: vc[15].clamp(0.65, 3.80),
        r_box0: vc[16].clamp(0.50, 2.40),
        w_box: vc[17].clamp(0.10, 3.60),
        r_box_outer: vc[18].clamp(1.50, 3.30),
        w_box_outer: vc[19].clamp(1.00, 13.50),
        r_cl0: vc[20].clamp(0.70, 2.60),
        w_cl: vc[21].clamp(0.00, 2.20),
        w_unsat_polar: vc[22].clamp(0.00, 3.60),
        w_hbond_res_diversity: vc[23].clamp(-2.40, 0.30),
        w_contact_tightness: vc[24].clamp(-5.50, 0.50),
        w_burial_x_hbond: vc[25].clamp(-3.20, 0.30),
        w_burial_x_pi: vc[26].clamp(-2.80, 0.30),
        w_cluster_pop: vc[27].clamp(-0.04, 0.00),
        w_track_consensus: vc[28].clamp(-0.04, 0.00),
        w_basin_flatness: vc[29].clamp(-0.03, 0.00),
    }
}

const STEP_SCALES: [f64; NUM_RW_PARAMS] = [
    0.18, 0.25, 0.18, 0.22, 0.20, 0.22, 0.18, 0.22, 0.20, 0.25, 0.06, 0.20, 0.25, 1.40, 0.10,
    0.25, 0.15, 0.22, 0.18, 0.85, 0.18, 0.16, 0.25, 0.18, 0.35, 0.24, 0.20, 0.08, 0.08, 0.06,
];

fn compute_l2_prior_penalty(rw: &PoolRerankerWeights) -> f64 {
    let v = rw_to_vec(rw);
    let prior = rw_to_vec(&fork12_anchor_rw());
    let mut sum_z2 = 0.0_f64;
    for d in 0..NUM_RW_PARAMS {
        let z = (v[d] - prior[d]) / STEP_SCALES[d];
        sum_z2 += z * z;
    }
    0.0500 * (sum_z2 / (NUM_RW_PARAMS as f64))
}

fn evaluate_calib_pools(
    pools: &[CalibComplexPool],
    rw: &PoolRerankerWeights,
) -> (f64, usize, usize, usize, f64, f64) {
    let n_cases = pools.len().max(1) as f64;
    let mut top1_cnt = 0usize;
    let mut top5_cnt = 0usize;
    let mut top10_cnt = 0usize;
    let mut top1_even = 0usize;
    let mut top1_odd = 0usize;
    let mut n_even = 0usize;
    let mut n_odd = 0usize;
    let mut sum_top1_rmsd = 0.0_f64;
    let mut sum_top1_clamped = 0.0_f64;
    let mut sum_top5_clamped = 0.0_f64;
    let mut top1_rmsds = Vec::with_capacity(pools.len());

    let mut ranknet_sum = 0.0_f64;
    let mut ranknet_cases = 0usize;

    for (c_idx, pool) in pools.iter().enumerate() {
        let m = pool.poses.len();
        if m == 0 {
            continue;
        }
        let mut order: Vec<(f64, usize)> = Vec::with_capacity(m);
        let mut best_nat_score = f64::INFINITY;
        let mut best_near_score = f64::INFINITY;
        let mut decoy_scores: [f64; 3] = [f64::INFINITY; 3];
        let mut far_decoy_score = f64::INFINITY;

        for (idx, pf) in pool.poses.iter().enumerate() {
            let s = pf.score(rw);
            order.push((s, idx));
            if pf.rmsd < 2.0 {
                if s < best_nat_score {
                    best_nat_score = s;
                }
            } else {
                if s < decoy_scores[0] {
                    decoy_scores[2] = decoy_scores[1];
                    decoy_scores[1] = decoy_scores[0];
                    decoy_scores[0] = s;
                } else if s < decoy_scores[1] {
                    decoy_scores[2] = decoy_scores[1];
                    decoy_scores[1] = s;
                } else if s < decoy_scores[2] {
                    decoy_scores[2] = s;
                }
            }
            if pf.rmsd < 2.5 && s < best_near_score {
                best_near_score = s;
            }
            if pf.rmsd >= 3.2 && s < far_decoy_score {
                far_decoy_score = s;
            }
        }

        order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let k_spread = order.len().min(16);
        let s_min = order[0].0;
        let mean_dev = if k_spread > 1 && s_min.is_finite() {
            order[..k_spread]
                .iter()
                .map(|&(s, _)| (s - s_min).abs().min(25.0))
                .sum::<f64>()
                / (k_spread as f64)
        } else {
            2.5
        };
        let score_scale = mean_dev.clamp(1.25, 12.0);

        if best_nat_score.is_finite() && decoy_scores[0].is_finite() {
            ranknet_cases += 1;
            let m1 = ((decoy_scores[0] - best_nat_score) / score_scale).min(0.45);
            let u1 = 0.65 * ranknet_sigmoid((m1 - 0.04) / 0.18)
                + 0.35 * ranknet_sigmoid((m1 + 0.15) / 0.45);
            let mut u_pair = u1;
            let mut pair_cnt = 1.0_f64;
            for &ds in &decoy_scores[1..3] {
                if ds.is_finite() {
                    let md = ((ds - best_nat_score) / score_scale).min(0.55);
                    u_pair += ranknet_sigmoid((md - 0.08) / 0.30);
                    pair_cnt += 1.0;
                }
            }
            ranknet_sum += 0.72 * u1 + 0.28 * (u_pair / pair_cnt);
        } else if best_near_score.is_finite() && far_decoy_score.is_finite() {
            ranknet_cases += 1;
            let m_near = ((far_decoy_score - best_near_score) / score_scale).min(0.45);
            ranknet_sum += 0.30 * ranknet_sigmoid((m_near - 0.05) / 0.30);
        }

        let mut kept: Vec<usize> = Vec::with_capacity(10);
        for &(_, idx) in &order {
            if kept.iter().all(|&k| !pool.pair_rmsd_lt_cutoff[idx][k]) {
                kept.push(idx);
                if kept.len() >= 10 {
                    break;
                }
            }
        }

        let r1 = pool.poses[kept[0]].rmsd;
        let r5 = kept
            .iter()
            .take(5)
            .map(|&i| pool.poses[i].rmsd)
            .fold(99.9_f64, f64::min);
        let r10 = kept
            .iter()
            .map(|&i| pool.poses[i].rmsd)
            .fold(99.9_f64, f64::min);

        if c_idx % 2 == 0 {
            n_even += 1;
            if r1 < 2.0 {
                top1_even += 1;
            }
        } else {
            n_odd += 1;
            if r1 < 2.0 {
                top1_odd += 1;
            }
        }

        if r1 < 2.0 {
            top1_cnt += 1;
        }
        if r5 < 2.0 {
            top5_cnt += 1;
        }
        if r10 < 2.0 {
            top10_cnt += 1;
        }
        sum_top1_rmsd += r1;
        sum_top1_clamped += r1.min(6.0);
        sum_top5_clamped += r5.min(5.0);
        top1_rmsds.push(r1);
    }

    let top1_rate = (top1_cnt as f64) / n_cases;
    let top5_rate = (top5_cnt as f64) / n_cases;
    let top10_rate = (top10_cnt as f64) / n_cases;
    let mean_top1 = sum_top1_rmsd / n_cases;
    let mean_top1_clamped = sum_top1_clamped / n_cases;
    let mean_top5_clamped = sum_top5_clamped / n_cases;

    let even_rate = (top1_even as f64) / (n_even.max(1) as f64);
    let odd_rate = (top1_odd as f64) / (n_odd.max(1) as f64);
    let min_half_rate = even_rate.min(odd_rate);

    let ranknet_score = if ranknet_cases > 0 {
        ranknet_sum / (ranknet_cases as f64)
    } else {
        0.0
    };

    top1_rmsds.sort_by(|a, b| a.total_cmp(b));
    let median_top1 = if top1_rmsds.is_empty() {
        0.0
    } else if top1_rmsds.len() % 2 == 1 {
        top1_rmsds[top1_rmsds.len() / 2]
    } else {
        0.5 * (top1_rmsds[top1_rmsds.len() / 2 - 1] + top1_rmsds[top1_rmsds.len() / 2])
    };

    // Scale-Invariant Focal Pairwise Margin-Ranking (RankNet) + Direct Top-1/Top-5/Top-10 + Split-Consistency - L2 Prior Penalty
    let l2_pen = compute_l2_prior_penalty(rw);
    let obj = top1_rate
        + 0.38 * top5_rate
        + 0.12 * top10_rate
        + 0.14 * min_half_rate
        + 0.11 * ranknet_score
        - 0.025 * mean_top1_clamped
        - 0.005 * mean_top5_clamped
        - l2_pen;
    (obj, top1_cnt, top5_cnt, top10_cnt, mean_top1, median_top1)
}

/// Runs a subspace Nelder-Mead simplex optimization over `active_dims` to capture coupled non-linear trade-offs.
fn nelder_mead_subspace_search(
    pools: &[CalibComplexPool],
    start_vec: &[f64; NUM_RW_PARAMS],
    active_dims: &[usize],
    init_step_mult: f64,
    max_iters: usize,
) -> ([f64; NUM_RW_PARAMS], f64) {
    let k = active_dims.len();
    if k == 0 {
        let rw = vec_to_rw(start_vec);
        let (obj, _, _, _, _, _) = evaluate_calib_pools(pools, &rw);
        return (rw_to_vec(&rw), obj);
    }

    let mut simplex: Vec<([f64; NUM_RW_PARAMS], f64)> = Vec::with_capacity(k + 1);
    let base_rw = vec_to_rw(start_vec);
    let base_v = rw_to_vec(&base_rw);
    let (base_obj, _, _, _, _, _) = evaluate_calib_pools(pools, &base_rw);
    simplex.push((base_v, base_obj));

    for (idx, &d) in active_dims.iter().enumerate() {
        let mut v = base_v;
        let sgn = if idx % 2 == 0 { 1.0 } else { -1.0 };
        v[d] += sgn * init_step_mult * STEP_SCALES[d];
        let rw = vec_to_rw(&v);
        let (obj, _, _, _, _, _) = evaluate_calib_pools(pools, &rw);
        simplex.push((rw_to_vec(&rw), obj));
    }

    let inv_k = 1.0 / (k as f64);
    for _iter in 0..max_iters {
        simplex.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let best_obj = simplex[0].1;
        let second_worst_obj = simplex[k - 1].1;
        let worst_obj = simplex[k].1;
        if (best_obj - worst_obj).abs() < 1e-6 {
            break;
        }

        let mut centroid = simplex[0].0;
        for &d in active_dims {
            let mut s = 0.0_f64;
            for i in 0..k {
                s += simplex[i].0[d];
            }
            centroid[d] = s * inv_k;
        }

        // Reflection (alpha = 1.0)
        let mut xr = centroid;
        for &d in active_dims {
            xr[d] = centroid[d] + 1.0 * (centroid[d] - simplex[k].0[d]);
        }
        let r_rw = vec_to_rw(&xr);
        xr = rw_to_vec(&r_rw);
        let (r_obj, _, _, _, _, _) = evaluate_calib_pools(pools, &r_rw);

        if r_obj > best_obj {
            // Expansion (gamma = 1.8)
            let mut xe = centroid;
            for &d in active_dims {
                xe[d] = centroid[d] + 1.8 * (xr[d] - centroid[d]);
            }
            let e_rw = vec_to_rw(&xe);
            xe = rw_to_vec(&e_rw);
            let (e_obj, _, _, _, _, _) = evaluate_calib_pools(pools, &e_rw);
            if e_obj > r_obj {
                simplex[k] = (xe, e_obj);
            } else {
                simplex[k] = (xr, r_obj);
            }
        } else if r_obj > second_worst_obj {
            simplex[k] = (xr, r_obj);
        } else {
            // Contraction (rho = 0.5)
            let mut xc = centroid;
            if r_obj > worst_obj {
                for &d in active_dims {
                    xc[d] = centroid[d] + 0.5 * (xr[d] - centroid[d]);
                }
            } else {
                for &d in active_dims {
                    xc[d] = centroid[d] + 0.5 * (simplex[k].0[d] - centroid[d]);
                }
            }
            let c_rw = vec_to_rw(&xc);
            xc = rw_to_vec(&c_rw);
            let (c_obj, _, _, _, _, _) = evaluate_calib_pools(pools, &c_rw);
            if c_obj > worst_obj.max(r_obj) {
                simplex[k] = (xc, c_obj);
            } else {
                // Shrink toward best vertex
                let v0 = simplex[0].0;
                for i in 1..=k {
                    let mut vs = simplex[i].0;
                    for &d in active_dims {
                        vs[d] = v0[d] + 0.5 * (vs[d] - v0[d]);
                    }
                    let s_rw = vec_to_rw(&vs);
                    let (s_obj, _, _, _, _, _) = evaluate_calib_pools(pools, &s_rw);
                    simplex[i] = (rw_to_vec(&s_rw), s_obj);
                }
            }
        }
    }

    simplex.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    simplex[0]
}

fn run_calibrate(args: &[String]) -> Result<(), String> {
    let mut num_cases = 124usize;
    let mut walkers = 192usize;
    let mut steps = 50usize;
    let mut cycles = 3usize;
    let mut data_dir = resolve_default_path(&[
        "../KITE2/data/prepared_pb1/cases",
        "KITE2/data/prepared_pb1/cases",
    ]);
    let mut splits_file = resolve_default_path(&[
        "../KITE2/data/splits_kite/motorB/tune_ids.txt",
        "KITE2/data/splits_kite/motorB/tune_ids.txt",
    ]);
    let mut out_json = PathBuf::from("src/calibrated_weights.json");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--num-cases" => {
                i += 1;
                num_cases = args
                    .get(i)
                    .ok_or("Missing value for --num-cases")?
                    .parse()
                    .map_err(|_| "Invalid --num-cases")?;
            }
            "--walkers" => {
                i += 1;
                walkers = args
                    .get(i)
                    .ok_or("Missing value for --walkers")?
                    .parse()
                    .map_err(|_| "Invalid --walkers")?;
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("Missing value for --steps")?
                    .parse()
                    .map_err(|_| "Invalid --steps")?;
            }
            "--cycles" => {
                i += 1;
                cycles = args
                    .get(i)
                    .ok_or("Missing value for --cycles")?
                    .parse()
                    .map_err(|_| "Invalid --cycles")?;
            }
            "--data-dir" => {
                i += 1;
                data_dir = PathBuf::from(args.get(i).ok_or("Missing value for --data-dir")?);
            }
            "--splits-file" => {
                i += 1;
                splits_file = PathBuf::from(args.get(i).ok_or("Missing value for --splits-file")?);
            }
            "--out" => {
                i += 1;
                out_json = PathBuf::from(args.get(i).ok_or("Missing value for --out")?);
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => {
                return Err(format!("Unknown calibrate argument: {}", other));
            }
        }
        i += 1;
    }

    let split_text = fs::read_to_string(&splits_file)
        .map_err(|e| format!("Failed to read splits file {:?}: {}", splits_file, e))?;
    let tune_ids: Vec<String> = split_text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .filter(|pid| {
            let d = data_dir.join(pid);
            d.join("result.json").exists()
                || d.join("box.json").exists()
                || d.join("docking_girdileri/box.json").exists()
        })
        .take(num_cases)
        .collect();

    let mut opt_cfg = OptimizerConfig::default();
    opt_cfg.num_walkers = walkers;
    opt_cfg.adadelta_steps = steps;
    opt_cfg.bpmc_cycles = cycles;
    opt_cfg.lbfgs_top_k = 16;

    let engine = KITE3Engine::new(None, Some(opt_cfg.clone()), None, true, true, false);
    const ENGINE_CALIB_TAG: &str = "KITE3_v1.0.0_Fork21_CodexHardened";
    let mut manifest_hash = fnv1a_hash_str(0xcbf29ce484222325_u64, ENGINE_CALIB_TAG);
    manifest_hash = fnv1a_hash_str(
        manifest_hash,
        &format!("|n={}|w={}|s={}|c={}|", tune_ids.len(), walkers, steps, cycles),
    );
    for tid in &tune_ids {
        manifest_hash = fnv1a_hash_str(manifest_hash, tid);
        manifest_hash = fnv1a_hash_str(manifest_hash, ",");
    }
    let manifest_hash_hex = format!("{:016x}", manifest_hash);
    let cache_path = PathBuf::from(format!(
        "/tmp/kite3_v100_calib_pools_{}.json",
        manifest_hash_hex
    ));

    println!("==========================================================================");
    println!(
        "KITE3 v1.0.0 Pairwise RankNet Calibrator | {} Complexes | Manifest={}",
        tune_ids.len(),
        manifest_hash_hex
    );
    println!("==========================================================================");

    let mut pools: Vec<CalibComplexPool> = Vec::new();
    if cache_path.exists() {
        if let Ok(cache_text) = fs::read_to_string(&cache_path) {
            if let Ok(parsed) = serde_json::from_str::<CalibPoolCacheFile>(&cache_text) {
                if parsed.engine_version == ENGINE_CALIB_TAG
                    && parsed.manifest_hash_hex == manifest_hash_hex
                    && parsed.num_cases == tune_ids.len()
                    && parsed.walkers == walkers
                    && parsed.steps == steps
                    && parsed.cycles == cycles
                    && parsed.tune_ids == tune_ids
                    && parsed.pools.len() == tune_ids.len()
                {
                    println!(
                        "  Loaded verified manifested calibration pools from {:?}",
                        cache_path
                    );
                    pools = parsed.pools;
                }
            }
        }
    }

    if pools.is_empty() {
        pools = Vec::with_capacity(tune_ids.len());
        for (idx, pdb_id) in tune_ids.iter().enumerate() {
            let mut case_dir = data_dir.join(pdb_id);
            if !case_dir.exists() && data_dir.join("inputs").join(pdb_id).exists() {
                case_dir = data_dir.join("inputs").join(pdb_id);
            } else if !case_dir.exists() && data_dir.join("cases").join(pdb_id).exists() {
                case_dir = data_dir.join("cases").join(pdb_id);
            }
            let rec_pdb = if case_dir.join("receptor.pdbqt").exists() {
                case_dir.join("receptor.pdbqt")
            } else if case_dir.join("reseptor_hazirlanmis.pdb").exists() {
                case_dir.join("reseptor_hazirlanmis.pdb")
            } else if case_dir.join("receptor.pdb").exists() {
                case_dir.join("receptor.pdb")
            } else {
                case_dir.join("docking_girdileri/receptor.pdb")
            };
            let query_sdf = if case_dir.join("query.sdf").exists() {
                case_dir.join("query.sdf")
            } else if case_dir.join("docking_girdileri/query.sdf").exists() {
                case_dir.join("docking_girdileri/query.sdf")
            } else {
                case_dir.join("sorgu_ligand.sdf")
            };
            let box_json = if case_dir.join("result.json").exists() {
                case_dir.join("result.json")
            } else if case_dir.join("box.json").exists() {
                case_dir.join("box.json")
            } else {
                case_dir.join("docking_girdileri/box.json")
            };
            let crystal_sdf = if case_dir.join("reference_ligand.sdf").exists() {
                case_dir.join("reference_ligand.sdf")
            } else if case_dir.join("kristal_ligand.sdf").exists() {
                case_dir.join("kristal_ligand.sdf")
            } else {
                case_dir.join("referans_cevap/kristal_ligand.sdf")
            };

            let box_spec = load_box_json(&box_json)?;
            let pocket_center = box_spec.center;
            let box_size = box_spec.size;
            let raw_pocket_radius = 0.5 * box_size[0].max(box_size[1]).max(box_size[2]);

            let mut rec_topo = load_receptor_pocket_from_pdb(&rec_pdb, &pocket_center, 12.0, true)?;
            let lig_topo = load_ligand_from_sdf(&query_sdf)?;
            let crys_topo = load_ligand_from_sdf(&crystal_sdf)?;

            let has_catalytic_metal = rec_topo.has_catalytic_metal_near(&pocket_center, 10.0);
            let effective_radius = if !has_catalytic_metal {
                let adaptive_cutoff =
                    compute_adaptive_pocket_cutoff(&box_size, 12.0, Some(&lig_topo));
                if adaptive_cutoff > 12.0 + 1e-4 {
                    rec_topo = load_receptor_pocket_from_pdb(
                        &rec_pdb,
                        &pocket_center,
                        adaptive_cutoff,
                        true,
                    )?;
                }
                compute_adaptive_pocket_radius(raw_pocket_radius, Some(&lig_topo))
            } else {
                if lig_topo.num_atoms() >= 40 {
                    rec_topo =
                        load_receptor_pocket_from_pdb(&rec_pdb, &pocket_center, 12.05, true)?;
                }
                raw_pocket_radius.min(9.5)
            };

            let (poses, energies, _q_states, scoring_fn, hotspots, hotspot_clusters, _, _, _) =
                engine.dock_pool(&rec_topo, &lig_topo, pocket_center, effective_radius);

            let all_feats = CandidatePoolReranker::extract_pool_features_with_energies(
                &poses,
                Some(&energies),
                &scoring_fn,
                pocket_center,
                &hotspots,
                &hotspot_clusters,
            );
            let mut pose_feats = Vec::with_capacity(poses.len());
            for (pose, feats) in poses.iter().zip(all_feats.into_iter()) {
                let rmsd = compute_symmetry_rmsd(pose, &lig_topo, &crys_topo.coords_ref, &crys_topo);
                pose_feats.push(CalibPoseFeatures { rmsd, feats });
            }

            let m = poses.len();
            let mut pair_rmsd_lt_cutoff = vec![vec![false; m]; m];
            let cut = opt_cfg.rmsd_cluster_cutoff;
            for p1 in 0..m {
                for p2 in (p1 + 1)..m {
                    let n = poses[p1].len().max(1) as f64;
                    let sum_sq: f64 = poses[p1]
                        .iter()
                        .zip(poses[p2].iter())
                        .map(|(&a, &b)| {
                            let d = sub3(a, b);
                            dot3(d, d)
                        })
                        .sum();
                    let r = (sum_sq / n).sqrt();
                    if r < cut {
                        pair_rmsd_lt_cutoff[p1][p2] = true;
                        pair_rmsd_lt_cutoff[p2][p1] = true;
                    }
                }
            }

            let pool_best = pose_feats
                .iter()
                .map(|p| p.rmsd)
                .fold(99.9_f64, f64::min);
            if (idx + 1) % 10 == 0 || idx + 1 == tune_ids.len() {
                println!(
                    "  Cached [{:03}/{}] {} | PoolSize={:2} | PoolBestRMSD={:.2} A",
                    idx + 1,
                    tune_ids.len(),
                    pdb_id,
                    m,
                    pool_best
                );
            }

            pools.push(CalibComplexPool {
                poses: pose_feats,
                pair_rmsd_lt_cutoff,
            });
        }

        let cache_obj = CalibPoolCacheFile {
            engine_version: ENGINE_CALIB_TAG.to_string(),
            manifest_hash_hex: manifest_hash_hex.clone(),
            num_cases: tune_ids.len(),
            walkers,
            steps,
            cycles,
            tune_ids: tune_ids.clone(),
            pools: pools.clone(),
        };
        if let Ok(cache_str) = serde_json::to_string(&cache_obj) {
            let _ = fs::write(&cache_path, cache_str);
            println!("  Saved manifested pool cache to {:?}", cache_path);
        }
    }

    let fork12_rw = fork12_anchor_rw();
    let (v060_obj, v060_t1, v060_t5, v060_t10, v060_mean_t1, v060_med_t1) =
        evaluate_calib_pools(&pools, &fork12_rw);

    let (init_obj, init_t1, init_t5, _init_t10, init_mean_t1, init_med_t1) =
        (v060_obj, v060_t1, v060_t5, v060_t10, v060_mean_t1, v060_med_t1);
    println!("--------------------------------------------------------------------------");
    println!(
        "Fork-12 Baseline Reranker | Obj={:.4} | Top-1={}/{} ({:.1}%) | Top-5={}/{} ({:.1}%) | Top-10={}/{} ({:.1}%) | MeanTop1={:.3} A",
        v060_obj,
        v060_t1,
        pools.len(),
        100.0 * (v060_t1 as f64) / (pools.len().max(1) as f64),
        v060_t5,
        pools.len(),
        100.0 * (v060_t5 as f64) / (pools.len().max(1) as f64),
        v060_t10,
        pools.len(),
        100.0 * (v060_t10 as f64) / (pools.len().max(1) as f64),
        v060_mean_t1
    );

    let mut fork12_aug_rw = fork12_rw.clone();
    fork12_aug_rw.w_cluster_pop = -0.05;
    fork12_aug_rw.w_track_consensus = -0.08;
    fork12_aug_rw.w_basin_flatness = -0.04;

    // Coupled 2D parameter pairs for joint diagonal line moves
    let coupled_pairs: [(usize, usize); 12] = [
        (1, 22),  // scale_hbond & w_unsat_polar
        (1, 23),  // scale_hbond & w_hbond_res_diversity
        (3, 22),  // scale_desolv & w_unsat_polar
        (6, 25),  // scale_burial & w_burial_x_hbond
        (6, 24),  // scale_burial & w_contact_tightness
        (7, 26),  // scale_pi & w_burial_x_pi
        (0, 24),  // scale_gauss & w_contact_tightness
        (9, 23),  // w_polar_sat & w_hbond_res_diversity
        (16, 17), // r_box0 & w_box
        (20, 21), // r_cl0 & w_cl
        (27, 28), // w_cluster_pop & w_track_consensus
        (27, 29), // w_cluster_pop & w_basin_flatness
    ];

    let subspace_new5: [usize; 8] = [22, 23, 24, 25, 26, 27, 28, 29];
    let subspace_polar: [usize; 8] = [1, 3, 8, 9, 11, 22, 23, 25];
    let subspace_vdw_pi: [usize; 8] = [0, 2, 4, 6, 7, 12, 24, 26];
    let subspace_conf_rep: [usize; 11] = [5, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21];

    let optimize_on_subset = |sub_pools: &[CalibComplexPool],
                              n_restarts: usize,
                              seed: u64,
                              verbose: bool|
     -> [f64; NUM_RW_PARAMS] {
        let mut b_vec = rw_to_vec(&fork12_rw);
        let mut b_obj = evaluate_calib_pools(sub_pools, &fork12_rw).0;
        for cand_rw in [&fork12_rw, &fork12_aug_rw, &PoolRerankerWeights::default()] {
            let (c_obj, _, _, _, _, _) = evaluate_calib_pools(sub_pools, cand_rw);
            if c_obj > b_obj {
                b_obj = c_obj;
                b_vec = rw_to_vec(cand_rw);
            }
        }

        // Phase 0: Subspace optimization of new terms
        let (v_nm5, obj_nm5) =
            nelder_mead_subspace_search(sub_pools, &b_vec, &subspace_new5, 0.35, 40);
        if obj_nm5 > b_obj + 1e-7 {
            b_obj = obj_nm5;
            b_vec = v_nm5;
        }
        for &mult in &[1.0, 0.5, 0.25, 0.10] {
            for _pass in 0..4 {
                for &d in &subspace_new5 {
                    let delta = mult * STEP_SCALES[d];
                    for &sgn in &[-1.0, 1.0, -2.0, 2.0] {
                        let mut trial = b_vec;
                        trial[d] += sgn * delta;
                        let trial_rw = vec_to_rw(&trial);
                        let (tobj, _, _, _, _, _) = evaluate_calib_pools(sub_pools, &trial_rw);
                        if tobj > b_obj + 1e-7 {
                            b_obj = tobj;
                            b_vec = rw_to_vec(&trial_rw);
                        }
                    }
                }
            }
        }
        if verbose {
            let (_, bt1, bt5, bt10, bmean, bmed) =
                evaluate_calib_pools(sub_pools, &vec_to_rw(&b_vec));
            println!(
                "  [Phase0 NewTerms] Obj={:.4} | Top-1={}/{} ({:.1}%) | Top-5={}/{} ({:.1}%) | Top-10={}/{} | Mean={:.3} A (Med={:.3} A)",
                b_obj,
                bt1,
                sub_pools.len(),
                100.0 * (bt1 as f64) / (sub_pools.len().max(1) as f64),
                bt5,
                sub_pools.len(),
                100.0 * (bt5 as f64) / (sub_pools.len().max(1) as f64),
                bt10,
                sub_pools.len(),
                bmean,
                bmed
            );
        }

        let mut rng = DeterministicRng::new(seed);
        for restart in 0..n_restarts {
            let mut cur_vec = match restart {
                0 => b_vec,
                1 => rw_to_vec(&fork12_aug_rw),
                2 => rw_to_vec(&fork12_rw),
                _ => {
                    let mut v = b_vec;
                    let noise_scale = if restart < n_restarts / 3 {
                        0.55
                    } else if restart < (2 * n_restarts) / 3 {
                        0.30
                    } else {
                        0.14
                    };
                    for d in 0..NUM_RW_PARAMS {
                        if rng.next_f64() < 0.35 {
                            v[d] += noise_scale * STEP_SCALES[d] * rng.randn();
                        }
                    }
                    rw_to_vec(&vec_to_rw(&v))
                }
            };

            if restart < 24 || restart % 3 == 0 {
                let step_nm = if restart < 24 { 0.40 } else { 0.20 };
                let (v0, _) =
                    nelder_mead_subspace_search(sub_pools, &cur_vec, &subspace_new5, step_nm, 24);
                let (v1, _) =
                    nelder_mead_subspace_search(sub_pools, &v0, &subspace_polar, step_nm, 24);
                let (v2, _) =
                    nelder_mead_subspace_search(sub_pools, &v1, &subspace_vdw_pi, step_nm, 24);
                let (v3, _) =
                    nelder_mead_subspace_search(sub_pools, &v2, &subspace_conf_rep, step_nm, 24);
                cur_vec = v3;
            }

            let mut cur_obj = evaluate_calib_pools(sub_pools, &vec_to_rw(&cur_vec)).0;
            for &mult in &[1.0, 0.5, 0.25, 0.10] {
                let mut improved = true;
                let mut passes = 0;
                while improved && passes < 4 {
                    improved = false;
                    passes += 1;
                    for d in 0..NUM_RW_PARAMS {
                        let delta = mult * STEP_SCALES[d];
                        for &sgn in &[-1.0, 1.0, -2.0, 2.0] {
                            let mut trial = cur_vec;
                            trial[d] += sgn * delta;
                            let trial_rw = vec_to_rw(&trial);
                            let (tobj, _, _, _, _, _) = evaluate_calib_pools(sub_pools, &trial_rw);
                            if tobj > cur_obj + 1e-7 {
                                cur_obj = tobj;
                                cur_vec = rw_to_vec(&trial_rw);
                                improved = true;
                            }
                        }
                    }
                    for &(d1, d2) in &coupled_pairs {
                        let delta1 = 0.75 * mult * STEP_SCALES[d1];
                        let delta2 = 0.75 * mult * STEP_SCALES[d2];
                        for &(s1, s2) in &[(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
                            let mut trial = cur_vec;
                            trial[d1] += s1 * delta1;
                            trial[d2] += s2 * delta2;
                            let trial_rw = vec_to_rw(&trial);
                            let (tobj, _, _, _, _, _) = evaluate_calib_pools(sub_pools, &trial_rw);
                            if tobj > cur_obj + 1e-7 {
                                cur_obj = tobj;
                                cur_vec = rw_to_vec(&trial_rw);
                                improved = true;
                            }
                        }
                    }
                }
            }

            if cur_obj > b_obj + 1e-7 {
                b_obj = cur_obj;
                b_vec = cur_vec;
                if verbose {
                    let (_, bt1, bt5, bt10, bmean, bmed) =
                        evaluate_calib_pools(sub_pools, &vec_to_rw(&b_vec));
                    println!(
                        "  [Restart {:02}] Improved Obj={:.4} | Top-1={}/{} ({:.1}%) | Top-5={}/{} ({:.1}%) | Top-10={}/{} | Mean={:.3} A (Med={:.3} A)",
                        restart,
                        b_obj,
                        bt1,
                        sub_pools.len(),
                        100.0 * (bt1 as f64) / (sub_pools.len().max(1) as f64),
                        bt5,
                        sub_pools.len(),
                        100.0 * (bt5 as f64) / (sub_pools.len().max(1) as f64),
                        bt10,
                        sub_pools.len(),
                        bmean,
                        bmed
                    );
                }
            }
        }
        b_vec
    };

    // True 5-Fold Out-of-Fold (OOF) Cross-Validation
    println!("--------------------------------------------------------------------------");
    println!("Running True 5-Fold Out-of-Fold (OOF) Cross-Validation on {} Complexes...", pools.len());
    let mut oof_t1 = 0usize;
    let mut oof_t5 = 0usize;
    let mut oof_t10 = 0usize;
    let mut oof_weighted_mean_t1 = 0.0_f64;
    let mut fold_vecs: Vec<[f64; NUM_RW_PARAMS]> = Vec::with_capacity(5);

    for fold_k in 0..5 {
        let mut train_pools = Vec::new();
        let mut val_pools = Vec::new();
        for (idx, p) in pools.iter().enumerate() {
            if idx % 5 == fold_k {
                val_pools.push(p.clone());
            } else {
                train_pools.push(p.clone());
            }
        }
        let w_fold = optimize_on_subset(&train_pools, 24, 20261103 + (fold_k as u64) * 101, false);
        let rw_fold = vec_to_rw(&w_fold);
        let (_, tr_t1, tr_t5, _, _, _) = evaluate_calib_pools(&train_pools, &rw_fold);
        let (_, vl_t1, vl_t5, vl_t10, vl_mean, _) = evaluate_calib_pools(&val_pools, &rw_fold);
        oof_t1 += vl_t1;
        oof_t5 += vl_t5;
        oof_t10 += vl_t10;
        oof_weighted_mean_t1 += vl_mean * (val_pools.len() as f64);
        fold_vecs.push(w_fold);
        println!(
            "  [Fold {}/5] Train Top-1={}/{} ({:.1}%), Top-5={}/{} | Held-Out OOF Top-1={}/{} ({:.1}%), Top-5={}/{} ({:.1}%), MeanRMSD={:.3} A",
            fold_k + 1,
            tr_t1,
            train_pools.len(),
            100.0 * (tr_t1 as f64) / (train_pools.len().max(1) as f64),
            tr_t5,
            train_pools.len(),
            vl_t1,
            val_pools.len(),
            100.0 * (vl_t1 as f64) / (val_pools.len().max(1) as f64),
            vl_t5,
            val_pools.len(),
            100.0 * (vl_t5 as f64) / (val_pools.len().max(1) as f64),
            vl_mean
        );
    }

    let n_total_f = pools.len().max(1) as f64;
    let oof_t1_rate = (oof_t1 as f64) / n_total_f;
    let oof_t5_rate = (oof_t5 as f64) / n_total_f;
    let oof_t10_rate = (oof_t10 as f64) / n_total_f;
    let oof_mean_t1 = oof_weighted_mean_t1 / n_total_f;
    println!(
        "5-Fold OOF Summary | OOF Top-1={}/{} ({:.1}%) | OOF Top-5={}/{} ({:.1}%) | OOF Top-10={}/{} ({:.1}%) | OOF MeanTop1={:.3} A",
        oof_t1,
        pools.len(),
        100.0 * oof_t1_rate,
        oof_t5,
        pools.len(),
        100.0 * oof_t5_rate,
        oof_t10,
        pools.len(),
        100.0 * oof_t10_rate,
        oof_mean_t1
    );
    println!("--------------------------------------------------------------------------");

    // Full-tune calibration on all training pools (plus checking fold-consensus mean vector)
    let mut best_vec = optimize_on_subset(&pools, 96, 20261103, true);
    let best_obj = evaluate_calib_pools(&pools, &vec_to_rw(&best_vec)).0;

    let mut fold_mean_vec = [0.0_f64; NUM_RW_PARAMS];
    for fv in &fold_vecs {
        for d in 0..NUM_RW_PARAMS {
            fold_mean_vec[d] += fv[d] / (fold_vecs.len() as f64);
        }
    }
    let fold_mean_rw = vec_to_rw(&fold_mean_vec);
    let (fm_obj, _, _, _, _, _) = evaluate_calib_pools(&pools, &fold_mean_rw);
    if fm_obj > best_obj {
        best_vec = rw_to_vec(&fold_mean_rw);
    }

    let best_rw = vec_to_rw(&best_vec);
    let (final_obj, final_t1, final_t5, final_t10, final_mean_t1, final_med_t1) =
        evaluate_calib_pools(&pools, &best_rw);
    println!("--------------------------------------------------------------------------");
    println!(
        "Calibrated Pool Reranker | Obj={:.4} | Top-1={}/{} ({:.1}%) | Top-5={}/{} ({:.1}%) | Top-10={}/{} ({:.1}%) | MeanTop1={:.3} A (Median={:.3} A)",
        final_obj,
        final_t1,
        pools.len(),
        100.0 * (final_t1 as f64) / n_total_f,
        final_t5,
        pools.len(),
        100.0 * (final_t5 as f64) / n_total_f,
        final_t10,
        pools.len(),
        100.0 * (final_t10 as f64) / n_total_f,
        final_mean_t1,
        final_med_t1
    );
    println!("==========================================================================");

    let cal_sw = ScoringWeights::default();
    let payload = serde_json::json!({
        "calibrated_weights": cal_sw,
        "pool_reranker_weights": best_rw,
        "calibration_metadata": {
            "timestamp_utc": "20261103T220000Z",
            "dataset": "prepared_pb1/motorB/tune_ids",
            "method": "hybrid_pairwise_ranknet_nelder_mead_l2_true_5fold_oof_v100",
            "manifest_hash_hex": manifest_hash_hex,
            "num_training_complexes": pools.len(),
            "v060_baseline_top1_rate_2A": round3((v060_t1 as f64) / n_total_f),
            "initial_objective": round3(init_obj),
            "final_objective": round3(final_obj),
            "initial_top1_rate_2A": round3((init_t1 as f64) / n_total_f),
            "final_top1_rate_2A": round3((final_t1 as f64) / n_total_f),
            "initial_top5_rate_2A": round3((init_t5 as f64) / n_total_f),
            "final_top5_rate_2A": round3((final_t5 as f64) / n_total_f),
            "final_top10_rate_2A": round3((final_t10 as f64) / n_total_f),
            "initial_mean_top1_rmsd_A": round3(init_mean_t1),
            "final_mean_top1_rmsd_A": round3(final_mean_t1),
            "initial_median_top1_rmsd_A": round3(init_med_t1),
            "final_median_top1_rmsd_A": round3(final_med_t1),
            "oof_5fold_top1_rate_2A": round3(oof_t1_rate),
            "oof_5fold_top5_rate_2A": round3(oof_t5_rate),
            "oof_5fold_top10_rate_2A": round3(oof_t10_rate),
            "oof_5fold_mean_top1_rmsd_A": round3(oof_mean_t1)
        }
    });

    if let Some(parent) = out_json.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let json_str = serde_json::to_string_pretty(&payload)
        .map_err(|e| format!("Failed to serialize calibrated_weights.json: {}", e))?;
    fs::write(&out_json, json_str)
        .map_err(|e| format!("Failed to write {:?}: {}", out_json, e))?;
    println!("Saved calibrated weights to {:?}", out_json);

    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        std::process::exit(1);
    }

    let result = if args[0] == "benchmark" {
        run_benchmark(&args[1..])
    } else if args[0] == "calibrate" {
        run_calibrate(&args[1..])
    } else if args[0] == "dock" || args[0] == "dock-case" {
        run_single_dock(&args[1..])
    } else {
        run_single_dock(&args)
    };

    if let Err(e) = result {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
