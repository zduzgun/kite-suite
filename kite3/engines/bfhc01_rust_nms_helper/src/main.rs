use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use kite3::io::{load_ligand_from_sdf, write_poses_to_sdf_with_rerank};
use kite3::native_s03_parity_and_validator::{
    centroid_distance, compute_centroid, PoseFailurePolicy, PrecomputedLigandSymmetryPlan,
    RealNativePreNmsTraceArchive, RealPreNmsUnionCandidate,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSpecEntry {
    pub job_id: String,
    pub complex_id: String,
    pub seed: u64,
    pub arm_id: String,
    pub query_sdf_path: String,
    pub trace_json_path: String,
    pub native_top10_sdf_path: String,
    pub out_job_dir: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GninaJobScores {
    pub pdb_id: String,
    pub seed: u64,
    pub n_pool_poses: usize,
    pub vina_affinities: Vec<f64>,
    pub cnn_scores: Vec<f64>,
    pub cnn_affinities: Vec<f64>,
    pub cnn_variances: Vec<f64>,
    pub gnina_wall_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoolPoseIndexEntry {
    pub pool_conformer_idx: usize,
    pub pose_id: String,
    pub pre_nms_union_idx: usize,
    pub selector_score_units: f64,
    pub traj_energy_kcal_mol: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct B1B2JobMeta {
    pub job_id: String,
    pub pdb_id: String,
    pub seed: u64,
    pub arm_id: String,
    pub n_pool_poses: usize,
    pub b1_top10_pose_ids: Vec<String>,
    pub native_top10_pose_ids: Vec<String>,
    pub b1_matches_native_pose_ids_exact: bool,
    pub b1_v2000_molblocks_match_native_exact: bool,
    pub b1_sdf_full_bytes_match_native: bool,
    pub b1_top1_pose_id: String,
    pub b1_top1_score_units: f64,
    pub b2_top10_pose_ids: Vec<String>,
    pub b2_top1_pose_id: String,
    pub b2_top1_traj_e: f64,
    pub pool_index_map: Vec<PoolPoseIndexEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct B3JobMeta {
    pub job_id: String,
    pub pdb_id: String,
    pub seed: u64,
    pub arm_id: String,
    pub n_pool_poses: usize,
    pub b3_top10_pose_ids: Vec<String>,
    pub b3_top10_pool_indices: Vec<usize>,
    pub b3_top10_pre_nms_union_indices: Vec<usize>,
    pub b3_top10_cnnscores: Vec<f64>,
    pub b3_top10_cnnaffinities: Vec<f64>,
    pub b3_top10_vina_affinities: Vec<f64>,
    pub b3_top1_pose_id: String,
    pub b3_top1_pool_idx: usize,
    pub b3_top1_pre_nms_union_idx: usize,
    pub b3_top1_cnnscore: f64,
    pub b3_top1_cnnaffinity: f64,
    pub b3_top1_vina_affinity: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrepareVerifyReport {
    pub total_jobs: usize,
    pub b1_exact_pose_id_matches: usize,
    pub b1_pose_id_mismatches: usize,
    pub v2000_molblock_exact_matches: usize,
    pub v2000_molblock_mismatches: usize,
    pub b1_exact_full_sdf_matches: usize,
    pub total_pool_poses: usize,
    pub total_top10_poses_checked: usize,
    pub elapsed_sec: f64,
    pub mismatched_jobs: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SelectB3Report {
    pub status: String,
    pub total_jobs: usize,
    pub total_top10_poses_written: usize,
    pub elapsed_sec: f64,
}

fn extract_v2000_molblocks_up_to_m_end(sdf_text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    for raw_block in sdf_text.split("$$$$") {
        if raw_block.trim().is_empty() {
            continue;
        }
        let mut kept = Vec::new();
        let mut started = false;
        for (idx, line) in raw_block.lines().enumerate() {
            if idx == 3 || line.contains("V2000") {
                started = true;
            }
            if started {
                kept.push(line.trim_end().to_string());
                if line.starts_with("M  END") {
                    break;
                }
            }
        }
        blocks.push(kept.join("\n"));
    }
    blocks
}

fn filter_active_candidates(
    archive: &RealNativePreNmsTraceArchive,
    sym_plan: &PrecomputedLigandSymmetryPlan,
) -> Result<Vec<RealPreNmsUnionCandidate>, String> {
    let cfg = archive.frozen_config;
    let mut active_candidates = Vec::with_capacity(archive.pre_nms_candidates.len());
    for (c_idx, cand) in archive.pre_nms_candidates.iter().enumerate() {
        if cand.heavy_coords.len() != sym_plan.num_atoms {
            return Err(format!(
                "PoseAtomCountMismatch on candidate[{c_idx}] '{}'",
                cand.pose_id
            ));
        }
        match sym_plan.validate_pose_upfront(&cand.heavy_coords) {
            Ok(()) => active_candidates.push(cand.clone()),
            Err(err) => match cfg.pose_failure_policy {
                PoseFailurePolicy::StrictAbortPoolOnAnyMalformedPose => {
                    return Err(format!(
                        "UpfrontCandidatePoseValidationError on '{}': {:?}",
                        cand.pose_id, err
                    ));
                }
                PoseFailurePolicy::QuarantineMalformedPoseWithAuditCounter => {}
            },
        }
    }
    if active_candidates.is_empty() {
        return Err("AllCandidatePosesQuarantinedInPool".to_string());
    }
    Ok(active_candidates)
}

/// Runs the exact native S03 / C1 greedy 0.25 A union dedup + 1.50 A greedy symmetry NMS
/// (`native_s03_parity_and_validator.rs` lines 2255-2398) for an arbitrary per-candidate scalar
/// score vector (ascending; tie-broken deterministically by `pre_nms_union_idx` ascending).
fn run_exact_native_nms(
    active_candidates: &[RealPreNmsUnionCandidate],
    scores_ascending: &[f64],
    archive: &RealNativePreNmsTraceArchive,
    sym_plan: &PrecomputedLigandSymmetryPlan,
) -> Result<Vec<usize>, String> {
    let n_cands = active_candidates.len();
    if scores_ascending.len() != n_cands {
        return Err(format!(
            "ScoreVectorLengthMismatch: scores={} candidates={}",
            scores_ascending.len(),
            n_cands
        ));
    }
    for (i, &s) in scores_ascending.iter().enumerate() {
        if !s.is_finite() {
            return Err(format!("NonFiniteScoreAtCandidate[{i}]: {s}"));
        }
    }
    let cfg = archive.frozen_config;
    let mut order: Vec<usize> = (0..n_cands).collect();
    order.sort_by(|&a, &b| {
        scores_ascending[a]
            .total_cmp(&scores_ascending[b])
            .then_with(|| {
                active_candidates[a]
                    .pre_nms_union_idx
                    .cmp(&active_candidates[b].pre_nms_union_idx)
            })
    });

    let mut dedup_kept: Vec<usize> = Vec::with_capacity(n_cands);
    let mut nms_kept: Vec<usize> = Vec::with_capacity(cfg.max_output_poses);

    for &idx in &order {
        let pose_i = &active_candidates[idx].heavy_coords;
        let cent_i = compute_centroid(pose_i);

        // Step 5a: 0.25 A union deduplication
        let mut is_dup = false;
        for &prev_idx in &dedup_kept {
            let pose_p = &active_candidates[prev_idx].heavy_coords;
            let cent_p = compute_centroid(pose_p);
            if cfg.use_centroid_lower_bound_prefilter
                && centroid_distance(&cent_i, &cent_p) >= cfg.union_dedup_angstrom
            {
                continue;
            }
            let (d, _) = sym_plan
                .d_sym_checked(pose_i, pose_p)
                .map_err(|e| format!("StrictSymmetryRmsdError in union dedup: {e:?}"))?;
            if d < cfg.union_dedup_angstrom {
                is_dup = true;
                break;
            }
        }
        if is_dup {
            continue;
        }
        dedup_kept.push(idx);

        // Step 5b: 1.50 A greedy NMS clustering
        let mut is_supp = false;
        for &kept_idx in &nms_kept {
            let pose_k = &active_candidates[kept_idx].heavy_coords;
            let cent_k = compute_centroid(pose_k);
            if cfg.use_centroid_lower_bound_prefilter
                && centroid_distance(&cent_i, &cent_k) >= cfg.nms_angstrom
            {
                continue;
            }
            let (d, _) = sym_plan
                .d_sym_checked(pose_i, pose_k)
                .map_err(|e| format!("StrictSymmetryRmsdError in NMS: {e:?}"))?;
            if d < cfg.nms_angstrom {
                is_supp = true;
                break;
            }
        }

        if !is_supp && nms_kept.len() < cfg.max_output_poses {
            nms_kept.push(idx);
        }
    }

    if nms_kept.is_empty() {
        return Err("EmptyNmsKeptSelection".to_string());
    }
    Ok(nms_kept)
}

fn process_prepare_job(entry: &JobSpecEntry) -> Result<(usize, usize, bool, bool, bool), String> {
    let q_path = Path::new(&entry.query_sdf_path);
    let trace_path = Path::new(&entry.trace_json_path);
    let native_sdf_path = Path::new(&entry.native_top10_sdf_path);
    let out_job_dir = Path::new(&entry.out_job_dir);

    let topo = load_ligand_from_sdf(q_path)
        .map_err(|e| format!("load_ligand_from_sdf failed on {:?}: {e}", q_path))?;
    let sym_plan = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo, 4096, 4096)
        .map_err(|e| format!("SymPlanError on {}: {e:?}", entry.job_id))?;

    let archive: RealNativePreNmsTraceArchive = serde_json::from_str(
        &fs::read_to_string(trace_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", trace_path))?,
    )
    .map_err(|e| format!("Failed parsing {:?}: {e}", trace_path))?;

    let active = filter_active_candidates(&archive, &sym_plan)?;
    let n_pool = active.len();

    fs::create_dir_all(out_job_dir)
        .map_err(|e| format!("Failed creating {:?}: {e}", out_job_dir))?;

    let pool_coords: Vec<Vec<[f64; 3]>> = active.iter().map(|c| c.heavy_coords.clone()).collect();
    let pool_energies: Vec<f64> = active
        .iter()
        .map(|c| c.score_components.traj_energy_kcal_mol)
        .collect();
    let pool_rerank: Vec<f64> = active
        .iter()
        .map(|c| c.score_components.total_selector_score_units)
        .collect();
    let pool_sdf_path = out_job_dir.join("pool_poses.sdf");
    write_poses_to_sdf_with_rerank(
        &pool_sdf_path,
        &topo,
        &pool_coords,
        &pool_energies,
        Some(&pool_rerank),
    )?;

    let pool_index_map: Vec<PoolPoseIndexEntry> = active
        .iter()
        .enumerate()
        .map(|(idx, c)| PoolPoseIndexEntry {
            pool_conformer_idx: idx,
            pose_id: c.pose_id.clone(),
            pre_nms_union_idx: c.pre_nms_union_idx,
            selector_score_units: c.score_components.total_selector_score_units,
            traj_energy_kcal_mol: c.score_components.traj_energy_kcal_mol,
        })
        .collect();

    // B1: Native selector parity
    let b1_scores: Vec<f64> = active
        .iter()
        .map(|c| c.score_components.total_selector_score_units)
        .collect();
    let b1_kept = run_exact_native_nms(&active, &b1_scores, &archive, &sym_plan)?;
    let b1_top10_pose_ids: Vec<String> = b1_kept.iter().map(|&i| active[i].pose_id.clone()).collect();
    let b1_coords: Vec<Vec<[f64; 3]>> = b1_kept
        .iter()
        .map(|&i| active[i].heavy_coords.clone())
        .collect();
    let b1_energies: Vec<f64> = b1_kept
        .iter()
        .map(|&i| active[i].score_components.traj_energy_kcal_mol)
        .collect();
    let b1_rerank: Vec<f64> = b1_kept
        .iter()
        .map(|&i| active[i].score_components.total_selector_score_units)
        .collect();
    let b1_sdf_path = out_job_dir.join("b1_poses_top10.sdf");
    write_poses_to_sdf_with_rerank(
        &b1_sdf_path,
        &topo,
        &b1_coords,
        &b1_energies,
        Some(&b1_rerank),
    )?;

    let ids_match = b1_top10_pose_ids == archive.post_nms_top10_pose_ids;
    let b1_sdf_str = fs::read_to_string(&b1_sdf_path).unwrap_or_default();
    let native_sdf_str = fs::read_to_string(native_sdf_path).unwrap_or_default();
    let full_sdf_match = b1_sdf_str == native_sdf_str;
    let b1_blocks = extract_v2000_molblocks_up_to_m_end(&b1_sdf_str);
    let native_blocks = extract_v2000_molblocks_up_to_m_end(&native_sdf_str);
    let molblocks_match = !b1_blocks.is_empty() && b1_blocks == native_blocks;

    // B2: Exact trajectory energy
    let b2_scores: Vec<f64> = active
        .iter()
        .map(|c| c.score_components.traj_energy_kcal_mol)
        .collect();
    let b2_kept = run_exact_native_nms(&active, &b2_scores, &archive, &sym_plan)?;
    let b2_top10_pose_ids: Vec<String> = b2_kept.iter().map(|&i| active[i].pose_id.clone()).collect();
    let b2_coords: Vec<Vec<[f64; 3]>> = b2_kept
        .iter()
        .map(|&i| active[i].heavy_coords.clone())
        .collect();
    let b2_energies: Vec<f64> = b2_kept
        .iter()
        .map(|&i| active[i].score_components.traj_energy_kcal_mol)
        .collect();
    let b2_sdf_path = out_job_dir.join("b2_poses_top10.sdf");
    write_poses_to_sdf_with_rerank(
        &b2_sdf_path,
        &topo,
        &b2_coords,
        &b2_energies,
        Some(&b2_energies),
    )?;

    let meta = B1B2JobMeta {
        job_id: entry.job_id.clone(),
        pdb_id: entry.complex_id.clone(),
        seed: entry.seed,
        arm_id: entry.arm_id.clone(),
        n_pool_poses: n_pool,
        b1_top10_pose_ids,
        native_top10_pose_ids: archive.post_nms_top10_pose_ids.clone(),
        b1_matches_native_pose_ids_exact: ids_match,
        b1_v2000_molblocks_match_native_exact: molblocks_match,
        b1_sdf_full_bytes_match_native: full_sdf_match,
        b1_top1_pose_id: active[b1_kept[0]].pose_id.clone(),
        b1_top1_score_units: active[b1_kept[0]]
            .score_components
            .total_selector_score_units,
        b2_top10_pose_ids,
        b2_top1_pose_id: active[b2_kept[0]].pose_id.clone(),
        b2_top1_traj_e: active[b2_kept[0]].score_components.traj_energy_kcal_mol,
        pool_index_map,
    };
    let meta_json = serde_json::to_string_pretty(&meta).unwrap();
    fs::write(out_job_dir.join("b1_b2_meta.json"), &meta_json)
        .map_err(|e| format!("Failed writing b1_b2_meta.json: {e}"))?;
    fs::write(out_job_dir.join("b1_parity_meta.json"), &meta_json)
        .map_err(|e| format!("Failed writing b1_parity_meta.json: {e}"))?;

    Ok((
        n_pool,
        b1_blocks.len(),
        ids_match,
        molblocks_match,
        full_sdf_match,
    ))
}

fn cmd_prepare_and_verify(jobs_spec_path: &Path, out_verify_json: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let entries: Vec<JobSpecEntry> = serde_json::from_str(
        &fs::read_to_string(jobs_spec_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", jobs_spec_path))?,
    )
    .map_err(|e| format!("Failed parsing {:?}: {e}", jobs_spec_path))?;

    let results: Result<Vec<(String, usize, usize, bool, bool, bool)>, String> = entries
        .par_iter()
        .map(|entry| {
            let (n_pool, n_top10, ids_ok, mol_ok, full_ok) = process_prepare_job(entry)?;
            Ok((entry.job_id.clone(), n_pool, n_top10, ids_ok, mol_ok, full_ok))
        })
        .collect();

    let rows = results?;
    let total_jobs = rows.len();
    let mut b1_exact_pose_id_matches = 0usize;
    let mut b1_pose_id_mismatches = 0usize;
    let mut v2000_molblock_exact_matches = 0usize;
    let mut v2000_molblock_mismatches = 0usize;
    let mut b1_exact_full_sdf_matches = 0usize;
    let mut total_pool_poses = 0usize;
    let mut total_top10_poses_checked = 0usize;
    let mut mismatched_jobs = Vec::new();

    for (jid, n_pool, n_top10, ids_ok, mol_ok, full_ok) in rows {
        total_pool_poses += n_pool;
        total_top10_poses_checked += n_top10;
        if ids_ok {
            b1_exact_pose_id_matches += 1;
        } else {
            b1_pose_id_mismatches += 1;
        }
        if mol_ok {
            v2000_molblock_exact_matches += 1;
        } else {
            v2000_molblock_mismatches += 1;
        }
        if full_ok {
            b1_exact_full_sdf_matches += 1;
        }
        if !ids_ok || !mol_ok {
            mismatched_jobs.push(jid);
        }
    }

    let report = PrepareVerifyReport {
        total_jobs,
        b1_exact_pose_id_matches,
        b1_pose_id_mismatches,
        v2000_molblock_exact_matches,
        v2000_molblock_mismatches,
        b1_exact_full_sdf_matches,
        total_pool_poses,
        total_top10_poses_checked,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        mismatched_jobs,
    };
    let report_json = serde_json::to_string_pretty(&report).unwrap();
    fs::write(out_verify_json, &report_json)
        .map_err(|e| format!("Failed writing {:?}: {e}", out_verify_json))?;
    println!("{report_json}");

    if b1_pose_id_mismatches > 0 || v2000_molblock_mismatches > 0 {
        return Err(format!(
            "B1_PARITY_FAILURE: pose_id_mismatches={b1_pose_id_mismatches}, v2000_molblock_mismatches={v2000_molblock_mismatches}"
        ));
    }
    Ok(())
}

fn process_select_b3_job(entry: &JobSpecEntry) -> Result<usize, String> {
    let q_path = Path::new(&entry.query_sdf_path);
    let trace_path = Path::new(&entry.trace_json_path);
    let out_job_dir = Path::new(&entry.out_job_dir);
    let gnina_scores_path = out_job_dir.join("gnina_scores.json");

    let topo = load_ligand_from_sdf(q_path)
        .map_err(|e| format!("load_ligand_from_sdf failed on {:?}: {e}", q_path))?;
    let sym_plan = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo, 4096, 4096)
        .map_err(|e| format!("SymPlanError on {}: {e:?}", entry.job_id))?;

    let archive: RealNativePreNmsTraceArchive = serde_json::from_str(
        &fs::read_to_string(trace_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", trace_path))?,
    )
    .map_err(|e| format!("Failed parsing {:?}: {e}", trace_path))?;

    let active = filter_active_candidates(&archive, &sym_plan)?;
    let g_scores: GninaJobScores = serde_json::from_str(
        &fs::read_to_string(&gnina_scores_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", gnina_scores_path))?,
    )
    .map_err(|e| format!("Failed parsing {:?}: {e}", gnina_scores_path))?;

    if g_scores.cnn_scores.len() != active.len() {
        return Err(format!(
            "GninaScoreCountMismatch on {}: got {} cnn_scores for {} active candidates",
            entry.job_id,
            g_scores.cnn_scores.len(),
            active.len()
        ));
    }

    // B3 sorts by descending CNNscore == ascending -CNNscore, tie-broken by pre_nms_union_idx ascending
    let b3_scores_asc: Vec<f64> = g_scores.cnn_scores.iter().map(|&s| -s).collect();
    let b3_kept = run_exact_native_nms(&active, &b3_scores_asc, &archive, &sym_plan)?;

    let b3_top10_pose_ids: Vec<String> = b3_kept.iter().map(|&i| active[i].pose_id.clone()).collect();
    let b3_top10_pool_indices: Vec<usize> = b3_kept.clone();
    let b3_top10_pre_nms_union_indices: Vec<usize> =
        b3_kept.iter().map(|&i| active[i].pre_nms_union_idx).collect();
    let b3_top10_cnnscores: Vec<f64> = b3_kept.iter().map(|&i| g_scores.cnn_scores[i]).collect();
    let b3_top10_cnnaffinities: Vec<f64> =
        b3_kept.iter().map(|&i| g_scores.cnn_affinities[i]).collect();
    let b3_top10_vina_affinities: Vec<f64> =
        b3_kept.iter().map(|&i| g_scores.vina_affinities[i]).collect();

    let b3_coords: Vec<Vec<[f64; 3]>> = b3_kept
        .iter()
        .map(|&i| active[i].heavy_coords.clone())
        .collect();
    let b3_energies: Vec<f64> = b3_kept
        .iter()
        .map(|&i| active[i].score_components.traj_energy_kcal_mol)
        .collect();
    let b3_rerank: Vec<f64> = b3_kept.iter().map(|&i| -g_scores.cnn_scores[i]).collect();

    let b3_sdf_path = out_job_dir.join("b3_poses_top10.sdf");
    write_poses_to_sdf_with_rerank(
        &b3_sdf_path,
        &topo,
        &b3_coords,
        &b3_energies,
        Some(&b3_rerank),
    )?;
    let b3_cnn_sdf_path = out_job_dir.join("b3_cnn_poses_top10.sdf");
    fs::copy(&b3_sdf_path, &b3_cnn_sdf_path)
        .map_err(|e| format!("Failed copying b3_cnn_poses_top10.sdf: {e}"))?;

    let top1_idx = b3_kept[0];
    let meta = B3JobMeta {
        job_id: entry.job_id.clone(),
        pdb_id: entry.complex_id.clone(),
        seed: entry.seed,
        arm_id: entry.arm_id.clone(),
        n_pool_poses: active.len(),
        b3_top10_pose_ids,
        b3_top10_pool_indices,
        b3_top10_pre_nms_union_indices,
        b3_top10_cnnscores,
        b3_top10_cnnaffinities,
        b3_top10_vina_affinities,
        b3_top1_pose_id: active[top1_idx].pose_id.clone(),
        b3_top1_pool_idx: top1_idx,
        b3_top1_pre_nms_union_idx: active[top1_idx].pre_nms_union_idx,
        b3_top1_cnnscore: g_scores.cnn_scores[top1_idx],
        b3_top1_cnnaffinity: g_scores.cnn_affinities[top1_idx],
        b3_top1_vina_affinity: g_scores.vina_affinities[top1_idx],
    };
    fs::write(
        out_job_dir.join("b3_meta.json"),
        serde_json::to_string_pretty(&meta).unwrap(),
    )
    .map_err(|e| format!("Failed writing b3_meta.json: {e}"))?;

    Ok(b3_kept.len())
}

fn cmd_select_b3(jobs_spec_path: &Path, out_b3_summary_json: &Path) -> Result<(), String> {
    let t0 = Instant::now();
    let entries: Vec<JobSpecEntry> = serde_json::from_str(
        &fs::read_to_string(jobs_spec_path)
            .map_err(|e| format!("Failed reading {:?}: {e}", jobs_spec_path))?,
    )
    .map_err(|e| format!("Failed parsing {:?}: {e}", jobs_spec_path))?;

    let counts: Result<Vec<usize>, String> = entries
        .par_iter()
        .map(process_select_b3_job)
        .collect();
    let counts = counts?;

    let report = SelectB3Report {
        status: "B3_SELECT_ALL_OK".to_string(),
        total_jobs: entries.len(),
        total_top10_poses_written: counts.iter().sum(),
        elapsed_sec: t0.elapsed().as_secs_f64(),
    };
    let report_json = serde_json::to_string_pretty(&report).unwrap();
    fs::write(out_b3_summary_json, &report_json)
        .map_err(|e| format!("Failed writing {:?}: {e}", out_b3_summary_json))?;
    println!("{report_json}");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!(
            "Usage: bfhc01_rust_nms_helper <prepare-and-verify|select-b3> <jobs_spec.json> <out_report.json>"
        );
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "prepare-and-verify" => {
            cmd_prepare_and_verify(&PathBuf::from(&args[2]), &PathBuf::from(&args[3]))
        }
        "select-b3" => cmd_select_b3(&PathBuf::from(&args[2]), &PathBuf::from(&args[3])),
        other => Err(format!("Unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
