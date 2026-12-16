//! Canonical Boltz-2 GPU Affinity summary parsing and physical-anchor hybrid pose reconciliation.

use serde::Deserialize;

use kite_proto::{
    AffinityMode, ApexRunArtifacts, Boltz2AffinityRunSummary, DockingJobResult, DockingPoseRow,
    HybridConsensusSummary, InteractionKind, PoseAffinityMetrics, PoseOrigin, ScoreBreakdown,
};

use crate::apex::discovery::ResolvedBinary;
use crate::apex::external::clean_display_path;
use crate::apex::prep::PreppedDockingInputs;
use crate::{
    analyze_interactions_on_parsed, compute_rmsd_ub_and_lb, CoreError, ParsedAtom, ParsedComplex,
};

use super::sdf::{parse_sdf_poses, ParsedSdfPose};

#[derive(Debug, Default, Deserialize)]
struct RawPoseMeta {
    #[serde(default)]
    title: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    topology_source: Option<String>,
    #[serde(default, alias = "native_docker_tag")]
    native_score_tag: Option<String>,
    #[serde(default)]
    native_docker_score: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawPoseAffinity {
    #[serde(default)]
    affinity_rank: u32,
    #[serde(default, alias = "input_pose_rank")]
    pose_rank_input: Option<u32>,
    #[serde(default)]
    rmsd_to_anchor_a: Option<f32>,
    #[serde(default)]
    pose_meta: Option<RawPoseMeta>,
    #[serde(default)]
    n_tokens: Option<u32>,
    #[serde(default)]
    n_msa: Option<u32>,
    #[serde(default)]
    msa_source: Option<String>,
    #[serde(default)]
    head1: Option<f32>,
    #[serde(default)]
    head2: Option<f32>,
    #[serde(default)]
    affinity_pred_value: Option<f32>,
    #[serde(default)]
    ranking_score: Option<f32>,
    #[serde(default)]
    prob1: Option<f32>,
    #[serde(default)]
    prob2: Option<f32>,
    #[serde(default)]
    binder_probability: Option<f32>,
    #[serde(default)]
    featurize_ms: Option<f32>,
    #[serde(default)]
    gpu_s: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
struct RawHybridConsensus {
    #[serde(default)]
    basin_cutoff_a: Option<f32>,
    #[serde(default)]
    anchor_input_rank: Option<u32>,
    #[serde(default)]
    anchor_title: Option<String>,
    #[serde(default)]
    anchor_s_rank: Option<f32>,
    #[serde(default)]
    anchor_p_bind: Option<f32>,
    #[serde(default)]
    basin_best_input_rank: Option<u32>,
    #[serde(default)]
    basin_best_title: Option<String>,
    #[serde(default)]
    basin_max_s_rank: Option<f32>,
    #[serde(default)]
    basin_mean_s_rank: Option<f32>,
    #[serde(default)]
    n_poses_in_basin: Option<usize>,
    #[serde(default)]
    distant_rescue_credit: Option<f32>,
    #[serde(default)]
    decoy_inflation_suppressed: Option<f32>,
    #[serde(default)]
    hybrid_s_rank: Option<f32>,
    #[serde(default)]
    hybrid_pk: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawAffinitySummary {
    #[serde(default)]
    affinity_mode: Option<String>,
    #[serde(default)]
    poses_source_file: Option<String>,
    #[serde(default, alias = "device")]
    gpu_device: Option<String>,
    #[serde(default)]
    payload_mb: Option<f32>,
    #[serde(default)]
    cold_ready_s: Option<f32>,
    #[serde(default)]
    vram_used_mib: Option<f32>,
    #[serde(default)]
    n_poses_scored: Option<usize>,
    #[serde(default)]
    msa_source: Option<String>,
    #[serde(default)]
    n_tokens: Option<u32>,
    #[serde(default)]
    n_msa: Option<u32>,
    #[serde(default)]
    hybrid_s_rank: Option<f32>,
    #[serde(default)]
    hybrid_pk: Option<f32>,
    #[serde(default)]
    hybrid_consensus: Option<RawHybridConsensus>,
    #[serde(default)]
    poses: Vec<RawPoseAffinity>,
}

#[derive(Debug, Default)]
struct HybridJsonMeta {
    hybrid_slot: Option<u32>,
    role: Option<String>,
    pool_index: Option<u32>,
    source_engine: Option<String>,
    engine_rank: Option<u32>,
    native_score: Option<f32>,
    cnn_rank: Option<u32>,
    cnn_score: Option<f32>,
    cnn_affinity_pk: Option<f32>,
    rmsd_to_physical_anchor_a: Option<f32>,
}

fn parse_hybrid_json_entries(run_json: Option<&serde_json::Value>) -> Vec<HybridJsonMeta> {
    let Some(arr) = run_json
        .and_then(|v| v.get("hybrid_candidates"))
        .and_then(|v| v.as_array())
    else {
        return Vec::new();
    };
    arr.iter()
        .map(|v| HybridJsonMeta {
            hybrid_slot: v.get("hybrid_slot").and_then(|x| x.as_u64()).map(|n| n as u32),
            role: v
                .get("role")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string()),
            pool_index: v.get("pool_index").and_then(|x| x.as_u64()).map(|n| n as u32),
            source_engine: v
                .get("source_engine")
                .and_then(|x| x.as_str())
                .map(|s| s.to_string()),
            engine_rank: v.get("engine_rank").and_then(|x| x.as_u64()).map(|n| n as u32),
            native_score: v.get("native_score").and_then(|x| x.as_f64()).map(|n| n as f32),
            cnn_rank: v.get("cnn_rank").and_then(|x| x.as_u64()).map(|n| n as u32),
            cnn_score: v.get("cnn_score").and_then(|x| x.as_f64()).map(|n| n as f32),
            cnn_affinity_pk: v
                .get("cnn_affinity_pk")
                .and_then(|x| x.as_f64())
                .map(|n| n as f32),
            rmsd_to_physical_anchor_a: v
                .get("rmsd_to_physical_anchor_a")
                .and_then(|x| x.as_f64())
                .map(|n| n as f32),
        })
        .collect()
}

fn centered_heavy_rmsd_element_checked(
    a_coords: &[f32],
    b_coords: &[f32],
    expected_elems: &[String],
    cand_elems: &[String],
) -> Option<f32> {
    if a_coords.len() != b_coords.len() || a_coords.is_empty() || !a_coords.len().is_multiple_of(3)
    {
        return None;
    }
    let n = a_coords.len() / 3;
    if !cand_elems.is_empty() && cand_elems.len() == expected_elems.len() {
        for (ea, eb) in expected_elems.iter().zip(cand_elems.iter()) {
            if !ea.eq_ignore_ascii_case(eb) {
                return None;
            }
        }
    }
    let mut sum_sq = 0.0_f64;
    for i in 0..n {
        let dx = f64::from(a_coords[i * 3]) - f64::from(b_coords[i * 3]);
        let dy = f64::from(a_coords[i * 3 + 1]) - f64::from(b_coords[i * 3 + 1]);
        let dz = f64::from(a_coords[i * 3 + 2]) - f64::from(b_coords[i * 3 + 2]);
        sum_sq += dx * dx + dy * dy + dz * dz;
    }
    Some((sum_sq / (n as f64)).sqrt() as f32)
}

fn find_matching_pose_index(
    poses: &[DockingPoseRow],
    pool_index: Option<u32>,
    cnn_rank: Option<u32>,
    source_engine: Option<&str>,
    engine_rank: Option<u32>,
    cand_sdf: Option<&ParsedSdfPose>,
    expected_elems: &[String],
) -> Option<usize> {
    if let Some(pidx) = pool_index {
        if let Some(pos) = poses.iter().position(|p| p.pool_index == Some(pidx)) {
            return Some(pos);
        }
    }
    if let (Some(cr), Some(eng), Some(er)) = (cnn_rank, source_engine, engine_rank) {
        if let Some(pos) = poses.iter().position(|p| {
            p.cnn_rank == Some(cr)
                && p.engine_rank == er
                && p.source_engine.eq_ignore_ascii_case(eng)
        }) {
            return Some(pos);
        }
    }
    if let Some(sdf) = cand_sdf {
        let mut best: Option<(usize, f32)> = None;
        for (idx, p) in poses.iter().enumerate() {
            if let Some(rmsd) = centered_heavy_rmsd_element_checked(
                &p.coords_centered,
                &sdf.coords,
                expected_elems,
                &sdf.elements,
            ) {
                if rmsd < 0.05 && best.is_none_or(|(_, br)| rmsd < br) {
                    best = Some((idx, rmsd));
                }
            }
        }
        if let Some((idx, _)) = best {
            return Some(idx);
        }
    }
    None
}

pub(crate) struct AffinityReconcileContext<'a> {
    pub(crate) result: &'a mut DockingJobResult,
    pub(crate) complex: &'a ParsedComplex,
    pub(crate) metals: &'a [ParsedAtom],
    pub(crate) inputs: &'a PreppedDockingInputs,
    pub(crate) affinity_summary_json: &'a str,
    pub(crate) affinity_results_csv: Option<&'a str>,
    pub(crate) hybrid_candidates_sdf: Option<&'a str>,
    pub(crate) run_json: Option<&'a serde_json::Value>,
    pub(crate) default_mode: AffinityMode,
    pub(crate) aff_bin: &'a ResolvedBinary,
}

/// Strictly parses `affinity_summary.json` (or `rescore` JSON output) and reconciles scored poses
/// onto `result.poses` by `pool_index`, `(cnn_rank, source_engine, engine_rank)`, and centered
/// element-checked coordinate RMSD `< 0.05 A` — appending any out-of-top-N hybrid anchors cleanly.
pub(crate) fn reconcile_affinity_onto_result(
    ctx: AffinityReconcileContext<'_>,
) -> Result<(), CoreError> {
    let AffinityReconcileContext {
        result,
        complex,
        metals,
        inputs,
        affinity_summary_json,
        affinity_results_csv,
        hybrid_candidates_sdf,
        run_json,
        default_mode,
        aff_bin,
    } = ctx;

    let raw: RawAffinitySummary = serde_json::from_str(affinity_summary_json.trim()).map_err(|e| {
        CoreError::ExternalBinaryFailed {
            message: format!("invalid Boltz-2 affinity_summary.json output: {e}"),
            detail: Some(affinity_summary_json.chars().take(400).collect()),
        }
    })?;
    if raw.poses.is_empty() {
        return Err(CoreError::ExternalBinaryFailed {
            message: "Boltz-2 GPU Affinity output contained zero scored poses".to_string(),
            detail: None,
        });
    }

    let mode = match raw.affinity_mode.as_deref() {
        Some("standard") => AffinityMode::Standard,
        Some("hybrid") => AffinityMode::Hybrid,
        _ => default_mode,
    };
    let basin_cutoff = raw
        .hybrid_consensus
        .as_ref()
        .and_then(|h| h.basin_cutoff_a)
        .unwrap_or(2.0);
    let poses_source_file = raw
        .poses_source_file
        .clone()
        .unwrap_or_else(|| "poses.sdf".to_string());

    let mut seen_input_ranks = std::collections::BTreeSet::new();
    for (idx, rp) in raw.poses.iter().enumerate() {
        let Some(input_rank) = rp.pose_rank_input.filter(|&r| r >= 1) else {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("Boltz-2 pose[{idx}] missing valid positive pose_rank_input"),
                detail: None,
            });
        };
        if !seen_input_ranks.insert(input_rank) {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("Boltz-2 output contains duplicate pose_rank_input {input_rank}"),
                detail: None,
            });
        }
        let Some(pred_val) = rp.affinity_pred_value.filter(|v| v.is_finite()) else {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("Boltz-2 pose[{idx}] missing finite affinity_pred_value"),
                detail: None,
            });
        };
        if rp.ranking_score.is_none_or(|v| !v.is_finite()) {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("Boltz-2 pose[{idx}] missing finite ranking_score"),
                detail: None,
            });
        }
        let Some(p_bind) = rp.binder_probability.filter(|v| v.is_finite()) else {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("Boltz-2 pose[{idx}] missing finite binder_probability"),
                detail: None,
            });
        };
        if !(-1e-4..=1.0 + 1e-4).contains(&p_bind) {
            return Err(CoreError::ExternalBinaryFailed {
                message: format!("Boltz-2 pose[{idx}] out-of-range binder_probability {p_bind}"),
                detail: None,
            });
        }
        let _ = pred_val;
    }

    // Clear previous rescore annotations and appended hybrid poses before reconciling cleanly.
    result
        .poses
        .retain(|p| p.pose_origin != PoseOrigin::AppendedHybridCandidate);
    result.hybrid_extra_pose_count = 0;
    for row in &mut result.poses {
        row.boltz2_affinity = None;
        row.hybrid_slot = None;
        row.hybrid_role = None;
    }

    let is_hybrid_source = poses_source_file.eq_ignore_ascii_case("hybrid_candidates.sdf")
        || (mode == AffinityMode::Hybrid && hybrid_candidates_sdf.is_some());

    let hybrid_sdf_records: Vec<ParsedSdfPose> = if is_hybrid_source {
        if let Some(sdf_txt) = hybrid_candidates_sdf {
            parse_sdf_poses(sdf_txt, complex.ligand_atoms.len(), complex.centroid)?
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    let hybrid_json_meta = parse_hybrid_json_entries(run_json);

    let expected_elems: Vec<String> = complex
        .ligand_atoms
        .iter()
        .map(|a| a.elem.to_ascii_uppercase())
        .collect();
    let ref_coords = result.poses.first().map(|p| p.coords_centered.clone());
    let crystal_coords = result
        .is_redocking
        .then(|| crate::extract_centered_ligand_coords(&complex.ligand_atoms));
    let n_heavy = complex.ligand_atoms.len().max(1) as f32;

    let mut warnings: Vec<String> = Vec::new();
    let mut physical_anchor_pose_id: Option<u32> = None;
    let mut best_affinity_pose_id: Option<u32> = None;
    let mut best_aff_rank = u32::MAX;
    let mut best_s_rank: Option<f32> = None;
    let mut best_p_bind: Option<f32> = None;

    for rp in &raw.poses {
        let input_rank = rp.pose_rank_input.unwrap_or(1);
        let pred_val = rp.affinity_pred_value.unwrap_or(0.0);
        let s_rank = rp.ranking_score.unwrap_or(0.0);
        let p_bind = rp.binder_probability.unwrap_or(0.0).clamp(0.0, 1.0);
        let est_pk = 6.0 - pred_val;
        let in_basin = rp
            .rmsd_to_anchor_a
            .is_some_and(|r| r <= basin_cutoff + 1e-4);
        let title_opt = rp
            .pose_meta
            .as_ref()
            .map(|m| m.title.clone())
            .filter(|s| !s.is_empty());
        let pose_format = rp
            .pose_meta
            .as_ref()
            .and_then(|m| m.format.clone())
            .filter(|s| !s.is_empty());
        let topology_source = rp
            .pose_meta
            .as_ref()
            .and_then(|m| m.topology_source.clone())
            .filter(|s| !s.is_empty());
        let native_docker_tag = rp
            .pose_meta
            .as_ref()
            .and_then(|m| m.native_score_tag.clone())
            .filter(|s| !s.is_empty());
        let native_docker_score = rp.pose_meta.as_ref().and_then(|m| m.native_docker_score);

        let metrics = PoseAffinityMetrics {
            affinity_rank: rp.affinity_rank,
            input_pose_rank: input_rank,
            s_rank,
            y_hat_log10_um: pred_val,
            est_pk,
            p_bind,
            head1: rp.head1,
            head2: rp.head2,
            prob1: rp.prob1,
            prob2: rp.prob2,
            rmsd_to_anchor_a: rp.rmsd_to_anchor_a,
            in_anchor_basin: in_basin,
            n_tokens: rp.n_tokens,
            n_msa: rp.n_msa,
            msa_source: rp.msa_source.clone(),
            featurize_ms: rp.featurize_ms,
            gpu_s: rp.gpu_s,
            pose_title: title_opt.clone(),
            pose_format,
            topology_source,
            native_docker_tag,
            native_docker_score,
        };

        if rp.affinity_rank > 0 && rp.affinity_rank < best_aff_rank {
            best_aff_rank = rp.affinity_rank;
            best_s_rank = Some(metrics.s_rank);
            best_p_bind = Some(metrics.p_bind);
        }

        if is_hybrid_source {
            let slot = input_rank;
            let slot_idx = (slot as usize).saturating_sub(1);
            let j_meta = hybrid_json_meta
                .iter()
                .find(|m| m.hybrid_slot == Some(slot))
                .or_else(|| hybrid_json_meta.get(slot_idx));
            let sdf_rec = hybrid_sdf_records
                .iter()
                .find(|s| s.hybrid_slot == Some(slot))
                .or_else(|| hybrid_sdf_records.get(slot_idx));

            let pool_index = j_meta
                .and_then(|m| m.pool_index)
                .or_else(|| sdf_rec.and_then(|s| s.pool_index));
            let cnn_rank = j_meta
                .and_then(|m| m.cnn_rank)
                .or_else(|| sdf_rec.and_then(|s| s.cnn_rank));
            let src_engine = j_meta
                .and_then(|m| m.source_engine.as_deref())
                .or_else(|| sdf_rec.and_then(|s| s.src_engine.as_deref()));
            let engine_rank = j_meta
                .and_then(|m| m.engine_rank)
                .or_else(|| sdf_rec.and_then(|s| s.engine_rank));
            let role = j_meta
                .and_then(|m| m.role.clone())
                .or_else(|| sdf_rec.and_then(|s| s.hybrid_role.clone()));
            let source_tag = title_opt.or_else(|| {
                sdf_rec
                    .map(|s| s.title.clone())
                    .filter(|s| !s.is_empty())
            });

            if let Some(matched_idx) = find_matching_pose_index(
                &result.poses,
                pool_index,
                cnn_rank,
                src_engine,
                engine_rank,
                sdf_rec,
                &expected_elems,
            ) {
                let row = &mut result.poses[matched_idx];
                row.hybrid_slot = Some(slot);
                row.hybrid_role = role.clone();
                row.source_pose_tag = source_tag;
                if row.pool_index.is_none() {
                    row.pool_index = pool_index;
                }
                let mut m = metrics.clone();
                if m.rmsd_to_anchor_a.is_none() {
                    m.rmsd_to_anchor_a = sdf_rec.and_then(|s| s.rmsd_to_anchor_a);
                }
                row.boltz2_affinity = Some(m);
                if role.as_deref() == Some("physical_anchor") || slot == 1 {
                    physical_anchor_pose_id = Some(row.pose_id);
                }
                if rp.affinity_rank == 1 {
                    best_affinity_pose_id = Some(row.pose_id);
                }
            } else if let Some(sdf) = sdf_rec {
                let next_pose_id = result
                    .poses
                    .iter()
                    .map(|p| p.pose_id)
                    .max()
                    .unwrap_or(0)
                    + 1;
                let cnn_score = j_meta.and_then(|m| m.cnn_score).or(sdf.cnn_score);
                let cnn_affinity_pk = j_meta.and_then(|m| m.cnn_affinity_pk).or(sdf.cnn_affinity);
                let native_score = j_meta.and_then(|m| m.native_score).or(sdf.energy_score);
                let affinity_kcal = if let Some(pk) =
                    cnn_affinity_pk.filter(|v| v.is_finite() && *v > 0.0)
                {
                    ((-1.364 * pk) * 100.0).round() / 100.0
                } else {
                    native_score.unwrap_or(0.0)
                };
                let (rmsd_lb, rmsd_ub) = match ref_coords.as_deref() {
                    Some(rc) => compute_rmsd_ub_and_lb(rc, &sdf.coords, &complex.ligand_atoms),
                    None => (0.0, 0.0),
                };
                let ligand_efficiency = (((-affinity_kcal) / n_heavy) * 1000.0).round() / 1000.0;
                let hbond_count =
                    analyze_interactions_on_parsed(complex, metals, Some(&sdf.coords))
                        .iter()
                        .filter(|r| r.kind == InteractionKind::HydrogenBond)
                        .count();
                let (crystal_rmsd_angstrom, crystal_rmsd_raw_angstrom) =
                    if let Some(ref c_coords) = crystal_coords {
                        let (sym, raw_r) = crate::compute_crystal_redocking_rmsd(
                            c_coords,
                            &sdf.coords,
                            &complex.ligand_atoms,
                            &inputs.ligand_bonds,
                        );
                        (Some(sym), Some(raw_r))
                    } else {
                        (None, None)
                    };

                result.poses.push(DockingPoseRow {
                    pose_id: next_pose_id,
                    affinity_kcal,
                    rmsd_lb,
                    rmsd_ub,
                    ligand_efficiency,
                    hbond_count,
                    coords_centered: sdf.coords.clone(),
                    source_engine: src_engine.unwrap_or("kite").to_string(),
                    engine_rank: engine_rank.unwrap_or(1),
                    consensus_score: cnn_score.unwrap_or(affinity_kcal),
                    cnn_rank,
                    cnn_score,
                    cnn_affinity_pk,
                    native_score,
                    pool_index,
                    model_scores: sdf.model_scores,
                    model_affinities_pk: None,
                    breakdown: Some(ScoreBreakdown::default()),
                    crystal_rmsd_angstrom,
                    crystal_rmsd_raw_angstrom,
                    is_redock_success: crystal_rmsd_angstrom.map(|r| r < 2.0),
                    pose_origin: PoseOrigin::AppendedHybridCandidate,
                    hybrid_slot: Some(slot),
                    hybrid_role: role.clone(),
                    source_pose_tag: source_tag,
                    boltz2_affinity: Some(metrics.clone()),
                });
                result.hybrid_extra_pose_count += 1;
                if role.as_deref() == Some("physical_anchor") || slot == 1 {
                    physical_anchor_pose_id = Some(next_pose_id);
                }
                if rp.affinity_rank == 1 {
                    best_affinity_pose_id = Some(next_pose_id);
                }
            } else {
                warnings.push(format!(
                    "Unmatched hybrid candidate slot {slot} ({}) could not be located in poses.sdf or hybrid_candidates.sdf",
                    source_tag.unwrap_or_else(|| "unnamed".to_string())
                ));
            }
        } else if let Some(input_idx) = input_rank.checked_sub(1).map(|i| i as usize) {
            if let Some(row) = result.poses.get_mut(input_idx) {
                row.source_pose_tag = title_opt;
                row.boltz2_affinity = Some(metrics.clone());
                if rp.affinity_rank == 1 {
                    best_affinity_pose_id = Some(row.pose_id);
                }
            } else {
                warnings.push(format!(
                    "Affinity pose input_rank={input_rank} exceeds exported pose count {}",
                    result.poses.len()
                ));
            }
        }
    }

    if !is_hybrid_source && physical_anchor_pose_id.is_none() {
        physical_anchor_pose_id = result
            .poses
            .iter()
            .filter(|p| p.boltz2_affinity.is_some())
            .min_by(|a, b| a.affinity_kcal.total_cmp(&b.affinity_kcal))
            .map(|p| p.pose_id);
    }

    result.best_crystal_rmsd_angstrom = result
        .poses
        .iter()
        .filter_map(|p| p.crystal_rmsd_angstrom)
        .reduce(f32::min);

    let cnn_top1_pose_id = result
        .poses
        .iter()
        .find(|p| p.cnn_rank == Some(1))
        .or_else(|| result.poses.first())
        .map(|p| p.pose_id);

    let hybrid_consensus = raw.hybrid_consensus.map(|h| {
        let anchor_title = h.anchor_title.or_else(|| {
            physical_anchor_pose_id
                .and_then(|pid| result.poses.iter().find(|p| p.pose_id == pid))
                .and_then(|p| p.source_pose_tag.clone())
        });
        HybridConsensusSummary {
            anchor_input_rank: h.anchor_input_rank.unwrap_or(1),
            anchor_title,
            anchor_s_rank: h.anchor_s_rank.unwrap_or(0.0),
            anchor_p_bind: h.anchor_p_bind.unwrap_or(0.0),
            basin_cutoff_a: h.basin_cutoff_a.unwrap_or(basin_cutoff),
            n_poses_in_basin: h.n_poses_in_basin.unwrap_or(1),
            basin_max_s_rank: h.basin_max_s_rank.unwrap_or(0.0),
            basin_mean_s_rank: h.basin_mean_s_rank.unwrap_or(0.0),
            basin_best_input_rank: h.basin_best_input_rank,
            basin_best_title: h.basin_best_title,
            hybrid_s_rank: h.hybrid_s_rank.or(raw.hybrid_s_rank).unwrap_or(0.0),
            hybrid_pk: h.hybrid_pk.or(raw.hybrid_pk).unwrap_or(0.0),
            decoy_inflation_suppressed: h.decoy_inflation_suppressed.unwrap_or(0.0),
            distant_rescue_credit: h.distant_rescue_credit.unwrap_or(0.0),
        }
    });

    let first_pose = raw.poses.first();
    result.boltz2_affinity = Some(Boltz2AffinityRunSummary {
        affinity_mode: mode,
        poses_source_file,
        gpu_device: raw
            .gpu_device
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "GPU (unspecified)".to_string()),
        payload_mb: raw.payload_mb.unwrap_or(0.0),
        cold_ready_s: raw.cold_ready_s.unwrap_or(0.0),
        vram_used_mib: raw.vram_used_mib,
        n_poses_scored: raw.n_poses_scored.unwrap_or(raw.poses.len()),
        msa_source: raw
            .msa_source
            .or_else(|| first_pose.and_then(|p| p.msa_source.clone()))
            .unwrap_or_else(|| "query_only_single_seq".to_string()),
        n_tokens: raw
            .n_tokens
            .or_else(|| first_pose.and_then(|p| p.n_tokens))
            .unwrap_or(0),
        n_msa: raw
            .n_msa
            .or_else(|| first_pose.and_then(|p| p.n_msa))
            .unwrap_or(1),
        anchor_radius_a: basin_cutoff,
        hybrid_s_rank: raw
            .hybrid_s_rank
            .or_else(|| hybrid_consensus.as_ref().map(|h| h.hybrid_s_rank)),
        hybrid_pk: raw
            .hybrid_pk
            .or_else(|| hybrid_consensus.as_ref().map(|h| h.hybrid_pk)),
        best_affinity_pose_id,
        physical_anchor_pose_id,
        cnn_top1_pose_id,
        best_s_rank,
        best_p_bind,
        hybrid_consensus,
        binary_path: Some(clean_display_path(&aff_bin.path)),
        binary_version: Some(aff_bin.version.clone()),
        warnings,
    });

    let artifacts = result.artifacts.get_or_insert_with(ApexRunArtifacts::default);
    artifacts.affinity_summary_json = Some(affinity_summary_json.to_string());
    if let Some(csv) = affinity_results_csv {
        artifacts.affinity_results_csv = Some(csv.to_string());
    }
    if let Some(hsdf) = hybrid_candidates_sdf {
        artifacts.hybrid_candidates_sdf = Some(hsdf.to_string());
    }

    let _ = hybrid_json_meta
        .first()
        .and_then(|m| m.rmsd_to_physical_anchor_a);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::apex::discovery::ResolvedBinary;
    use crate::apex::prep::prepare_docking_inputs_from_parts;
    use kite_proto::{ApexBinaryTier, GridBox, PrepConfig};
    use std::path::PathBuf;

    fn test_fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
    }

    #[test]
    fn p003351_hybrid_reconciliation_appends_out_of_top_n_physical_anchor_without_misattribution() {
        let core = crate::StudioCore::new(test_fixtures_dir());
        let bundle = core.load_receptor_bundle("2HYY").expect("2HYY fixture");
        let complex = bundle.complex;
        let metals = crate::formats::aux_metals_to_parsed_atoms(&bundle.aux);
        let inputs = prepare_docking_inputs_from_parts(
            &complex,
            &bundle.aux,
            None,
            None,
            None,
            &GridBox::default(),
            &PrepConfig::default(),
        )
        .expect("prep inputs");

        // Build 10 exported poses in `poses.sdf`: pose_id=1..=10 where cnn_rank = 1..=10
        let c_coords = crate::extract_centered_ligand_coords(&complex.ligand_atoms);
        let shifted_anchor: Vec<f32> = c_coords
            .iter()
            .enumerate()
            .map(|(i, &v)| if i % 3 == 0 { v + 0.85 } else { v })
            .collect();

        let mut poses = Vec::new();
        for rank in 1..=10u32 {
            poses.push(DockingPoseRow {
                pose_id: rank,
                affinity_kcal: -8.0 - (rank as f32) * 0.05,
                source_engine: if rank == 1 { "kite2" } else { "gnina" }.to_string(),
                engine_rank: rank,
                cnn_rank: Some(rank),
                cnn_score: Some(0.95 - (rank as f32) * 0.03),
                cnn_affinity_pk: Some(6.0),
                pool_index: Some(100 + rank),
                coords_centered: c_coords.clone(),
                ..Default::default()
            });
        }

        let mut result = DockingJobResult {
            run_id: 1,
            complex_id: "2HYY".to_string(),
            exported_pose_count: 10,
            poses,
            is_redocking: true,
            ..Default::default()
        };

        // Build hybrid_candidates.sdf with Slot 1 = physical_anchor (qvina2 #1 at cnnRank12, pool_index=42, outside Top-10!)
        // and Slot 2 = cnn_top1 (kite2 #1 at cnnRank1, pool_index=101, inside Top-10)
        let mut slot1_abs = String::new();
        let mut slot2_abs = String::new();
        for (idx, atom) in complex.ligand_atoms.iter().enumerate() {
            let sym = crate::formats::titlecase_element_symbol(&atom.elem);
            slot1_abs.push_str(&format!(
                "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
                f64::from(shifted_anchor[idx * 3]) + complex.centroid[0],
                f64::from(shifted_anchor[idx * 3 + 1]) + complex.centroid[1],
                f64::from(shifted_anchor[idx * 3 + 2]) + complex.centroid[2],
                sym
            ));
            slot2_abs.push_str(&format!(
                "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
                f64::from(c_coords[idx * 3]) + complex.centroid[0],
                f64::from(c_coords[idx * 3 + 1]) + complex.centroid[1],
                f64::from(c_coords[idx * 3 + 2]) + complex.centroid[2],
                sym
            ));
        }
        let n = complex.ligand_atoms.len();
        let hybrid_sdf = format!(
            "HYBRID_Slot_1_physical_anchor_qvina2_1_cnnRank12\n  KITE3\n\n{n:>3}  0  0  0  0  0  0  0  0  0999 V2000\n{slot1_abs}M  END\n>  <KITE3_HYBRID_SLOT>\n1\n\n>  <KITE3_HYBRID_ROLE>\nphysical_anchor\n\n>  <KITE3_SOURCE_ENGINE>\nqvina2\n\n>  <KITE3_ENGINE_RANK>\n1\n\n>  <KITE3_CNN_RANK>\n12\n\n>  <KITE3_NATIVE_SCORE>\n-10.25\n\n$$$$\n\
HYBRID_Slot_2_cnn_top1_kite2_1_cnnRank1\n  KITE3\n\n{n:>3}  0  0  0  0  0  0  0  0  0999 V2000\n{slot2_abs}M  END\n>  <KITE3_HYBRID_SLOT>\n2\n\n>  <KITE3_HYBRID_ROLE>\ncnn_top1\n\n>  <KITE3_SOURCE_ENGINE>\nkite2\n\n>  <KITE3_ENGINE_RANK>\n1\n\n>  <KITE3_CNN_RANK>\n1\n\n>  <CNNscore>\n0.920\n\n>  <CNNaffinity>\n6.800\n\n$$$$\n"
        );

        let run_json = serde_json::json!({
            "hybrid_candidates": [
                {
                    "hybrid_slot": 1,
                    "role": "physical_anchor",
                    "pool_index": 42,
                    "source_engine": "qvina2",
                    "engine_rank": 1,
                    "native_score": -10.25,
                    "cnn_rank": 12,
                    "cnn_score": 0.41,
                    "cnn_affinity_pk": 6.1,
                    "rmsd_to_physical_anchor_a": 0.0
                },
                {
                    "hybrid_slot": 2,
                    "role": "cnn_top1",
                    "pool_index": 101,
                    "source_engine": "kite2",
                    "engine_rank": 1,
                    "native_score": -8.05,
                    "cnn_rank": 1,
                    "cnn_score": 0.92,
                    "cnn_affinity_pk": 6.8,
                    "rmsd_to_physical_anchor_a": 0.85
                }
            ]
        });

        // Notice affinity_summary.json intentionally puts physical_anchor inside cnn_top1_pose (P003351 quirk!)
        let summary_json = serde_json::json!({
            "status": "complete",
            "affinity_mode": "hybrid",
            "poses_source_file": "hybrid_candidates.sdf",
            "gpu_device": "NVIDIA GeForce RTX 4070",
            "payload_mb": 516.9,
            "cold_ready_s": 2.4,
            "vram_used_mib": 2500.0,
            "n_poses_scored": 2,
            "msa_source": "query_only_single_seq",
            "n_tokens": 214,
            "n_msa": 1,
            "cnn_top1_pose": {
                "cnn_rank": 1,
                "title": "HYBRID_Slot_1_physical_anchor_qvina2_1_cnnRank12",
                "s_rank": 1.45,
                "y_hat_log10_uM": -1.45,
                "p_bind": 0.91
            },
            "hybrid_s_rank": 1.38,
            "hybrid_pk": 7.38,
            "hybrid_consensus": {
                "basin_cutoff_a": 2.0,
                "anchor_input_rank": 1,
                "anchor_s_rank": 1.45,
                "anchor_p_bind": 0.91,
                "n_poses_in_basin": 2,
                "basin_max_s_rank": 1.45,
                "basin_mean_s_rank": 1.31,
                "hybrid_s_rank": 1.38,
                "hybrid_pk": 7.38
            },
            "poses": [
                {
                    "affinity_rank": 1,
                    "pose_rank_input": 1,
                    "rmsd_to_anchor_a": 0.0,
                    "pose_meta": { "title": "HYBRID_Slot_1_physical_anchor_qvina2_1_cnnRank12" },
                    "ranking_score": 1.45,
                    "affinity_pred_value": -1.45,
                    "binder_probability": 0.91,
                    "n_tokens": 214,
                    "n_msa": 1,
                    "msa_source": "query_only_single_seq"
                },
                {
                    "affinity_rank": 2,
                    "pose_rank_input": 2,
                    "rmsd_to_anchor_a": 0.85,
                    "pose_meta": { "title": "HYBRID_Slot_2_cnn_top1_kite2_1_cnnRank1" },
                    "ranking_score": 1.18,
                    "affinity_pred_value": -1.18,
                    "binder_probability": 0.82,
                    "n_tokens": 214,
                    "n_msa": 1,
                    "msa_source": "query_only_single_seq"
                }
            ]
        });

        let aff_bin = ResolvedBinary {
            path: PathBuf::from("kite-apex-plus-aff.exe"),
            version: "1.0.0-alpha.4".to_string(),
            profiles: vec![],
            tier: ApexBinaryTier::ApexPlusAffinity,
            supports_apex_plus: true,
            supports_boltz2_affinity: true,
            supports_universal_rescore: true,
        };

        reconcile_affinity_onto_result(AffinityReconcileContext {
            result: &mut result,
            complex: &complex,
            metals: &metals,
            inputs: &inputs,
            affinity_summary_json: &summary_json.to_string(),
            affinity_results_csv: None,
            hybrid_candidates_sdf: Some(&hybrid_sdf),
            run_json: Some(&run_json),
            default_mode: AffinityMode::Hybrid,
            aff_bin: &aff_bin,
        })
        .expect("reconcile succeeds");

        assert_eq!(result.exported_pose_count, 10);
        assert_eq!(result.hybrid_extra_pose_count, 1);
        assert_eq!(result.poses.len(), 11);

        // Pose #1 (cnn_rank == 1) must receive Slot 2 (est_pk = 7.18), NOT Slot 1 (est_pk = 7.45)!
        let p1 = &result.poses[0];
        assert_eq!(p1.pose_id, 1);
        assert_eq!(p1.pose_origin, PoseOrigin::ExportedTopN);
        assert_eq!(p1.hybrid_slot, Some(2));
        assert_eq!(p1.hybrid_role.as_deref(), Some("cnn_top1"));
        assert!((p1.boltz2_affinity.as_ref().unwrap().est_pk - 7.18).abs() < 1e-4);

        // Appended Pose #11 must be the out-of-top-N physical anchor at cnn_rank 12!
        let p11 = &result.poses[10];
        assert_eq!(p11.pose_id, 11);
        assert_eq!(p11.pose_origin, PoseOrigin::AppendedHybridCandidate);
        assert_eq!(p11.source_engine, "qvina2");
        assert_eq!(p11.cnn_rank, Some(12));
        assert_eq!(p11.hybrid_role.as_deref(), Some("physical_anchor"));
        assert!((p11.boltz2_affinity.as_ref().unwrap().est_pk - 7.45).abs() < 1e-4);
        assert_eq!(p11.is_redock_success, Some(true)); // 0.85 A < 2.0 A

        let summary = result.boltz2_affinity.expect("summary attached");
        assert_eq!(summary.physical_anchor_pose_id, Some(11));
        assert_eq!(summary.best_affinity_pose_id, Some(11));
        assert_eq!(summary.cnn_top1_pose_id, Some(1));
        assert!(summary.warnings.is_empty());
    }

    #[test]
    fn rejects_missing_or_malformed_affinity_summary_strictly() {
        let core = crate::StudioCore::new(test_fixtures_dir());
        let bundle = core.load_receptor_bundle("2HYY").expect("2HYY");
        let metals = crate::formats::aux_metals_to_parsed_atoms(&bundle.aux);
        let inputs = prepare_docking_inputs_from_parts(
            &bundle.complex,
            &bundle.aux,
            None,
            None,
            None,
            &GridBox::default(),
            &PrepConfig::default(),
        )
        .unwrap();
        let mut res = DockingJobResult::default();
        let aff_bin = ResolvedBinary {
            path: PathBuf::from("kite-affinity.exe"),
            version: "kite-affinity".to_string(),
            profiles: vec![],
            tier: ApexBinaryTier::AffinityOnly,
            supports_apex_plus: false,
            supports_boltz2_affinity: true,
            supports_universal_rescore: true,
        };
        let err = reconcile_affinity_onto_result(AffinityReconcileContext {
            result: &mut res,
            complex: &bundle.complex,
            metals: &metals,
            inputs: &inputs,
            affinity_summary_json: "{not valid json",
            affinity_results_csv: None,
            hybrid_candidates_sdf: None,
            run_json: None,
            default_mode: AffinityMode::Hybrid,
            aff_bin: &aff_bin,
        })
        .expect_err("malformed affinity summary must fail strictly");
        assert!(err.to_string().contains("affinity_summary.json"));

        let missing_field_json = r#"{"affinity_mode":"standard","poses":[{"affinity_rank":1,"pose_rank_input":1,"ranking_score":0.5,"binder_probability":0.8}]}"#;
        let err_missing = reconcile_affinity_onto_result(AffinityReconcileContext {
            result: &mut res,
            complex: &bundle.complex,
            metals: &metals,
            inputs: &inputs,
            affinity_summary_json: missing_field_json,
            affinity_results_csv: None,
            hybrid_candidates_sdf: None,
            run_json: None,
            default_mode: AffinityMode::Standard,
            aff_bin: &aff_bin,
        })
        .expect_err("missing affinity_pred_value must fail");
        assert!(err_missing.to_string().contains("affinity_pred_value"));

        let zero_rank_json = r#"{"affinity_mode":"standard","poses":[{"affinity_rank":1,"pose_rank_input":0,"ranking_score":0.5,"affinity_pred_value":-0.5,"binder_probability":0.8}]}"#;
        let err_zero = reconcile_affinity_onto_result(AffinityReconcileContext {
            result: &mut res,
            complex: &bundle.complex,
            metals: &metals,
            inputs: &inputs,
            affinity_summary_json: zero_rank_json,
            affinity_results_csv: None,
            hybrid_candidates_sdf: None,
            run_json: None,
            default_mode: AffinityMode::Standard,
            aff_bin: &aff_bin,
        })
        .expect_err("zero pose_rank_input must fail");
        assert!(err_zero.to_string().contains("pose_rank_input"));
    }
}
