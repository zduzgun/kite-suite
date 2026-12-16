//! Parsers assembling complete `DockingJobResult` outputs from an external KITE output directory.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use kite_proto::{
    ApexCitation, ApexPipeline, ApexRunArtifacts, DockingJobResult, DockingPoseRow, GridBox,
    InteractionKind, KiteProfile, ScoreBreakdown,
};

use crate::apex::external::{clean_display_path, profile_cli_name};
use crate::apex::prep::PreppedDockingInputs;
use crate::{
    analyze_interactions_on_parsed, compute_rmsd_ub_and_lb, fnv1a32, CoreError, ParsedAtom,
    ParsedComplex,
};

use super::affinity::{reconcile_affinity_onto_result, AffinityReconcileContext};
use super::csv::parse_results_csv;
use super::sdf::parse_sdf_poses;
use kite_proto::AffinityMode;

#[derive(Default)]
struct RankedPoseTelemetry {
    cnn_rank: Option<u32>,
    cnn_score: Option<f32>,
    cnn_affinity_pk: Option<f32>,
    native_score: Option<f32>,
    pool_index: Option<u32>,
    source_engine: Option<String>,
    engine_rank: Option<u32>,
    model_scores: Option<[f32; 3]>,
    model_affinities_pk: Option<[f32; 3]>,
}

fn parse_ranked_pose_entry(val: &serde_json::Value) -> RankedPoseTelemetry {
    let f = |key: &str| val.get(key).and_then(|v| v.as_f64()).map(|v| v as f32);
    let u = |key: &str| val.get(key).and_then(|v| v.as_u64()).map(|v| v as u32);
    let tri = |map_key: &str| -> Option<[f32; 3]> {
        let obj = val.get(map_key)?.as_object()?;
        let a = obj.get("dense_1_3")?.as_f64()? as f32;
        let b = obj.get("dense_1_3_PT_KD_3")?.as_f64()? as f32;
        let c = obj.get("crossdock_default2018_KD_4")?.as_f64()? as f32;
        Some([a, b, c])
    };
    RankedPoseTelemetry {
        cnn_rank: u("cnn_rank"),
        cnn_score: f("cnn_score"),
        cnn_affinity_pk: f("cnn_affinity_pk"),
        native_score: f("native_score"),
        pool_index: u("pool_index"),
        source_engine: val
            .get("source_engine")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        engine_rank: u("engine_rank"),
        model_scores: tri("model_scores"),
        model_affinities_pk: tri("model_affinities_pk"),
    }
}

fn extract_citations_from_run_json(val: &serde_json::Value) -> Vec<ApexCitation> {
    let mut out = Vec::new();
    let Some(arr) = val.get("citations").and_then(|v| v.as_array()) else {
        return out;
    };
    for item in arr {
        let component = item
            .get("component")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let text = item
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if component.is_empty() && text.is_empty() {
            continue;
        }
        out.push(ApexCitation {
            component,
            doi: item.get("doi").and_then(|v| v.as_str()).map(|s| s.to_string()),
            text,
        });
    }
    out
}

pub(crate) struct ApexOutputParseContext<'a> {
    pub(crate) out_dir: &'a Path,
    pub(crate) pocket_text: String,
    pub(crate) complex: &'a ParsedComplex,
    pub(crate) ligand_id: Option<&'a str>,
    pub(crate) metals: &'a [ParsedAtom],
    pub(crate) inputs: &'a PreppedDockingInputs,
    pub(crate) pipeline: ApexPipeline,
    pub(crate) profile: KiteProfile,
    pub(crate) grid_box: &'a GridBox,
    pub(crate) seed_fallback: u64,
    pub(crate) bin_path: &'a Path,
    pub(crate) bin_version: &'a str,
    pub(crate) elapsed_ms: u64,
    pub(crate) pose_cap: Option<usize>,
    pub(crate) affinity_requested: Option<AffinityMode>,
    pub(crate) resolved_bin: &'a crate::apex::discovery::ResolvedBinary,
}

pub(crate) fn parse_apex_output_directory(
    ctx: ApexOutputParseContext<'_>,
) -> Result<DockingJobResult, CoreError> {
    let ApexOutputParseContext {
        out_dir,
        pocket_text,
        complex,
        ligand_id,
        metals,
        inputs,
        pipeline,
        profile,
        grid_box,
        seed_fallback,
        bin_path,
        bin_version,
        elapsed_ms,
        pose_cap,
        affinity_requested,
        resolved_bin,
    } = ctx;
    let poses_sdf_path = out_dir.join("poses.sdf");
    let sdf_text = fs::read_to_string(&poses_sdf_path).map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("external KITE Apex did not produce poses.sdf: {e}"),
        detail: None,
    })?;
    let parsed_poses = parse_sdf_poses(&sdf_text, complex.ligand_atoms.len(), complex.centroid)?;

    let results_csv_text = fs::read_to_string(out_dir.join("results.csv")).ok();
    let results_txt_text = fs::read_to_string(out_dir.join("results.txt")).ok();
    let complex_top1_pdb = fs::read_to_string(out_dir.join("complex_top1.pdb")).ok();
    let citations_txt = fs::read_to_string(out_dir.join("CITATIONS.txt")).ok();
    let run_json_text = fs::read_to_string(out_dir.join("run.json")).ok();
    let affinity_summary_json_text = fs::read_to_string(out_dir.join("affinity_summary.json")).ok();
    let affinity_results_csv_text = fs::read_to_string(out_dir.join("affinity_results.csv")).ok();
    let hybrid_candidates_sdf_text = fs::read_to_string(out_dir.join("hybrid_candidates.sdf")).ok();

    let run_json_val: Option<serde_json::Value> = run_json_text
        .as_deref()
        .and_then(|t| serde_json::from_str(t).ok());

    let csv_rows = results_csv_text
        .as_deref()
        .map(parse_results_csv)
        .unwrap_or_default();

    let ranked_json_arr = run_json_val
        .as_ref()
        .and_then(|v| v.get("ranked_poses").and_then(|r| r.as_array()));

    let run_engine_fallback = run_json_val
        .as_ref()
        .and_then(|v| v.get("engine").and_then(|e| e.as_str()))
        .map(|s| s.to_string())
        .or_else(|| (pipeline == ApexPipeline::GninaOriginal).then(|| "gnina".to_string()));

    let n_heavy = complex.ligand_atoms.len().max(1) as f32;
    let is_redocking = ligand_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_none()
        && !complex.ligand_atoms.is_empty();
    let crystal_coords =
        is_redocking.then(|| crate::extract_centered_ligand_coords(&complex.ligand_atoms));
    let ref_coords = parsed_poses[0].coords.clone();
    let mut poses = Vec::with_capacity(parsed_poses.len());
    let mut engine_set = Vec::new();

    for (idx, sdf_pose) in parsed_poses.into_iter().enumerate() {
        if pose_cap.is_some_and(|cap| idx >= cap) {
            break;
        }
        let csv_meta = csv_rows.get(idx);
        let ranked_meta = ranked_json_arr
            .and_then(|arr| arr.get(idx))
            .map(parse_ranked_pose_entry)
            .unwrap_or_default();

        let RankedPoseTelemetry {
            cnn_rank: r_cnn_rank,
            cnn_score: r_cnn_score,
            cnn_affinity_pk: r_cnn_pk,
            native_score: r_native,
            pool_index: r_pool_idx,
            source_engine: r_src,
            engine_rank: r_eng_rank,
            model_scores: r_model_scores,
            model_affinities_pk: r_model_pks,
        } = ranked_meta;

        let cnn_score = r_cnn_score
            .or_else(|| csv_meta.and_then(|m| m.cnn_score))
            .or(sdf_pose.cnn_score);
        let cnn_affinity_pk = r_cnn_pk
            .or_else(|| csv_meta.and_then(|m| m.cnn_affinity_pk))
            .or(sdf_pose.cnn_affinity);
        let native_score = r_native
            .or(sdf_pose.energy_score)
            .or_else(|| csv_meta.and_then(|m| m.energy_score));

        let source_engine = r_src
            .or_else(|| csv_meta.and_then(|m| m.source_engine.clone()))
            .or(sdf_pose.src_engine)
            .or_else(|| run_engine_fallback.clone())
            .unwrap_or_else(|| match pipeline {
                ApexPipeline::DockNative => "kite3".to_string(),
                ApexPipeline::GninaOriginal => "gnina".to_string(),
                ApexPipeline::Dock => "kite".to_string(),
                ApexPipeline::AutoDockVina => "vina".to_string(),
            });

        let engine_rank = r_eng_rank
            .or_else(|| csv_meta.and_then(|m| m.engine_rank))
            .or(sdf_pose.engine_rank)
            .unwrap_or((idx as u32) + 1);

        let cnn_rank = r_cnn_rank
            .or(sdf_pose.cnn_rank)
            .or_else(|| cnn_score.map(|_| (idx as u32) + 1));

        let model_scores = r_model_scores
            .or_else(|| csv_meta.and_then(|m| m.model_scores))
            .or(sdf_pose.model_scores);
        let model_affinities_pk = r_model_pks.or_else(|| csv_meta.and_then(|m| m.model_affinities_pk));

        let affinity_kcal = if pipeline == ApexPipeline::DockNative {
            native_score.unwrap_or(0.0)
        } else if let Some(pk) = cnn_affinity_pk.filter(|v| v.is_finite() && *v > 0.0) {
            ((-1.364 * pk) * 100.0).round() / 100.0
        } else {
            native_score.unwrap_or(0.0)
        };
        let consensus_score = cnn_score.unwrap_or(affinity_kcal);

        if !engine_set.contains(&source_engine) {
            engine_set.push(source_engine.clone());
        }

        let (rmsd_lb, rmsd_ub) = if idx == 0 {
            (0.0, 0.0)
        } else {
            compute_rmsd_ub_and_lb(&ref_coords, &sdf_pose.coords, &complex.ligand_atoms)
        };
        let ligand_efficiency = (((-affinity_kcal) / n_heavy) * 1000.0).round() / 1000.0;
        let hbond_count = analyze_interactions_on_parsed(complex, metals, Some(&sdf_pose.coords))
            .iter()
            .filter(|r| r.kind == InteractionKind::HydrogenBond)
            .count();
        let (crystal_rmsd_angstrom, crystal_rmsd_raw_angstrom) =
            if let Some(ref c_coords) = crystal_coords {
                let (sym, raw) = crate::compute_crystal_redocking_rmsd(
                    c_coords,
                    &sdf_pose.coords,
                    &complex.ligand_atoms,
                    &inputs.ligand_bonds,
                );
                (Some(sym), Some(raw))
            } else {
                (None, None)
            };

        poses.push(DockingPoseRow {
            pose_id: (idx as u32) + 1,
            affinity_kcal,
            rmsd_lb,
            rmsd_ub,
            ligand_efficiency,
            hbond_count,
            coords_centered: sdf_pose.coords,
            source_engine,
            engine_rank,
            consensus_score,
            cnn_rank,
            cnn_score,
            cnn_affinity_pk,
            native_score,
            pool_index: r_pool_idx.or(sdf_pose.pool_index),
            model_scores,
            model_affinities_pk,
            breakdown: Some(ScoreBreakdown::default()),
            crystal_rmsd_angstrom,
            crystal_rmsd_raw_angstrom,
            is_redock_success: crystal_rmsd_angstrom.map(|r| r < 2.0),
            ..Default::default()
        });
    }
    let best_crystal_rmsd_angstrom = poses
        .iter()
        .filter_map(|p| p.crystal_rmsd_angstrom)
        .reduce(f32::min);
    let crystal_ligand_res = is_redocking.then(|| complex.summary.ligand_res.clone());

    let mut pool_counts_by_engine: BTreeMap<String, usize> = BTreeMap::new();
    let mut engines_executed = Vec::new();
    let mut cnn_device = String::new();
    let mut cuda_fallback_reason = None;
    let mut cpu_workers = None;
    let mut ligand_torsions = None;
    let mut search_seconds = None;
    let mut cnn_seconds = None;
    let mut scored_pose_count = poses.len();
    let mut exported_pose_count = poses.len();
    let mut seed = seed_fallback;
    let mut citations = Vec::new();

    if let Some(ref val) = run_json_val {
        if let Some(obj) = val.get("pool_pose_counts_by_engine").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(cnt) = v.as_u64() {
                    pool_counts_by_engine.insert(k.clone(), cnt as usize);
                }
            }
        }
        if let Some(arr) = val.get("engines_executed").and_then(|v| v.as_array()) {
            engines_executed = arr
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect();
        }
        if let Some(dev) = val
            .get("cnn_device")
            .or_else(|| val.get("device"))
            .and_then(|v| v.as_str())
        {
            cnn_device = dev.to_string();
        }
        cuda_fallback_reason = val
            .get("cuda_fallback_reason")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        cpu_workers = val
            .get("cpu_workers")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        ligand_torsions = val
            .get("ligand_torsions")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        search_seconds = val.get("search_seconds").and_then(|v| v.as_f64());
        cnn_seconds = val.get("cnn_seconds").and_then(|v| v.as_f64());
        if let Some(cnt) = val
            .get("pose_count")
            .or_else(|| val.get("scored_pose_count"))
            .and_then(|v| v.as_u64())
        {
            scored_pose_count = cnt as usize;
        }
        if let Some(cnt) = val.get("exported_pose_count").and_then(|v| v.as_u64()) {
            exported_pose_count = cnt as usize;
        }
        if let Some(s) = val.get("seed").and_then(|v| v.as_u64()) {
            seed = s;
        }
        citations = extract_citations_from_run_json(val);
    }

    if !engines_executed.is_empty() {
        engine_set = engines_executed;
    }
    if cnn_device.is_empty() {
        cnn_device = "cpu".to_string();
    }

    let top1_cnn_score = poses.first().and_then(|p| p.cnn_score);
    let top1_cnn_affinity_pk = poses.first().and_then(|p| p.cnn_affinity_pk);
    let candidate_pool_size = if !pool_counts_by_engine.is_empty() {
        pool_counts_by_engine.values().sum()
    } else {
        scored_pose_count.max(poses.len())
    };

    let cli_mode = match pipeline {
        ApexPipeline::Dock => profile_cli_name(profile).unwrap_or("apex"),
        ApexPipeline::DockNative => "dock-native",
        ApexPipeline::GninaOriginal => "gnina-original",
        ApexPipeline::AutoDockVina => "vina",
    };
    let compute_backend = match cpu_workers {
        Some(w) => format!("{cnn_device} ({w} CPU workers)"),
        None => cnn_device.clone(),
    };
    let run_id = (fnv1a32(complex.summary.id.as_bytes()) & 0x7fff_ffff).max(1);

    let mut result = DockingJobResult {
        run_id,
        complex_id: complex.summary.id.clone(),
        ligand_id: ligand_id.map(|s| s.to_string()),
        engine_mode: format!("kite-apex:{cli_mode}"),
        pipeline,
        grid_box: grid_box.clone(),
        ligand_centroid: [
            complex.centroid[0] as f32,
            complex.centroid[1] as f32,
            complex.centroid[2] as f32,
        ],
        top1_cnn_score,
        top1_cnn_affinity_pk,
        poses,
        profile,
        scoring_function: kite_proto::ScoringFunction::ApexConsensus,
        compute_backend,
        binary_path: clean_display_path(bin_path),
        binary_version: bin_version.to_string(),
        cnn_device,
        cuda_fallback_reason,
        cpu_workers,
        ligand_torsions,
        seed,
        elapsed_ms,
        search_seconds,
        cnn_seconds,
        candidate_pool_size,
        scored_pose_count,
        exported_pose_count,
        pool_counts_by_engine,
        active_engines: engine_set,
        citations,
        artifacts: Some(ApexRunArtifacts {
            results_txt: results_txt_text,
            results_csv: results_csv_text,
            poses_sdf: Some(sdf_text),
            poses_pdbqt: None,
            complex_top1_pdb,
            run_json: run_json_text,
            pocket_text: Some(pocket_text),
            citations_txt,
            affinity_summary_json: affinity_summary_json_text.clone(),
            affinity_results_csv: affinity_results_csv_text.clone(),
            hybrid_candidates_sdf: hybrid_candidates_sdf_text.clone(),
        }),
        prep_summary: Some(inputs.prep_report.clone()),
        is_redocking,
        crystal_ligand_res,
        best_crystal_rmsd_angstrom,
        ..Default::default()
    };

    if let Some(req_mode) = affinity_requested {
        let sum_json = affinity_summary_json_text.as_deref().ok_or_else(|| {
            CoreError::ExternalBinaryFailed {
                message: "Boltz-2 GPU Affinity was requested, but external binary did not write affinity_summary.json".to_string(),
                detail: None,
            }
        })?;
        reconcile_affinity_onto_result(AffinityReconcileContext {
            result: &mut result,
            complex,
            metals,
            inputs,
            affinity_summary_json: sum_json,
            affinity_results_csv: affinity_results_csv_text.as_deref(),
            hybrid_candidates_sdf: hybrid_candidates_sdf_text.as_deref(),
            run_json: run_json_val.as_ref(),
            default_mode: req_mode,
            aff_bin: resolved_bin,
        })?;
    }

    Ok(result)
}
