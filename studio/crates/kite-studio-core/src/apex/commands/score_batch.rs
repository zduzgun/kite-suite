//! Warm single-GPU universal multi-format pose rescoring (`kite-affinity score-batch`
//! or sequential `rescore` fallback across `.sdf`, `.pdbqt`, `.mol2`, and `.pdb` pose files).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use kite_proto::{
    AffinityConfig, AffinityMsaMode, ApexBinaryTier, ApexPipeline, DockingJobResult,
    DockingJobSpec, DockingPoseRow, DockingProgressEvent, ExecutionConfig, ExecutionProfile,
    GridBox, InlineFilePayload, InteractionKind, KiteProfile, ScoreBreakdown, ScoringConfig,
    ScoringFunction, UniversalScoreBatchItemResult, UniversalScoreBatchReport,
    UniversalScoreBatchRequest,
};
use serde::Serialize;

use crate::apex::commands::rescore::{
    append_affinity_msa_and_featurizer_flags, invoke_rescore_cli,
};
use crate::apex::discovery::{
    discover_affinity_binaries, resolve_affinity_binary_with_fallback, ResolvedBinary,
};
use crate::apex::external::{
    clean_display_path, resolve_single_dock_target, run_command_with_poll, ResolvedDockTarget,
};
use crate::apex::parse::affinity::{reconcile_affinity_onto_result, AffinityReconcileContext};
use crate::apex::parse::sdf::parse_sdf_poses;
use crate::apex::prep::PreppedDockingInputs;
use crate::apex::validate_affinity_config;
use crate::apex::vina::parse_vina_output_pdbqt;
use crate::apex::writers::{
    stage_msa_inputs, write_filtered_receptor_pdb, write_inline_payload, write_ligand_kekule_sdf,
    TempDirGuard,
};
use crate::formats::mol2::parse_mol2_library;
use crate::runtime::process::acquire_gpu_permit;
use crate::{
    analyze_interactions_on_parsed, compute_rmsd_ub_and_lb, CoreError, ParsedAtom, ParsedComplex,
    StudioCore,
};

#[derive(Serialize)]
struct UniversalScoreBatchManifestEntry {
    case: String,
    receptor: String,
    ligand: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    ligand_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ligand_resname: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    msa: Vec<String>,
}

pub(crate) fn normalize_pose_ext(filename: &str) -> &'static str {
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdbqt" => "pdbqt",
        "mol2" => "mol2",
        "pdb" | "ent" => "pdb",
        _ => "sdf",
    }
}

struct PoseBuildContext<'a> {
    complex: &'a ParsedComplex,
    metals: &'a [ParsedAtom],
    inputs: &'a PreppedDockingInputs,
    ref_coords: Option<&'a [f32]>,
    crystal_coords: Option<&'a [f32]>,
}

struct PoseRowMeta<'a> {
    source_engine: &'a str,
    native_score: Option<f32>,
    cnn_score: Option<f32>,
    cnn_affinity_pk: Option<f32>,
    source_pose_tag: Option<String>,
}

fn build_row_from_coords(
    pose_id: u32,
    coords: Vec<f32>,
    affinity_kcal: f32,
    ctx: &PoseBuildContext<'_>,
    meta: PoseRowMeta<'_>,
) -> DockingPoseRow {
    let n_heavy = ctx.complex.ligand_atoms.len().max(1) as f32;
    let (rmsd_lb, rmsd_ub) = match ctx.ref_coords {
        Some(rc) if rc.len() == coords.len() => {
            compute_rmsd_ub_and_lb(rc, &coords, &ctx.complex.ligand_atoms)
        }
        _ => (0.0, 0.0),
    };
    let hbond_count = analyze_interactions_on_parsed(ctx.complex, ctx.metals, Some(&coords))
        .iter()
        .filter(|r| r.kind == InteractionKind::HydrogenBond)
        .count();
    let crystal_rmsd_angstrom = ctx.crystal_coords.and_then(|cc| {
        if cc.len() != coords.len() {
            return None;
        }
        let (sym, _) = crate::compute_crystal_redocking_rmsd(
            cc,
            &coords,
            &ctx.complex.ligand_atoms,
            &ctx.inputs.ligand_bonds,
        );
        Some(sym)
    });
    let crystal_rmsd_raw_angstrom = ctx.crystal_coords.and_then(|cc| {
        if cc.len() != coords.len() {
            return None;
        }
        let (_, raw_r) = crate::compute_crystal_redocking_rmsd(
            cc,
            &coords,
            &ctx.complex.ligand_atoms,
            &ctx.inputs.ligand_bonds,
        );
        Some(raw_r)
    });
    let ligand_efficiency = (((-affinity_kcal) / n_heavy) * 1000.0).round() / 1000.0;
    DockingPoseRow {
        pose_id,
        affinity_kcal,
        rmsd_lb,
        rmsd_ub,
        ligand_efficiency,
        hbond_count,
        coords_centered: coords,
        source_engine: meta.source_engine.to_string(),
        engine_rank: pose_id,
        consensus_score: meta.cnn_score.unwrap_or(affinity_kcal),
        cnn_rank: meta.cnn_score.map(|_| pose_id),
        cnn_score: meta.cnn_score,
        cnn_affinity_pk: meta.cnn_affinity_pk,
        native_score: meta.native_score.or(Some(affinity_kcal)),
        pool_index: Some(pose_id.saturating_sub(1)),
        model_scores: None,
        model_affinities_pk: None,
        breakdown: Some(ScoreBreakdown::default()),
        crystal_rmsd_angstrom,
        crystal_rmsd_raw_angstrom,
        is_redock_success: crystal_rmsd_angstrom.map(|r| r < 2.0),
        source_pose_tag: meta.source_pose_tag,
        ..Default::default()
    }
}

/// Parses `.sdf`, `.pdbqt`, or `.mol2` poses into centered [`DockingJobResult`] and reconciles
/// Boltz-2 GPU Affinity predictions onto them. Returns `(result, has_real_3d_poses)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_and_reconcile_external_pose_result(
    complex_id: &str,
    ligand_id: Option<&str>,
    grid_box: &GridBox,
    source_engine: &str,
    filename: &str,
    pose_text: &str,
    target: &ResolvedDockTarget,
    affinity_summary_json: &str,
    affinity_results_csv: Option<&str>,
    cfg: &AffinityConfig,
    aff_bin: &ResolvedBinary,
    elapsed_ms: u64,
) -> Result<(DockingJobResult, bool), CoreError> {
    let ext = normalize_pose_ext(filename);
    let expected_heavy = target.complex.ligand_atoms.len();
    let crystal_coords = Some(crate::extract_centered_ligand_coords(
        &target.complex.ligand_atoms,
    ));

    let mut rows: Vec<DockingPoseRow> = Vec::new();
    let mut has_real_coords = false;

    if expected_heavy > 0 {
        match ext {
            "sdf" => {
                if let Ok(parsed) = parse_sdf_poses(pose_text, expected_heavy, target.complex.centroid)
                {
                    if !parsed.is_empty() && parsed[0].coords.len() == expected_heavy * 3 {
                        has_real_coords = true;
                        let ref_c = parsed[0].coords.clone();
                        let ctx = PoseBuildContext {
                            complex: &target.complex,
                            metals: &target.metals,
                            inputs: &target.inputs,
                            ref_coords: Some(&ref_c),
                            crystal_coords: crystal_coords.as_deref(),
                        };
                        for (idx, p) in parsed.into_iter().enumerate() {
                            if p.coords.len() != expected_heavy * 3 {
                                continue;
                            }
                            let kcal = p.energy_score.unwrap_or(0.0);
                            let tag = (!p.title.trim().is_empty()).then_some(p.title);
                            rows.push(build_row_from_coords(
                                (idx + 1) as u32,
                                p.coords,
                                kcal,
                                &ctx,
                                PoseRowMeta {
                                    source_engine: p.src_engine.as_deref().unwrap_or(source_engine),
                                    native_score: p.energy_score,
                                    cnn_score: p.cnn_score,
                                    cnn_affinity_pk: p.cnn_affinity,
                                    source_pose_tag: tag,
                                },
                            ));
                        }
                    }
                }
            }
            "pdbqt" => {
                if let Ok(parsed) =
                    parse_vina_output_pdbqt(pose_text, expected_heavy, None, target.complex.centroid)
                {
                    if !parsed.is_empty() {
                        has_real_coords = true;
                        let ref_c = parsed[0].coords_centered.clone();
                        let ctx = PoseBuildContext {
                            complex: &target.complex,
                            metals: &target.metals,
                            inputs: &target.inputs,
                            ref_coords: Some(&ref_c),
                            crystal_coords: crystal_coords.as_deref(),
                        };
                        for (idx, p) in parsed.into_iter().enumerate() {
                            rows.push(build_row_from_coords(
                                (idx + 1) as u32,
                                p.coords_centered,
                                p.affinity_kcal,
                                &ctx,
                                PoseRowMeta {
                                    source_engine,
                                    native_score: Some(p.affinity_kcal),
                                    cnn_score: None,
                                    cnn_affinity_pk: None,
                                    source_pose_tag: None,
                                },
                            ));
                        }
                    }
                }
            }
            "mol2" => {
                if let Ok((ligs, _)) = parse_mol2_library(filename, pose_text) {
                    if !ligs.is_empty() && ligs[0].atoms.len() == expected_heavy {
                        has_real_coords = true;
                        let first_coords: Vec<f32> = ligs[0]
                            .atoms
                            .iter()
                            .flat_map(|a| {
                                [
                                    (f64::from(a.x) - target.complex.centroid[0]) as f32,
                                    (f64::from(a.y) - target.complex.centroid[1]) as f32,
                                    (f64::from(a.z) - target.complex.centroid[2]) as f32,
                                ]
                            })
                            .collect();
                        let ctx = PoseBuildContext {
                            complex: &target.complex,
                            metals: &target.metals,
                            inputs: &target.inputs,
                            ref_coords: Some(&first_coords),
                            crystal_coords: crystal_coords.as_deref(),
                        };
                        for (idx, l) in ligs.into_iter().enumerate() {
                            if l.atoms.len() != expected_heavy {
                                continue;
                            }
                            let coords: Vec<f32> = l
                                .atoms
                                .iter()
                                .flat_map(|a| {
                                    [
                                        (f64::from(a.x) - target.complex.centroid[0]) as f32,
                                        (f64::from(a.y) - target.complex.centroid[1]) as f32,
                                        (f64::from(a.z) - target.complex.centroid[2]) as f32,
                                    ]
                                })
                                .collect();
                            rows.push(build_row_from_coords(
                                (idx + 1) as u32,
                                coords,
                                0.0,
                                &ctx,
                                PoseRowMeta {
                                    source_engine,
                                    native_score: None,
                                    cnn_score: None,
                                    cnn_affinity_pk: None,
                                    source_pose_tag: Some(l.name),
                                },
                            ));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if rows.is_empty() {
        let n_poses = serde_json::from_str::<serde_json::Value>(affinity_summary_json)
            .ok()
            .and_then(|v| v.get("poses").and_then(|a| a.as_array()).map(|a| a.len()))
            .unwrap_or(1)
            .max(1);
        rows = (1..=n_poses)
            .map(|pid| DockingPoseRow {
                pose_id: pid as u32,
                source_engine: source_engine.to_string(),
                engine_rank: pid as u32,
                ..Default::default()
            })
            .collect();
    }

    let mut result = DockingJobResult {
        complex_id: complex_id.to_string(),
        ligand_id: ligand_id.map(|s| s.to_string()),
        engine_mode: format!("{}:{}", aff_bin.version, source_engine),
        pipeline: ApexPipeline::Dock,
        binary_path: clean_display_path(&aff_bin.path),
        binary_version: aff_bin.version.clone(),
        profile: KiteProfile::ApexPlus,
        scoring_function: ScoringFunction::ApexConsensus,
        seed: cfg.affinity_seed.unwrap_or(20261201),
        grid_box: grid_box.clone(),
        ligand_centroid: [
            target.complex.centroid[0] as f32,
            target.complex.centroid[1] as f32,
            target.complex.centroid[2] as f32,
        ],
        elapsed_ms,
        is_redocking: ligand_id.is_none() && has_real_coords,
        exported_pose_count: rows.len(),
        scored_pose_count: rows.len(),
        candidate_pool_size: rows.len(),
        poses: rows,
        ..Default::default()
    };

    reconcile_affinity_onto_result(AffinityReconcileContext {
        result: &mut result,
        complex: &target.complex,
        metals: &target.metals,
        inputs: &target.inputs,
        affinity_summary_json,
        affinity_results_csv,
        hybrid_candidates_sdf: None,
        run_json: None,
        default_mode: cfg.mode,
        aff_bin,
    })?;

    Ok((result, has_real_coords))
}

fn synthetic_spec_for_external_run(
    complex_id: &str,
    ligand_id: Option<&str>,
    grid_box: &GridBox,
    cfg: &AffinityConfig,
    bin_path: &str,
) -> DockingJobSpec {
    DockingJobSpec {
        complex_id: complex_id.to_string(),
        ligand_id: ligand_id.map(|s| s.to_string()),
        grid_box: grid_box.clone(),
        execution: ExecutionConfig {
            profile: ExecutionProfile::ExternalBinary,
            kite_bin_path: Some(bin_path.to_string()),
            ..Default::default()
        },
        scoring: ScoringConfig {
            scoring_function: ScoringFunction::ApexConsensus,
            ..Default::default()
        },
        affinity: Some(cfg.clone()),
        ..Default::default()
    }
}

/// Runs warm single-GPU universal multi-format fixed-pose rescoring across mixed pose files.
pub(crate) fn run_universal_score_batch_impl(
    core: &StudioCore,
    req: UniversalScoreBatchRequest,
) -> Result<UniversalScoreBatchReport, CoreError> {
    run_universal_score_batch_with_progress(core, req, |_| {})
}

pub(crate) fn run_universal_score_batch_with_progress<F>(
    core: &StudioCore,
    req: UniversalScoreBatchRequest,
    mut on_progress: F,
) -> Result<UniversalScoreBatchReport, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    if req.items.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "items".to_string(),
            reason: "score-batch requires at least one pose file payload".to_string(),
        });
    }
    validate_affinity_config(&req.affinity)?;

    // Prefer `kite-affinity.exe` (`AffinityOnly`) for warm multi-format `score-batch` whenever available,
    // falling back cleanly to `ApexPlusAffinity` / `ApexAffinity`.
    let aff_bin = if let Some(explicit) = req
        .kite_bin_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        resolve_affinity_binary_with_fallback(Some(explicit), core.bundled_bin_dir())?
    } else if let Some(cand) = discover_affinity_binaries(core.bundled_bin_dir())
        .into_iter()
        .find(|b| b.tier == ApexBinaryTier::AffinityOnly)
    {
        resolve_affinity_binary_with_fallback(Some(&cand.path), core.bundled_bin_dir())?
    } else {
        resolve_affinity_binary_with_fallback(None, core.bundled_bin_dir())?
    };

    let t0 = Instant::now();
    let total_req = req.items.len();
    on_progress(DockingProgressEvent {
        percent: 8,
        stage: format!("Staging {total_req} multi-format pose file(s)"),
        elapsed_ms: 0,
        detail: None,
    });
    let default_box = core
        .get_cached_grid_box(&req.complex_id)
        .unwrap_or_default();
    let default_target = resolve_single_dock_target(
        core,
        &req.complex_id,
        None,
        &req.prep,
        &default_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_score_batch")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    write_filtered_receptor_pdb(
        &rec_pdb,
        &default_target.inputs,
        default_target.complex.centroid,
    )?;

    let default_ref_sdf = temp_guard.path.join("default_ligand_ref.sdf");
    write_ligand_kekule_sdf(
        &default_ref_sdf,
        &default_target.mol_name,
        &default_target.complex.ligand_atoms,
        &default_target.inputs.ligand_bonds,
        default_target.explicit_orders.as_deref(),
        default_target.complex.centroid,
        None,
    )?;

    struct StagedUniversalCase {
        case_id: String,
        filename: String,
        poses_path: PathBuf,
        lig_ref_path: Option<PathBuf>,
        lig_resname: Option<String>,
        top_k: Option<usize>,
        target: ResolvedDockTarget,
        pose_content: String,
        ligand_id: Option<String>,
    }

    let mut staged = Vec::with_capacity(req.items.len());
    for (idx, item) in req.items.iter().enumerate() {
        let case_id = if item.case_id.trim().is_empty() {
            Path::new(&item.filename)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("case")
                .to_string()
        } else {
            item.case_id.trim().to_string()
        };
        let ext = normalize_pose_ext(&item.filename);
        let case_dir = temp_guard.path.join(format!("case_{idx:04}"));
        fs::create_dir_all(&case_dir).map_err(|source| CoreError::Io {
            path: case_dir.display().to_string(),
            source,
        })?;
        let poses_path = write_inline_payload(
            &case_dir,
            &format!("poses.{ext}"),
            &InlineFilePayload {
                filename: item.filename.clone(),
                content: item.content.clone(),
            },
        )?;

        let item_target = if item.ligand_id.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            resolve_single_dock_target(
                core,
                &req.complex_id,
                item.ligand_id.as_deref(),
                &req.prep,
                &default_box,
            )?
        } else {
            default_target.clone()
        };

        let lig_ref_path = if let Some(ref lref) = item.ligand_ref {
            Some(write_inline_payload(&case_dir, "ligand_ref.sdf", lref)?)
        } else if item.ligand_id.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            let p = case_dir.join("ligand_ref.sdf");
            write_ligand_kekule_sdf(
                &p,
                &item_target.mol_name,
                &item_target.complex.ligand_atoms,
                &item_target.inputs.ligand_bonds,
                item_target.explicit_orders.as_deref(),
                item_target.complex.centroid,
                None,
            )?;
            Some(p)
        } else if ext == "pdbqt" || ext == "pdb" {
            Some(default_ref_sdf.clone())
        } else {
            None
        };

        let lig_resname = item
            .ligand_resname
            .as_deref()
            .or(req.affinity.ligand_resname.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let top_k = item.top_k.or(req.affinity.top_k).map(|k| k as usize);

        staged.push(StagedUniversalCase {
            case_id,
            filename: item.filename.clone(),
            poses_path,
            lig_ref_path,
            lig_resname,
            top_k,
            target: item_target,
            pose_content: item.content.clone(),
            ligand_id: item.ligand_id.clone(),
        });
    }

    let _gpu_permit = acquire_gpu_permit(None, Duration::from_secs(1200))?;
    let mut item_json_map: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_jsonl_lines: Vec<String> = Vec::new();

    if aff_bin.tier == ApexBinaryTier::AffinityOnly {
        let staged_msas = if req.affinity.msa_mode == AffinityMsaMode::LocalA3m {
            stage_msa_inputs(&temp_guard.path, &req.affinity)?
        } else {
            Vec::new()
        };
        let manifest: Vec<UniversalScoreBatchManifestEntry> = staged
            .iter()
            .map(|c| UniversalScoreBatchManifestEntry {
                case: c.case_id.clone(),
                receptor: rec_pdb.display().to_string(),
                ligand: c.poses_path.display().to_string(),
                ligand_ref: c.lig_ref_path.as_ref().map(|p| p.display().to_string()),
                ligand_resname: c.lig_resname.clone(),
                top_k: c.top_k,
                msa: staged_msas.clone(),
            })
            .collect();
        let manifest_path = temp_guard.path.join("universal_manifest.json");
        let out_jsonl_path = temp_guard.path.join("universal_out.jsonl");
        fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?).map_err(|source| {
            CoreError::Io {
                path: manifest_path.display().to_string(),
                source,
            }
        })?;

        let mut args = vec!["score-batch".to_string()];
        append_affinity_msa_and_featurizer_flags(
            &temp_guard.path,
            &req.affinity,
            aff_bin.tier,
            false,
            req.affinity.msa_mode == AffinityMsaMode::AutoMmseqs2,
            false,
            &mut args,
        )?;
        args.push("--output-jsonl".to_string());
        args.push(out_jsonl_path.display().to_string());
        args.push(manifest_path.display().to_string());

        on_progress(DockingProgressEvent {
            percent: 22,
            stage: format!("Warm-GPU Boltz-2 score-batch (0/{})", staged.len()),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        let total_staged = staged.len().max(1);
        let mut last_done = 0usize;
        let out = run_command_with_poll(
            &aff_bin.path,
            &args,
            req.runtime.as_ref(),
            1200,
            None,
            Duration::from_millis(150),
            || {
                if out_jsonl_path.is_file() {
                    if let Ok(raw) = fs::read_to_string(&out_jsonl_path) {
                        let done = raw
                            .lines()
                            .filter(|l| !l.trim().is_empty())
                            .count()
                            .min(total_staged);
                        if done > last_done {
                            last_done = done;
                            let pct = (22 + (done * 68) / total_staged) as u8;
                            on_progress(DockingProgressEvent {
                                percent: pct,
                                stage: format!("Scoring pose file ({done}/{total_staged}) on Boltz-2 GPU"),
                                elapsed_ms: t0.elapsed().as_millis() as u64,
                                detail: None,
                            });
                        }
                    }
                }
            },
        )?;
        if !out.success {
            let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let out_tail = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "{} score-batch failed with status {:?}",
                    clean_display_path(&aff_bin.path),
                    out.exit_code
                ),
                detail: (!err_tail.is_empty()).then_some(err_tail).or((!out_tail.is_empty()).then_some(out_tail)),
            });
        }
        let raw_jsonl = fs::read_to_string(&out_jsonl_path).unwrap_or_default();
        for line in raw_jsonl.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            raw_jsonl_lines.push(trimmed.to_string());
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(cid) = v.get("case").or_else(|| v.get("case_id")).and_then(|x| x.as_str()) {
                    item_json_map.insert(cid.to_string(), trimmed.to_string());
                }
            }
        }
    } else {
        // Sequential warm fallback using `rescore` on ApexPlusAffinity / ApexAffinity binaries.
        drop(_gpu_permit);
        let total_staged = staged.len().max(1);
        for (idx, c) in staged.iter().enumerate() {
            let pct = (15 + (idx * 73) / total_staged) as u8;
            on_progress(DockingProgressEvent {
                percent: pct,
                stage: format!("Boltz-2 GPU rescoring ({}/{}) · {}", idx + 1, total_staged, c.filename),
                elapsed_ms: t0.elapsed().as_millis() as u64,
                detail: None,
            });
            let case_dir = c.poses_path.parent().unwrap_or(&temp_guard.path);
            let out_json = case_dir.join("affinity_summary.json");
            let out_csv = case_dir.join("affinity_results.csv");
            let mut item_cfg = req.affinity.clone();
            if let Some(k) = c.top_k {
                item_cfg.top_k = Some(k as u32);
            }
            if let Some(ref rn) = c.lig_resname {
                item_cfg.ligand_resname = Some(rn.clone());
            }
            invoke_rescore_cli(
                &aff_bin,
                case_dir,
                &rec_pdb,
                &c.poses_path,
                c.lig_ref_path.as_deref(),
                &c.case_id,
                &item_cfg,
                &out_json,
                &out_csv,
                req.runtime.as_ref(),
                None,
            )?;
            if let Ok(raw) = fs::read_to_string(&out_json) {
                raw_jsonl_lines.push(raw.trim().to_string());
                item_json_map.insert(c.case_id.clone(), raw);
            }
        }
    }

    on_progress(DockingProgressEvent {
        percent: 92,
        stage: "Reconciling poses & 3D coordinates".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });

    let mut items_out = Vec::with_capacity(staged.len());
    let mut completed_items = 0usize;
    let mut failed_items = 0usize;

    for (pos_idx, c) in staged.iter().enumerate() {
        let raw_line = item_json_map
            .get(&c.case_id)
            .cloned()
            .or_else(|| raw_jsonl_lines.get(pos_idx).cloned());

        let Some(raw_json) = raw_line else {
            failed_items += 1;
            items_out.push(UniversalScoreBatchItemResult {
                case_id: c.case_id.clone(),
                filename: c.filename.clone(),
                pose_format: Some(normalize_pose_ext(&c.filename).to_string()),
                error: Some("Missing JSONL score entry for case".to_string()),
                ..Default::default()
            });
            continue;
        };

        let mut item_cfg = req.affinity.clone();
        item_cfg.mode = kite_proto::AffinityMode::Standard;
        match build_and_reconcile_external_pose_result(
            &req.complex_id,
            c.ligand_id.as_deref().or(Some(&c.case_id)),
            &default_box,
            "external_pose",
            &c.filename,
            &c.pose_content,
            &c.target,
            &raw_json,
            None,
            &item_cfg,
            &aff_bin,
            t0.elapsed().as_millis() as u64,
        ) {
            Ok((dock_res, has_real_3d)) => {
                let run_id = if has_real_3d {
                    let stored = core.store_docking_run(
                        synthetic_spec_for_external_run(
                            &req.complex_id,
                            c.ligand_id.as_deref().or(Some(&c.case_id)),
                            &default_box,
                            &item_cfg,
                            &clean_display_path(&aff_bin.path),
                        ),
                        dock_res.clone(),
                    );
                    Some(stored.run_id)
                } else {
                    None
                };

                let best_aff = dock_res
                    .poses
                    .iter()
                    .filter_map(|p| p.boltz2_affinity.as_ref())
                    .min_by_key(|a| a.affinity_rank);
                let summary = dock_res.boltz2_affinity.as_ref();
                completed_items += 1;
                items_out.push(UniversalScoreBatchItemResult {
                    case_id: c.case_id.clone(),
                    filename: c.filename.clone(),
                    pose_format: best_aff
                        .and_then(|a| a.pose_format.clone())
                        .or_else(|| Some(normalize_pose_ext(&c.filename).to_string())),
                    topology_source: best_aff.and_then(|a| a.topology_source.clone()),
                    n_poses_scored: summary.map(|s| s.n_poses_scored).unwrap_or(dock_res.poses.len()),
                    best_pose_input_rank: best_aff.map(|a| a.input_pose_rank),
                    ranking_score: best_aff.map(|a| a.s_rank).or_else(|| summary.and_then(|s| s.best_s_rank)),
                    affinity_pred_value: best_aff.map(|a| a.y_hat_log10_um),
                    predicted_pk: best_aff.map(|a| a.est_pk),
                    binder_probability: best_aff.map(|a| a.p_bind).or_else(|| summary.and_then(|s| s.best_p_bind)),
                    hybrid_s_rank: summary.and_then(|s| s.hybrid_s_rank),
                    hybrid_pk: summary.and_then(|s| s.hybrid_pk),
                    head1: best_aff.and_then(|a| a.head1),
                    head2: best_aff.and_then(|a| a.head2),
                    prob1: best_aff.and_then(|a| a.prob1),
                    prob2: best_aff.and_then(|a| a.prob2),
                    rmsd_to_anchor_a: best_aff.and_then(|a| a.rmsd_to_anchor_a),
                    msa_source: summary.map(|s| s.msa_source.clone()),
                    n_msa: summary.map(|s| s.n_msa),
                    run_id,
                    error: None,
                });
            }
            Err(err) => {
                failed_items += 1;
                items_out.push(UniversalScoreBatchItemResult {
                    case_id: c.case_id.clone(),
                    filename: c.filename.clone(),
                    pose_format: Some(normalize_pose_ext(&c.filename).to_string()),
                    error: Some(err.to_string()),
                    ..Default::default()
                });
            }
        }
    }

    let batch_id = format!("ubatch_{}_{}", items_out.len(), crate::current_epoch_ms());
    on_progress(DockingProgressEvent {
        percent: 100,
        stage: "Complete".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    Ok(UniversalScoreBatchReport {
        batch_id,
        binary_path: clean_display_path(&aff_bin.path),
        binary_version: aff_bin.version,
        total_items: items_out.len(),
        completed_items,
        failed_items,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        items: items_out,
        jsonl_raw: (!raw_jsonl_lines.is_empty()).then(|| raw_jsonl_lines.join("\n")),
    })
}
