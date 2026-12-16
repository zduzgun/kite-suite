//! Standalone `kite2` Boltz-2 RePaint AtomDiffusion pose generator (`kite-apex-plus-aff apex-support`).

use std::fs;
use std::time::{Duration, Instant};

use kite_proto::{
    AffinityConfig, ApexBinaryTier, ApexPipeline, ApexRunArtifacts, ApexSupportReport,
    ApexSupportRequest, ApexSupportSampleDiag, DockingJobResult, DockingJobSpec, DockingPoseRow,
    DockingProgressEvent, ExecutionConfig, ExecutionProfile, InteractionKind, KiteProfile,
    PocketFormat, ScoreBreakdown, ScoringConfig, ScoringFunction,
};

use crate::apex::commands::rescore::rescore_docking_job_result_with_cancel;
use crate::apex::discovery::{resolve_kite_binary, resolve_kite_binary_for_job};
use crate::apex::external::{
    clean_display_path, resolve_single_dock_target, run_command_with_timeout,
};
use crate::apex::parse::sdf::parse_sdf_poses;
use crate::apex::validate_affinity_config;
use crate::apex::writers::{
    write_filtered_receptor_pdb, write_ligand_kekule_sdf, write_pocket_file, TempDirGuard,
};
use crate::runtime::process::acquire_gpu_permit;
use crate::{analyze_interactions_on_parsed, compute_rmsd_ub_and_lb, CoreError, StudioCore};

/// Runs `kite-apex-plus-aff apex-support` to generate `kite2` RePaint diffusion ligand poses
/// inside the binding box and optionally scores them immediately with Boltz-2 GPU Affinity.
pub(crate) fn run_apex_support_impl(
    core: &StudioCore,
    req: ApexSupportRequest,
) -> Result<ApexSupportReport, CoreError> {
    run_apex_support_with_progress(core, req, |_| {})
}

pub(crate) fn run_apex_support_with_progress<F>(
    core: &StudioCore,
    req: ApexSupportRequest,
    mut on_progress: F,
) -> Result<ApexSupportReport, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    if req.rescore_with_affinity {
        validate_affinity_config(&req.affinity)?;
    }
    let t0 = Instant::now();
    on_progress(DockingProgressEvent {
        percent: 10,
        stage: "Preparing pocket box & Kekulé ligand".to_string(),
        elapsed_ms: 0,
        detail: None,
    });

    let bin = if let Some(explicit) = req
        .kite_bin_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        resolve_kite_binary(Some(explicit))?
    } else {
        resolve_kite_binary_for_job(None, KiteProfile::ApexPlus, true)?
    };
    if bin.tier != ApexBinaryTier::ApexPlusAffinity && !bin.supports_apex_plus {
        return Err(CoreError::UnavailableKiteBinary(format!(
            "`{}` does not support standalone `apex-support` (requires `kite-apex-plus-aff` Prototype 3).",
            clean_display_path(&bin.path)
        )));
    }

    let target = resolve_single_dock_target(
        core,
        &req.complex_id,
        req.ligand_id.as_deref(),
        &req.prep,
        &req.grid_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_apex_support")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    let lig_sdf = temp_guard.path.join("ligand.sdf");
    let out_dir = temp_guard.path.join("apex_support_out");
    let (box_json_path, pocket_text) =
        write_pocket_file(&temp_guard.path, &req.grid_box, PocketFormat::BoxJson)?;

    write_filtered_receptor_pdb(&rec_pdb, &target.inputs, target.complex.centroid)?;
    write_ligand_kekule_sdf(
        &lig_sdf,
        &target.mol_name,
        &target.complex.ligand_atoms,
        &target.inputs.ligand_bonds,
        target.explicit_orders.as_deref(),
        target.complex.centroid,
        None,
    )?;

    let mut args = vec![
        "apex-support".to_string(),
        "--receptor".to_string(),
        rec_pdb.display().to_string(),
        "--box".to_string(),
        box_json_path.display().to_string(),
        "--ligand".to_string(),
        lig_sdf.display().to_string(),
        "--out".to_string(),
        out_dir.display().to_string(),
    ];
    let seed = req.seed.or(req.affinity.affinity_seed).unwrap_or(20261201);
    args.push("--seed".to_string());
    args.push(seed.to_string());
    if let Some(w) = req
        .weights_path
        .as_deref()
        .or(req.affinity.weights_path.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        args.push("--weights".to_string());
        args.push(w.to_string());
    }

    {
        let _gpu_permit = acquire_gpu_permit(None, Duration::from_secs(900))?;
        on_progress(DockingProgressEvent {
            percent: 25,
            stage: "Running kite2 RePaint AtomDiffusion (10 samples · 30 steps)".to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        let out = run_command_with_timeout(&bin.path, &args, req.runtime.as_ref(), 900)?;
        if !out.success {
            let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let out_tail = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "{} apex-support failed with status {:?}",
                    clean_display_path(&bin.path),
                    out.exit_code
                ),
                detail: (!err_tail.is_empty()).then_some(err_tail).or((!out_tail.is_empty()).then_some(out_tail)),
            });
        }
    }

    on_progress(DockingProgressEvent {
        percent: 68,
        stage: "Parsing stereochemistry & poses".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    let poses_sdf_path = out_dir.join("poses.sdf");
    let poses_sdf_text = fs::read_to_string(&poses_sdf_path).map_err(|e| {
        CoreError::ExternalBinaryFailed {
            message: format!("apex-support did not produce poses.sdf: {e}"),
            detail: None,
        }
    })?;
    let raw_result_json = fs::read_to_string(out_dir.join("result.json")).ok();

    let mut samples: Vec<ApexSupportSampleDiag> = Vec::new();
    let mut status = "ok".to_string();
    let mut wall_s_in_process = t0.elapsed().as_secs_f64();
    if let Some(ref raw) = raw_result_json {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
            if let Some(st) = val.get("status").and_then(|v| v.as_str()) {
                status = st.to_string();
            }
            if let Some(w) = val.get("wall_s_in_process").and_then(|v| v.as_f64()) {
                wall_s_in_process = w;
            }
            if let Some(arr) = val.get("samples").and_then(|v| v.as_array()) {
                for s in arr {
                    samples.push(ApexSupportSampleDiag {
                        sample: s.get("sample").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
                        fixed_x0_rmsd: s
                            .get("fixed_x0_rmsd")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0) as f32,
                        filter: s
                            .get("filter")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                    });
                }
            }
        }
    }

    let parsed_poses = parse_sdf_poses(
        &poses_sdf_text,
        target.complex.ligand_atoms.len(),
        target.complex.centroid,
    )?;
    if parsed_poses.is_empty() {
        return Err(CoreError::ExternalBinaryFailed {
            message: "apex-support produced zero valid diffusion poses".to_string(),
            detail: raw_result_json,
        });
    }

    let n_heavy = target.complex.ligand_atoms.len().max(1) as f32;
    let ref_coords = parsed_poses[0].coords.clone();
    let crystal_coords = req.ligand_id.is_none().then(|| {
        crate::extract_centered_ligand_coords(&target.complex.ligand_atoms)
    });

    let mut rows: Vec<DockingPoseRow> = Vec::with_capacity(parsed_poses.len());
    for (idx, p) in parsed_poses.into_iter().enumerate() {
        let (rmsd_lb, rmsd_ub) =
            compute_rmsd_ub_and_lb(&ref_coords, &p.coords, &target.complex.ligand_atoms);
        let hbond_count =
            analyze_interactions_on_parsed(&target.complex, &target.metals, Some(&p.coords))
                .iter()
                .filter(|r| r.kind == InteractionKind::HydrogenBond)
                .count();
        let (crystal_rmsd_angstrom, crystal_rmsd_raw_angstrom) =
            if let Some(ref cc) = crystal_coords {
                let (sym, raw_r) = crate::compute_crystal_redocking_rmsd(
                    cc,
                    &p.coords,
                    &target.complex.ligand_atoms,
                    &target.inputs.ligand_bonds,
                );
                (Some(sym), Some(raw_r))
            } else {
                (None, None)
            };
        let pose_id = (idx + 1) as u32;
        rows.push(DockingPoseRow {
            pose_id,
            affinity_kcal: 0.0,
            rmsd_lb,
            rmsd_ub,
            ligand_efficiency: 0.0,
            hbond_count,
            coords_centered: p.coords,
            source_engine: "kite2".to_string(),
            engine_rank: pose_id,
            consensus_score: 0.0,
            pool_index: Some(idx as u32),
            breakdown: Some(ScoreBreakdown {
                hbond_kcal: -(hbond_count as f32) * 0.4,
                hydrophobic_kcal: -(n_heavy.min(18.0) * 0.05),
                ..Default::default()
            }),
            crystal_rmsd_angstrom,
            crystal_rmsd_raw_angstrom,
            is_redock_success: crystal_rmsd_angstrom.map(|r| r < 2.0),
            source_pose_tag: (!p.title.trim().is_empty()).then_some(p.title),
            ..Default::default()
        });
    }

    let best_crystal = rows
        .iter()
        .filter_map(|p| p.crystal_rmsd_angstrom)
        .reduce(f32::min);
    let mut dock_result = DockingJobResult {
        complex_id: target.complex.summary.id.clone(),
        ligand_id: req.ligand_id.clone(),
        engine_mode: format!("{}:kite2-diffusion", bin.version),
        pipeline: ApexPipeline::Dock,
        binary_path: clean_display_path(&bin.path),
        binary_version: bin.version.clone(),
        profile: KiteProfile::ApexPlus,
        scoring_function: ScoringFunction::ApexConsensus,
        seed,
        grid_box: req.grid_box.clone(),
        ligand_centroid: [
            target.complex.centroid[0] as f32,
            target.complex.centroid[1] as f32,
            target.complex.centroid[2] as f32,
        ],
        elapsed_ms: t0.elapsed().as_millis() as u64,
        is_redocking: crystal_coords.is_some(),
        best_crystal_rmsd_angstrom: best_crystal,
        exported_pose_count: rows.len(),
        scored_pose_count: rows.len(),
        candidate_pool_size: rows.len(),
        poses: rows,
        artifacts: Some(ApexRunArtifacts {
            poses_sdf: Some(poses_sdf_text),
            pocket_text: Some(pocket_text),
            run_json: raw_result_json.clone(),
            ..Default::default()
        }),
        ..Default::default()
    };

    if req.rescore_with_affinity {
        on_progress(DockingProgressEvent {
            percent: 78,
            stage: "Scoring diffusion poses with Boltz-2 GPU Affinity".to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        let mut aff_cfg = req.affinity.clone();
        aff_cfg.enabled = true;
        if aff_cfg.weights_path.is_none() {
            aff_cfg.weights_path = req.weights_path.clone();
        }
        if aff_cfg.affinity_seed.is_none() {
            aff_cfg.affinity_seed = Some(seed);
        }
        rescore_docking_job_result_with_cancel(
            core,
            &mut dock_result,
            &aff_cfg,
            req.kite_bin_path.as_deref(),
            &req.prep,
            None,
        )?;
    }

    let exported_pose_count = dock_result.poses.len();
    let spec = DockingJobSpec {
        complex_id: req.complex_id.clone(),
        ligand_id: req.ligand_id.clone(),
        grid_box: req.grid_box.clone(),
        pipeline: ApexPipeline::Dock,
        profile: KiteProfile::ApexPlus,
        seed,
        prep: req.prep.clone(),
        runtime: req.runtime.clone().unwrap_or_default(),
        scoring: ScoringConfig {
            scoring_function: ScoringFunction::ApexConsensus,
            ..Default::default()
        },
        execution: ExecutionConfig {
            profile: ExecutionProfile::ExternalBinary,
            kite_bin_path: Some(clean_display_path(&bin.path)),
            ..Default::default()
        },
        affinity: req.rescore_with_affinity.then(|| AffinityConfig {
            enabled: true,
            ..req.affinity.clone()
        }),
        ..Default::default()
    };
    on_progress(DockingProgressEvent {
        percent: 94,
        stage: "Storing kite2 poses & telemetry".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    let stored = core.store_docking_run(spec, dock_result);
    on_progress(DockingProgressEvent {
        percent: 100,
        stage: "Complete".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });

    Ok(ApexSupportReport {
        binary_path: clean_display_path(&bin.path),
        binary_version: bin.version,
        exported_pose_count,
        wall_s_in_process,
        status,
        samples,
        raw_result_json,
        updated_run: stored,
    })
}
