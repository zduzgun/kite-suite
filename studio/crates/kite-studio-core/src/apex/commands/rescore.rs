//! Universal fixed-pose Boltz-2 GPU Affinity `rescore` / `kite-affinity score` execution.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use kite_proto::{
    AffinityConfig, AffinityMsaMode, ApexBinaryTier, ApexRescoreReport, ApexRescoreRequest,
    DockingJobResult, DockingProgressEvent, PrepConfig, RuntimeConfig,
};

use crate::apex::discovery::{
    resolve_affinity_binary_with_fallback, ResolvedBinary,
};
use crate::apex::external::{
    clean_display_path, resolve_single_dock_target, run_command_with_cancel,
};
use crate::apex::parse::affinity::{reconcile_affinity_onto_result, AffinityReconcileContext};
use crate::apex::validate_affinity_config;
use crate::apex::writers::{
    stage_msa_inputs, write_filtered_receptor_pdb, write_inline_payload, write_ligand_kekule_sdf,
    write_multi_pose_kekule_sdf, TempDirGuard,
};
use crate::runtime::process::acquire_gpu_permit;
use crate::{CoreError, StudioCore};

pub(crate) fn append_affinity_msa_and_featurizer_flags(
    dir: &Path,
    cfg: &AffinityConfig,
    bin_tier: ApexBinaryTier,
    use_affinity_seed_flag: bool,
    allow_msa_flags: bool,
    allow_ligand_resname: bool,
    args: &mut Vec<String>,
) -> Result<(), CoreError> {
    if allow_msa_flags {
        match cfg.msa_mode {
            AffinityMsaMode::QueryOnly => {}
            AffinityMsaMode::LocalA3m => {
                for spec in stage_msa_inputs(dir, cfg)? {
                    args.push("--msa".to_string());
                    args.push(spec);
                }
            }
            AffinityMsaMode::AutoMmseqs2 => {
                args.push("--auto-msa".to_string());
            }
        }
    }
    if let Some(cache_dir) = cfg
        .msa_cache_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        args.push("--msa-cache".to_string());
        args.push(cache_dir.to_string());
    }
    if let Some(weights) = cfg
        .weights_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        args.push("--weights".to_string());
        args.push(weights.to_string());
    }
    if let Some(seed) = cfg.affinity_seed {
        args.push(if use_affinity_seed_flag {
            "--affinity-seed".to_string()
        } else {
            "--seed".to_string()
        });
        args.push(seed.to_string());
    }
    if bin_tier == ApexBinaryTier::AffinityOnly {
        if let Some(max_msa) = cfg.max_msa_seqs {
            args.push("--max-msa-seqs".to_string());
            args.push(max_msa.to_string());
        }
    }
    if allow_ligand_resname {
        if let Some(resname) = cfg
            .ligand_resname
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--ligand-resname".to_string());
            args.push(resname.to_string());
        }
    }
    if cfg.ignore_hetatm {
        args.push("--ignore-hetatm".to_string());
    }
    if cfg.no_augment {
        args.push("--no-augment".to_string());
    }
    Ok(())
}

fn detect_pose_file_format(filename: &str) -> &'static str {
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

/// Executes standalone `rescore` (or `kite-affinity score`) on an already-docked `DockingJobResult`
/// (e.g., from AutoDock Vina, GNINA, `dock-native`, or Classic Apex) and attaches Boltz-2 GPU telemetry.
pub(crate) fn rescore_docking_job_result(
    core: &StudioCore,
    result: &mut DockingJobResult,
    cfg: &AffinityConfig,
    explicit_bin_path: Option<&str>,
    prep: &PrepConfig,
) -> Result<(), CoreError> {
    rescore_docking_job_result_with_cancel(core, result, cfg, explicit_bin_path, prep, None)
}

pub(crate) fn rescore_docking_job_result_with_cancel(
    core: &StudioCore,
    result: &mut DockingJobResult,
    cfg: &AffinityConfig,
    explicit_bin_path: Option<&str>,
    prep: &PrepConfig,
    cancel_flag: Option<&AtomicBool>,
) -> Result<(), CoreError> {
    if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return Err(CoreError::ExternalBinaryFailed {
            message: "Boltz-2 GPU rescore cancelled by user".to_string(),
            detail: None,
        });
    }
    if result.poses.is_empty() {
        return Err(CoreError::ExternalBinaryFailed {
            message: "cannot rescore docking run with zero poses".to_string(),
            detail: None,
        });
    }

    let aff_bin = resolve_affinity_binary_with_fallback(explicit_bin_path, core.bundled_bin_dir())?;
    let target = resolve_single_dock_target(
        core,
        &result.complex_id,
        result.ligand_id.as_deref(),
        prep,
        &result.grid_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_rescore_stage2")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    let lig_ref_sdf = temp_guard.path.join("ligand_ref.sdf");
    let poses_sdf = temp_guard.path.join("poses.sdf");
    let out_json = temp_guard.path.join("affinity_summary.json");
    let out_csv = temp_guard.path.join("affinity_results.csv");

    write_filtered_receptor_pdb(&rec_pdb, &target.inputs, target.complex.centroid)?;
    write_ligand_kekule_sdf(
        &lig_ref_sdf,
        &target.mol_name,
        &target.complex.ligand_atoms,
        &target.inputs.ligand_bonds,
        target.explicit_orders.as_deref(),
        target.complex.centroid,
        None,
    )?;

    if let Some(existing_sdf) = result
        .artifacts
        .as_ref()
        .and_then(|a| a.poses_sdf.as_deref())
        .filter(|s| !s.trim().is_empty())
    {
        fs::write(&poses_sdf, existing_sdf).map_err(|source| CoreError::Io {
            path: poses_sdf.display().to_string(),
            source,
        })?;
    } else {
        write_multi_pose_kekule_sdf(
            &poses_sdf,
            &target.mol_name,
            &target.complex.ligand_atoms,
            &target.inputs.ligand_bonds,
            target.explicit_orders.as_deref(),
            target.complex.centroid,
            &result.poses,
        )?;
    }

    invoke_rescore_cli(
        &aff_bin,
        &temp_guard.path,
        &rec_pdb,
        &poses_sdf,
        Some(&lig_ref_sdf),
        &result.complex_id,
        cfg,
        &out_json,
        &out_csv,
        None,
        cancel_flag,
    )?;

    let summary_json = fs::read_to_string(&out_json).map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("Boltz-2 rescore did not write output JSON: {e}"),
        detail: None,
    })?;
    let results_csv = fs::read_to_string(&out_csv).ok();

    reconcile_affinity_onto_result(AffinityReconcileContext {
        result,
        complex: &target.complex,
        metals: &target.metals,
        inputs: &target.inputs,
        affinity_summary_json: &summary_json,
        affinity_results_csv: results_csv.as_deref(),
        hybrid_candidates_sdf: None,
        run_json: None,
        default_mode: cfg.mode,
        aff_bin: &aff_bin,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn invoke_rescore_cli(
    aff_bin: &ResolvedBinary,
    work_dir: &Path,
    rec_pdb: &Path,
    poses_path: &Path,
    ligand_ref_sdf: Option<&Path>,
    case_id: &str,
    cfg: &AffinityConfig,
    out_json: &Path,
    out_csv: &Path,
    runtime: Option<&RuntimeConfig>,
    cancel_flag: Option<&AtomicBool>,
) -> Result<(), CoreError> {
    validate_affinity_config(cfg)?;
    let _gpu_permit = acquire_gpu_permit(cancel_flag, Duration::from_secs(600))?;
    let mut args = vec![
        "rescore".to_string(),
        "--receptor".to_string(),
        rec_pdb.display().to_string(),
        "--poses".to_string(),
        poses_path.display().to_string(),
        "--top-k".to_string(),
        match cfg.top_k {
            Some(k) if k >= 1 => k.to_string(),
            _ => "all".to_string(),
        },
        "--case-id".to_string(),
        case_id.to_string(),
        "--output".to_string(),
        out_json.display().to_string(),
        "--output-csv".to_string(),
        out_csv.display().to_string(),
    ];
    if let Some(ref_sdf) = ligand_ref_sdf {
        args.push("--ligand-ref".to_string());
        args.push(ref_sdf.display().to_string());
    }
    append_affinity_msa_and_featurizer_flags(
        work_dir,
        cfg,
        aff_bin.tier,
        false,
        true,
        true,
        &mut args,
    )?;

    let out = run_command_with_cancel(&aff_bin.path, &args, runtime, 600, cancel_flag)?;
    if !out.success {
        let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let out_tail = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!(
                "{} rescore failed with status {:?}",
                clean_display_path(&aff_bin.path),
                out.exit_code
            ),
            detail: if !err_tail.is_empty() {
                Some(err_tail)
            } else if !out_tail.is_empty() {
                Some(out_tail)
            } else {
                None
            },
        });
    }
    Ok(())
}

/// Universal fixed-pose Boltz-2 GPU Affinity entrypoint (`StudioCore::run_apex_rescore`).
/// Supports either `req.run_id` (any engine's stored docking run) or uploaded `poses_file` / `ligand_id`.
pub(crate) fn run_apex_rescore_with_cancel(
    core: &StudioCore,
    req: ApexRescoreRequest,
    cancel_flag: Option<&AtomicBool>,
) -> Result<ApexRescoreReport, CoreError> {
    run_apex_rescore_with_progress(core, req, cancel_flag, |_| {})
}

pub(crate) fn run_apex_rescore_with_progress<F>(
    core: &StudioCore,
    req: ApexRescoreRequest,
    cancel_flag: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<ApexRescoreReport, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    let t0 = Instant::now();
    if cancel_flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
        return Err(CoreError::ExternalBinaryFailed {
            message: "Boltz-2 GPU rescore cancelled by user".to_string(),
            detail: None,
        });
    }
    if req.run_id.is_some() && req.poses_file.is_some() {
        return Err(CoreError::InvalidDockingConfig {
            field: "poses_file".to_string(),
            reason: "provide either run_id or poses_file, not both".to_string(),
        });
    }
    if let Some(run_id) = req.run_id {
        let mut stored = core.get_docking_run(run_id).ok_or_else(|| CoreError::InvalidDockingConfig {
            field: "run_id".to_string(),
            reason: format!("docking run {run_id} not found"),
        })?;
        on_progress(DockingProgressEvent {
            percent: 15,
            stage: format!("Preparing Run #{run_id} poses & receptor"),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        on_progress(DockingProgressEvent {
            percent: 35,
            stage: "Running Boltz-2 GPU Affinity inference".to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        rescore_docking_job_result_with_cancel(
            core,
            &mut stored.result,
            &req.affinity,
            req.kite_bin_path
                .as_deref()
                .or(stored.spec.execution.kite_bin_path.as_deref()),
            &stored.spec.prep,
            cancel_flag,
        )?;
        if cancel_flag.is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(CoreError::ExternalBinaryFailed {
                message: "Boltz-2 GPU rescore cancelled by user".to_string(),
                detail: None,
            });
        }
        on_progress(DockingProgressEvent {
            percent: 90,
            stage: "Reconciling dual-head pK & 2.0 Å basin".to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        let summary = stored
            .result
            .boltz2_affinity
            .clone()
            .ok_or_else(|| CoreError::ExternalBinaryFailed {
                message: "rescore completed without Boltz-2 summary".to_string(),
                detail: None,
            })?;
        let binary_path = summary.binary_path.clone().unwrap_or_default();
        let binary_version = summary.binary_version.clone().unwrap_or_default();
        let poses_metrics = stored
            .result
            .poses
            .iter()
            .filter_map(|p| p.boltz2_affinity.clone())
            .collect();
        let raw_json = stored
            .result
            .artifacts
            .as_ref()
            .and_then(|a| a.affinity_summary_json.clone())
            .unwrap_or_default();
        let affinity_results_csv = stored
            .result
            .artifacts
            .as_ref()
            .and_then(|a| a.affinity_results_csv.clone())
            .unwrap_or_default();

        core.replace_docking_run_result(run_id, stored.result.clone());
        on_progress(DockingProgressEvent {
            percent: 100,
            stage: "Complete".to_string(),
            elapsed_ms: t0.elapsed().as_millis() as u64,
            detail: None,
        });
        return Ok(ApexRescoreReport {
            complex_id: stored.result.complex_id.clone(),
            source_run_id: Some(run_id),
            updated_run: Some(stored.result),
            source_format: "sdf".to_string(),
            binary_path,
            binary_version,
            summary,
            poses: poses_metrics,
            affinity_results_csv,
            raw_json,
        });
    }

    on_progress(DockingProgressEvent {
        percent: 10,
        stage: "Preparing receptor & fixed-pose inputs".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    let aff_bin =
        resolve_affinity_binary_with_fallback(req.kite_bin_path.as_deref(), core.bundled_bin_dir())?;
    let target = resolve_single_dock_target(
        core,
        &req.complex_id,
        req.ligand_id.as_deref(),
        &req.prep,
        &Default::default(),
    )?;
    let temp_guard = TempDirGuard::create("kite_studio_rescore_inline")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    write_filtered_receptor_pdb(&rec_pdb, &target.inputs, target.complex.centroid)?;

    let lig_ref_path = if let Some(ref custom_ref) = req.ligand_ref {
        write_inline_payload(&temp_guard.path, "ligand_ref.sdf", custom_ref)?
    } else {
        let p = temp_guard.path.join("ligand_ref.sdf");
        write_ligand_kekule_sdf(
            &p,
            &target.mol_name,
            &target.complex.ligand_atoms,
            &target.inputs.ligand_bonds,
            target.explicit_orders.as_deref(),
            target.complex.centroid,
            None,
        )?;
        p
    };

    let (poses_path, source_format) = if let Some(ref poses_payload) = req.poses_file {
        let fmt = detect_pose_file_format(&poses_payload.filename);
        let default_name = format!("poses.{fmt}");
        let p = write_inline_payload(&temp_guard.path, &default_name, poses_payload)?;
        (p, fmt.to_string())
    } else {
        (lig_ref_path.clone(), "sdf".to_string())
    };

    let out_json = temp_guard.path.join("affinity_summary.json");
    let out_csv = temp_guard.path.join("affinity_results.csv");

    on_progress(DockingProgressEvent {
        percent: 35,
        stage: "Running Boltz-2 GPU Affinity inference".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    invoke_rescore_cli(
        &aff_bin,
        &temp_guard.path,
        &rec_pdb,
        &poses_path,
        Some(&lig_ref_path),
        &req.complex_id,
        &req.affinity,
        &out_json,
        &out_csv,
        Some(&req.runtime),
        cancel_flag,
    )?;

    on_progress(DockingProgressEvent {
        percent: 90,
        stage: "Reconciling dual-head pK & 2.0 Å basin".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    let raw_json = fs::read_to_string(&out_json).map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("Boltz-2 rescore did not write output JSON: {e}"),
        detail: None,
    })?;
    let affinity_results_csv = fs::read_to_string(&out_csv).unwrap_or_default();

    // Parse standalone score response cleanly into summary + pose telemetry.
    let n_poses = serde_json::from_str::<serde_json::Value>(&raw_json)
        .ok()
        .and_then(|v| v.get("poses").and_then(|a| a.as_array()).map(|a| a.len()))
        .unwrap_or(1)
        .max(1);
    let mut synthetic = DockingJobResult {
        complex_id: target.complex.summary.id.clone(),
        ligand_id: req.ligand_id.clone(),
        poses: (1..=n_poses)
            .map(|pid| kite_proto::DockingPoseRow {
                pose_id: pid as u32,
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    };
    reconcile_affinity_onto_result(AffinityReconcileContext {
        result: &mut synthetic,
        complex: &target.complex,
        metals: &target.metals,
        inputs: &target.inputs,
        affinity_summary_json: &raw_json,
        affinity_results_csv: (!affinity_results_csv.is_empty()).then_some(affinity_results_csv.as_str()),
        hybrid_candidates_sdf: None,
        run_json: None,
        default_mode: req.affinity.mode,
        aff_bin: &aff_bin,
    })?;

    let summary = synthetic
        .boltz2_affinity
        .clone()
        .ok_or_else(|| CoreError::ExternalBinaryFailed {
            message: "rescore completed without Boltz-2 summary".to_string(),
            detail: None,
        })?;
    let poses_metrics = synthetic
        .poses
        .iter()
        .filter_map(|p| p.boltz2_affinity.clone())
        .collect();

    on_progress(DockingProgressEvent {
        percent: 100,
        stage: "Complete".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    Ok(ApexRescoreReport {
        complex_id: target.complex.summary.id,
        source_run_id: None,
        updated_run: None,
        source_format,
        binary_path: clean_display_path(&aff_bin.path),
        binary_version: aff_bin.version,
        summary,
        poses: poses_metrics,
        affinity_results_csv,
        raw_json,
    })
}
