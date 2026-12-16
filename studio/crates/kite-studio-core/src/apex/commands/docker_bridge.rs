//! One-step external docker + Boltz-2 GPU Affinity bridge (`kite-affinity run-docker`).

use std::fs;
use std::time::{Duration, Instant};

use kite_proto::{
    AffinityConfig, AffinityMode, ApexBinaryTier, ApexPipeline, Boltz2AffinityRunSummary,
    DockingJobSpec, DockingProgressEvent, ExecutionConfig, ExecutionProfile, ExternalDockerDriver,
    KiteProfile, PocketFormat, RunExternalDockerAffinityReport, RunExternalDockerAffinityRequest,
    ScoringConfig, ScoringFunction,
};

use crate::apex::commands::rescore::append_affinity_msa_and_featurizer_flags;
use crate::apex::commands::score_batch::build_and_reconcile_external_pose_result;
use crate::apex::discovery::discover_affinity_binaries;
use crate::apex::discovery::resolve_affinity_binary_with_fallback;
use crate::apex::external::{
    clean_display_path, resolve_single_dock_target, run_command_with_timeout,
};
use crate::apex::validate_affinity_config;
use crate::apex::vina::{
    build_vina_ligand_pdbqt, resolve_vina_binary, write_vina_receptor_pdbqt, VinaLigandPdbqtInput,
};
use crate::apex::writers::{
    write_filtered_receptor_pdb, write_ligand_kekule_sdf, write_pocket_file, TempDirGuard,
};
use crate::runtime::process::acquire_gpu_permit;
use crate::{CoreError, StudioCore};

/// Runs an external molecular docking CLI (`vina`, `qvina2`, `smina`, `gnina`, `kite`, or template)
/// followed immediately by GPU Boltz-2 Affinity rescoring (`kite-affinity run-docker`).
pub(crate) fn run_external_docker_affinity_impl(
    core: &StudioCore,
    req: RunExternalDockerAffinityRequest,
) -> Result<RunExternalDockerAffinityReport, CoreError> {
    run_external_docker_affinity_with_progress(core, req, |_| {})
}

pub(crate) fn run_external_docker_affinity_with_progress<F>(
    core: &StudioCore,
    req: RunExternalDockerAffinityRequest,
    mut on_progress: F,
) -> Result<RunExternalDockerAffinityReport, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    validate_affinity_config(&req.affinity)?;
    let t0 = Instant::now();
    on_progress(DockingProgressEvent {
        percent: 10,
        stage: format!("Preparing inputs for external docker ({})", req.driver.as_cli_str()),
        elapsed_ms: 0,
        detail: None,
    });

    if req.driver == ExternalDockerDriver::CustomTemplate {
        let tmpl = req
            .custom_template
            .as_deref()
            .map(str::trim)
            .unwrap_or("");
        if tmpl.is_empty() || !tmpl.contains("{out}") {
            return Err(CoreError::InvalidDockingConfig {
                field: "custom_template".to_string(),
                reason: "custom_template driver requires a non-empty command template containing `{out}`"
                    .to_string(),
            });
        }
    }

    // Prefer `kite-affinity.exe` (`AffinityOnly`), which hosts `run-docker`.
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

    // Fallback cleanly onto KITE Studio's built-in Vina + Stage-2 rescore if `kite-affinity.exe`
    // is absent on host and driver == Vina.
    if aff_bin.tier != ApexBinaryTier::AffinityOnly {
        if req.driver == ExternalDockerDriver::Vina {
            let dock_spec = DockingJobSpec {
                complex_id: req.complex_id.clone(),
                ligand_id: req.ligand_id.clone(),
                grid_box: req.grid_box.clone(),
                pipeline: ApexPipeline::AutoDockVina,
                profile: KiteProfile::Apex,
                scoring: ScoringConfig {
                    scoring_function: ScoringFunction::VinaEmpirical,
                    ..Default::default()
                },
                prep: req.prep.clone(),
                runtime: req.runtime.clone().unwrap_or_default(),
                execution: ExecutionConfig {
                    profile: ExecutionProfile::ExternalBinary,
                    vina_bin_path: req.docker_bin_path.clone(),
                    kite_bin_path: Some(clean_display_path(&aff_bin.path)),
                    pocket_format: PocketFormat::ConfigTxt,
                    ..Default::default()
                },
                affinity: Some(AffinityConfig {
                    enabled: true,
                    ..req.affinity.clone()
                }),
                ..Default::default()
            };
            let res = core.run_docking_job_with_progress(dock_spec, &mut on_progress)?;
            let summary = res
                .boltz2_affinity
                .clone()
                .unwrap_or_else(Boltz2AffinityRunSummary::default);
            return Ok(RunExternalDockerAffinityReport {
                binary_path: clean_display_path(&aff_bin.path),
                binary_version: aff_bin.version,
                docker_command: format!("AutoDock Vina + {} rescore", clean_display_path(&aff_bin.path)),
                docker_elapsed_s: res.elapsed_ms as f64 / 1000.0,
                summary,
                updated_run: res,
            });
        }
        return Err(CoreError::UnavailableKiteBinary(
            "`run-docker` requires `kite-affinity.exe` (Prototype 1) in KITE_AFFINITY_BIN_PATH or bundled bin directory (except Vina fallback)."
                .to_string(),
        ));
    }

    let target = resolve_single_dock_target(
        core,
        &req.complex_id,
        req.ligand_id.as_deref(),
        &req.prep,
        &req.grid_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_run_docker")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    let lig_ref_sdf = temp_guard.path.join("ligand_ref.sdf");
    let (box_txt_path, _) =
        write_pocket_file(&temp_guard.path, &req.grid_box, PocketFormat::ConfigTxt)?;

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

    let mut docker_bin_override = req
        .docker_bin_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let (docker_rec, docker_lig, out_ext) = match req.driver {
        ExternalDockerDriver::Vina
        | ExternalDockerDriver::Qvina2
        | ExternalDockerDriver::Smina => {
            if req.driver == ExternalDockerDriver::Vina && docker_bin_override.is_none() {
                if let Ok(vb) = resolve_vina_binary(None, core.bundled_bin_dir()) {
                    docker_bin_override = Some(vb.path.display().to_string());
                }
            }
            let rec_pdbqt = temp_guard.path.join("docker_receptor.pdbqt");
            write_vina_receptor_pdbqt(&rec_pdbqt, &target.inputs, target.complex.centroid)?;
            let lig_pdbqt = temp_guard.path.join("docker_ligand.pdbqt");
            let gen = build_vina_ligand_pdbqt(VinaLigandPdbqtInput {
                mol_name: &target.mol_name,
                atoms: &target.complex.ligand_atoms,
                prepped_atoms: &target.inputs.ligand_atoms,
                bonds: &target.inputs.ligand_bonds,
                explicit_orders: target.explicit_orders.as_deref(),
                explicit_h: &target.explicit_h,
                allow_torsions: req.prep.ligand.allow_torsion_sampling,
                centroid: target.complex.centroid,
            });
            if !gen.unsupported_elements.is_empty() {
                return Err(CoreError::InvalidDockingConfig {
                    field: "ligand".to_string(),
                    reason: format!(
                        "Unsupported AD4 ligand element(s) ({}) cannot coerce silently to Carbon",
                        gen.unsupported_elements.join(", ")
                    ),
                });
            }
            fs::write(&lig_pdbqt, &gen.pdbqt_text).map_err(|source| CoreError::Io {
                path: lig_pdbqt.display().to_string(),
                source,
            })?;
            (rec_pdbqt, lig_pdbqt, "pdbqt")
        }
        ExternalDockerDriver::Gnina | ExternalDockerDriver::Kite => {
            (rec_pdb.clone(), lig_ref_sdf.clone(), "sdf")
        }
        ExternalDockerDriver::CustomTemplate => (rec_pdb.clone(), lig_ref_sdf.clone(), "sdf"),
    };

    let saved_poses = temp_guard.path.join(format!("docker_poses.{out_ext}"));
    let out_json = temp_guard.path.join("run_docker_summary.json");
    let out_csv = temp_guard.path.join("run_docker_results.csv");

    let driver_arg = match req.driver {
        ExternalDockerDriver::CustomTemplate => {
            req.custom_template.as_deref().unwrap_or("").trim().to_string()
        }
        other => other.as_cli_str().to_string(),
    };

    let _gpu_permit = acquire_gpu_permit(None, Duration::from_secs(1200))?;
    let mut args = vec![
        "run-docker".to_string(),
        "--docker".to_string(),
        driver_arg,
        "--docker-receptor".to_string(),
        docker_rec.display().to_string(),
        "--docker-ligand".to_string(),
        docker_lig.display().to_string(),
        "--box".to_string(),
        box_txt_path.display().to_string(),
        "--save-poses".to_string(),
        saved_poses.display().to_string(),
        "--receptor".to_string(),
        rec_pdb.display().to_string(),
        "--ligand-ref".to_string(),
        lig_ref_sdf.display().to_string(),
        "--top-k".to_string(),
        match req.affinity.top_k {
            Some(k) if k >= 1 => k.to_string(),
            _ => "all".to_string(),
        },
        "--case-id".to_string(),
        req.ligand_id
            .as_deref()
            .unwrap_or(&req.complex_id)
            .to_string(),
        "--output".to_string(),
        out_json.display().to_string(),
        "--output-csv".to_string(),
        out_csv.display().to_string(),
    ];
    if let Some(ref db) = docker_bin_override {
        args.push("--docker-bin".to_string());
        args.push(db.clone());
    }
    for extra in &req.extra_docker_args {
        let trimmed = extra.trim();
        if !trimmed.is_empty() {
            args.push("--docker-arg".to_string());
            args.push(trimmed.to_string());
        }
    }
    let mut cfg = req.affinity.clone();
    cfg.mode = AffinityMode::Standard;
    append_affinity_msa_and_featurizer_flags(
        &temp_guard.path,
        &cfg,
        aff_bin.tier,
        false,
        true,
        false,
        &mut args,
    )?;

    on_progress(DockingProgressEvent {
        percent: 28,
        stage: format!("Running {} docking + Boltz-2 GPU Affinity", req.driver.as_cli_str()),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    let out = run_command_with_timeout(&aff_bin.path, &args, req.runtime.as_ref(), 1200)?;
    if !out.success {
        let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let out_tail = String::from_utf8_lossy(&out.stdout).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!(
                "{} run-docker failed with status {:?}",
                clean_display_path(&aff_bin.path),
                out.exit_code
            ),
            detail: (!err_tail.is_empty()).then_some(err_tail).or((!out_tail.is_empty()).then_some(out_tail)),
        });
    }

    on_progress(DockingProgressEvent {
        percent: 92,
        stage: "Reconciling docked poses & interactions".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });
    let summary_json = fs::read_to_string(&out_json).map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("run-docker did not write summary JSON: {e}"),
        detail: None,
    })?;
    let summary_val: serde_json::Value =
        serde_json::from_str(&summary_json).map_err(|e| CoreError::ExternalBinaryFailed {
            message: format!("invalid run-docker summary JSON: {e}"),
            detail: None,
        })?;
    let docker_command = summary_val
        .get("docker_command")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let docker_elapsed_s = summary_val
        .get("docker_elapsed_s")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);

    let pose_text = fs::read_to_string(&saved_poses).unwrap_or_default();
    let results_csv = fs::read_to_string(&out_csv).ok();

    let filename = format!("poses.{out_ext}");
    let (mut result, _) = build_and_reconcile_external_pose_result(
        &req.complex_id,
        req.ligand_id.as_deref(),
        &req.grid_box,
        req.driver.as_cli_str(),
        &filename,
        &pose_text,
        &target,
        &summary_json,
        results_csv.as_deref(),
        &cfg,
        &aff_bin,
        t0.elapsed().as_millis() as u64,
    )?;

    if ext_is_pdbqt(out_ext) {
        result.artifacts.get_or_insert_with(Default::default).poses_pdbqt = Some(pose_text);
    } else {
        result.artifacts.get_or_insert_with(Default::default).poses_sdf = Some(pose_text);
    }

    let spec = DockingJobSpec {
        complex_id: req.complex_id.clone(),
        ligand_id: req.ligand_id.clone(),
        grid_box: req.grid_box.clone(),
        pipeline: ApexPipeline::Dock,
        profile: KiteProfile::Apex,
        affinity: Some(cfg),
        ..Default::default()
    };
    let stored = core.store_docking_run(spec, result);
    let summary = stored.boltz2_affinity.clone().unwrap_or_default();
    on_progress(DockingProgressEvent {
        percent: 100,
        stage: "Complete".to_string(),
        elapsed_ms: t0.elapsed().as_millis() as u64,
        detail: None,
    });

    Ok(RunExternalDockerAffinityReport {
        binary_path: clean_display_path(&aff_bin.path),
        binary_version: aff_bin.version,
        docker_command,
        docker_elapsed_s,
        summary,
        updated_run: stored,
    })
}

fn ext_is_pdbqt(ext: &str) -> bool {
    ext.eq_ignore_ascii_case("pdbqt")
}
