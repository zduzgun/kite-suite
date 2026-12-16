//! KITE Apex diagnostic & utility commands (`calibrate`, `score`, `type-raw`, `verify-scores`, `cite`, `licenses`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use kite_proto::{
    ApexBinaryTier, ApexCalibrateRequest, ApexCalibrationReport, ApexCiteRequest,
    ApexCiteResponse, ApexLicensesRequest, ApexLicensesResponse, ApexScoreMode, ApexScoreReport,
    ApexScoreRequest, ApexScoredPose, ApexTypeRawPoseSummary, ApexTypeRawReport,
    ApexTypeRawRequest, ApexVerifyScoresReport, ApexVerifyScoresRequest, ComputeDevice, GridBox,
    InlineFilePayload, KiteProfile, PocketFormat, PrepConfig, RuntimeConfig,
};

use crate::apex::discovery::{
    discover_kite_binaries, resolve_kite_binary, resolve_kite_binary_for_profile,
};
use crate::apex::external::{
    clean_display_path, default_calibration_cache_path, profile_cli_name, push_prepared_dock_flags,
    resolve_single_dock_target, run_command_with_timeout, ResolvedDockTarget,
};
use crate::apex::writers::{
    write_filtered_receptor_pdb, write_inline_payload, write_ligand_kekule_sdf, write_pocket_file,
    TempDirGuard,
};
use crate::runtime::process::acquire_gpu_permit;
use crate::{CoreError, StudioCore};

/// Executes `kite calibrate [--mode MODE] RECEPTOR.pdb LIGAND.sdf BOX.json NEW_OUTPUT_DIR`.
pub(crate) fn run_apex_calibrate_impl(
    core: &StudioCore,
    req: ApexCalibrateRequest,
) -> Result<ApexCalibrationReport, CoreError> {
    let profile = req.profile.unwrap_or(KiteProfile::Cruise);
    let bin = resolve_kite_binary_for_profile(req.kite_bin_path.as_deref(), profile)?;
    if req.profile == Some(KiteProfile::ApexPlus) && !bin.supports_apex_plus {
        return Err(CoreError::InvalidDockingConfig {
            field: "profile".to_string(),
            reason: format!(
                "Apex+ calibration requires `kite-apex-plus-aff`, but resolved binary `{}` does not advertise `apex+`",
                clean_display_path(&bin.path)
            ),
        });
    }
    let complex_id = req
        .complex_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("3HTB");
    let prep = req.prep.clone().unwrap_or_default();
    let grid_box = match req.grid_box.clone() {
        Some(b) => b,
        None => core.auto_grid_box(complex_id, 4.0)?,
    };

    let ResolvedDockTarget {
        complex,
        metals: _,
        inputs,
        explicit_orders,
        explicit_h: _,
        mol_name,
    } = resolve_single_dock_target(
        core,
        complex_id,
        req.ligand_id.as_deref(),
        &prep,
        &grid_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_cal")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    let lig_sdf = temp_guard.path.join("ligand.sdf");
    let out_dir = temp_guard.path.join("cal_out");

    write_filtered_receptor_pdb(&rec_pdb, &inputs, complex.centroid)?;
    write_ligand_kekule_sdf(
        &lig_sdf,
        &mol_name,
        &complex.ligand_atoms,
        &inputs.ligand_bonds,
        explicit_orders.as_deref(),
        complex.centroid,
        None,
    )?;
    let (pocket_path, _pocket_txt) = write_pocket_file(&temp_guard.path, &grid_box, PocketFormat::BoxJson)?;

    let mut args = vec!["calibrate".to_string()];
    if let Some(prof) = req.profile {
        let mode = profile_cli_name(prof)?;
        args.push("--mode".to_string());
        args.push(mode.to_string());
    }
    if let Some(ref prepared) = req.prepared_inputs {
        push_prepared_dock_flags(&temp_guard.path, prepared, &mut args)?;
    }
    args.push("--".to_string());
    args.push(rec_pdb.display().to_string());
    args.push(lig_sdf.display().to_string());
    args.push(pocket_path.display().to_string());
    args.push(out_dir.display().to_string());

    let rt = RuntimeConfig {
        ort_dylib_path: req.ort_dylib_path,
        cuda_visible_devices: req.cuda_visible_devices,
        cnn_model_dir: req.cnn_model_dir,
        mmff94_data_path: req.mmff94_data_path,
        ..Default::default()
    };

    let timeout = req.timeout_secs.unwrap_or(900).clamp(1, 7200);
    let _gpu_permit = if req.profile == Some(KiteProfile::ApexPlus) {
        Some(acquire_gpu_permit(None, Duration::from_secs(timeout.max(60)))?)
    } else {
        None
    };
    let out = run_command_with_timeout(&bin.path, &args, Some(&rt), timeout)?;
    if !out.success {
        let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("kite calibrate failed with status {:?}", out.exit_code),
            detail: (!stderr_str.is_empty()).then_some(stderr_str),
        });
    }

    let cal_src = out_dir.join("calibration.json");
    let cal_text = fs::read_to_string(&cal_src).map_err(|e| CoreError::ExternalBinaryFailed {
        message: format!("kite calibrate succeeded but did not write calibration.json: {e}"),
        detail: None,
    })?;

    let target_path = req
        .output_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_calibration_cache_path);
    if let Some(parent) = target_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|source| CoreError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    fs::write(&target_path, &cal_text).map_err(|source| CoreError::Io {
        path: target_path.display().to_string(),
        source,
    })?;

    let val: serde_json::Value = serde_json::from_str(&cal_text)?;
    let rec = val.get("recommendation");
    let trials = val.get("trials").and_then(|v| v.as_array());
    let rec_res = rec
        .and_then(|r| r.get("resources"))
        .and_then(|v| v.as_u64())
        .map(|v| vec![v as u32])
        .unwrap_or_else(|| vec![100]);
    let cnn_device = rec
        .and_then(|r| r.get("device"))
        .and_then(|v| v.as_str())
        .unwrap_or("cpu")
        .to_string();
    let seconds = rec
        .and_then(|r| r.get("seconds"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let fallback_reason = trials.and_then(|arr| {
        arr.iter()
            .filter_map(|t| t.get("reason").and_then(|r| r.as_str()))
            .next()
            .map(|s| s.to_string())
    });

    Ok(ApexCalibrationReport {
        kite_version: val
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or(&bin.version)
            .to_string(),
        saved_path: target_path.display().to_string(),
        logical_cpus: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        cnn_device,
        cuda_fallback_reason: fallback_reason,
        recommended_resources: rec_res,
        cnn_smoke_seconds: seconds,
    })
}

struct ScoreTypePrepInput<'a> {
    core: &'a StudioCore,
    dir: &'a Path,
    complex_id: &'a str,
    ligand_id: Option<&'a str>,
    centered_coords: Option<&'a [f32]>,
    poses_sdf: Option<&'a InlineFilePayload>,
    receptor_pdbqt: Option<&'a InlineFilePayload>,
    prep: &'a PrepConfig,
}

fn prepare_score_or_type_inputs(
    req: ScoreTypePrepInput<'_>,
) -> Result<(PathBuf, PathBuf, bool), CoreError> {
    let ScoreTypePrepInput {
        core,
        dir,
        complex_id,
        ligand_id,
        centered_coords,
        poses_sdf,
        receptor_pdbqt,
        prep,
    } = req;
    let default_box = GridBox::default();
    let ResolvedDockTarget {
        complex,
        metals: _,
        inputs,
        explicit_orders,
        explicit_h: _,
        mol_name,
    } = resolve_single_dock_target(core, complex_id, ligand_id, prep, &default_box)?;

    let (rec_path, used_pdbqt) = if let Some(pdbqt) = receptor_pdbqt {
        let mut fname = Path::new(&pdbqt.filename)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("receptor.pdbqt")
            .to_string();
        if !fname.to_ascii_lowercase().ends_with(".pdbqt") {
            fname.push_str(".pdbqt");
        }
        let p = dir.join(fname);
        fs::write(&p, &pdbqt.content).map_err(|source| CoreError::Io {
            path: p.display().to_string(),
            source,
        })?;
        (p, true)
    } else {
        let p = dir.join("receptor.pdb");
        write_filtered_receptor_pdb(&p, &inputs, complex.centroid)?;
        (p, false)
    };

    let lig_path = if let Some(sdf_payload) = poses_sdf {
        write_inline_payload(dir, "poses.sdf", sdf_payload)?
    } else {
        if let Some(coords) = centered_coords {
            let expected = complex.ligand_atoms.len() * 3;
            if coords.len() != expected || !coords.iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidLigandCoords {
                    id: complex.summary.id,
                    atoms: complex.ligand_atoms.len(),
                    expected,
                    actual: coords.len(),
                });
            }
        }
        let p = dir.join("query_poses.sdf");
        write_ligand_kekule_sdf(
            &p,
            &mol_name,
            &complex.ligand_atoms,
            &inputs.ligand_bonds,
            explicit_orders.as_deref(),
            complex.centroid,
            centered_coords,
        )?;
        p
    };

    Ok((rec_path, lig_path, used_pdbqt))
}

/// Executes `kite score` or `kite score-reference`.
pub(crate) fn run_apex_score_impl(
    core: &StudioCore,
    req: ApexScoreRequest,
) -> Result<ApexScoreReport, CoreError> {
    let bin = resolve_kite_binary(req.kite_bin_path.as_deref())?;
    let temp_guard = TempDirGuard::create("kite_studio_score")?;
    let (rec_path, sdf_path, used_pdbqt) = prepare_score_or_type_inputs(ScoreTypePrepInput {
        core,
        dir: &temp_guard.path,
        complex_id: &req.complex_id,
        ligand_id: req.ligand_id.as_deref(),
        centered_coords: req.centered_ligand_coords.as_deref(),
        poses_sdf: req.poses_sdf.as_ref(),
        receptor_pdbqt: req.receptor_pdbqt.as_ref(),
        prep: &req.prep,
    })?;

    let subcmd = match req.mode {
        ApexScoreMode::Score => "score",
        ApexScoreMode::ScoreReference => "score-reference",
    };
    let case_id = req
        .ligand_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&req.complex_id)
        .to_string();

    let args = vec![
        subcmd.to_string(),
        rec_path.display().to_string(),
        sdf_path.display().to_string(),
        case_id,
    ];
    let out = run_command_with_timeout(&bin.path, &args, Some(&req.runtime), 120)?;
    if !out.success {
        let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("kite {subcmd} failed with status {:?}", out.exit_code),
            detail: (!stderr_str.is_empty()).then_some(stderr_str),
        });
    }

    let raw_json = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let val: serde_json::Value =
        serde_json::from_str(&raw_json).map_err(|e| CoreError::ExternalBinaryFailed {
            message: format!("kite {subcmd} emitted invalid JSON: {e}"),
            detail: Some(raw_json.chars().take(400).collect()),
        })?;

    let models: Vec<String> = val
        .get("models")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.as_str().map(|s| s.to_string()))
                .collect()
        })
        .filter(|v: &Vec<String>| !v.is_empty())
        .unwrap_or_else(|| {
            vec![
                "dense_1_3".to_string(),
                "dense_1_3_PT_KD_3".to_string(),
                "crossdock_default2018_KD_4".to_string(),
            ]
        });

    let raw_poses = val
        .get("cases")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|case_obj| case_obj.get("poses"))
        .and_then(|p| p.as_array())
        .cloned()
        .unwrap_or_default();

    let mut poses = Vec::with_capacity(raw_poses.len());
    for (idx, p) in raw_poses.iter().enumerate() {
        let scores_arr: Vec<f32> = p
            .get("scores")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect()
            })
            .unwrap_or_default();
        let aff_arr: Vec<f32> = p
            .get("affinities_pk")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect()
            })
            .unwrap_or_default();

        let cnn_score = if scores_arr.is_empty() {
            0.0
        } else {
            scores_arr.iter().sum::<f32>() / (scores_arr.len() as f32)
        };
        let cnn_affinity_pk = if aff_arr.is_empty() {
            0.0
        } else {
            aff_arr.iter().sum::<f32>() / (aff_arr.len() as f32)
        };

        let mut model_scores = BTreeMap::new();
        let mut model_affinities_pk = BTreeMap::new();
        for (mi, name) in models.iter().enumerate() {
            if let Some(&s) = scores_arr.get(mi) {
                model_scores.insert(name.clone(), s);
            }
            if let Some(&a) = aff_arr.get(mi) {
                model_affinities_pk.insert(name.clone(), a);
            }
        }

        poses.push(ApexScoredPose {
            pose_index: idx + 1,
            cnn_score,
            cnn_affinity_pk,
            model_scores,
            model_affinities_pk,
        });
    }

    let cnn_device = if req.runtime.compute_device == ComputeDevice::Cpu {
        "cpu".to_string()
    } else if req
        .runtime
        .ort_dylib_path
        .as_deref()
        .is_some_and(|p| !p.trim().is_empty())
    {
        "auto (ORT_DYLIB_PATH)".to_string()
    } else {
        "cpu".to_string()
    };

    Ok(ApexScoreReport {
        operation: subcmd.to_string(),
        receptor_typing: if used_pdbqt {
            "pdbqt".to_string()
        } else {
            "pdb".to_string()
        },
        cnn_device,
        cuda_fallback_reason: None,
        models,
        pose_count: poses.len(),
        poses,
        raw_json,
    })
}

/// Executes `kite type-raw RECEPTOR.pdb POSES.sdf` and summarizes 28-channel voxel typing.
pub(crate) fn run_apex_type_raw_impl(
    core: &StudioCore,
    req: ApexTypeRawRequest,
) -> Result<ApexTypeRawReport, CoreError> {
    let bin = resolve_kite_binary(req.kite_bin_path.as_deref())?;
    let temp_guard = TempDirGuard::create("kite_studio_typeraw")?;
    let (rec_path, sdf_path, _used_pdbqt) = prepare_score_or_type_inputs(ScoreTypePrepInput {
        core,
        dir: &temp_guard.path,
        complex_id: &req.complex_id,
        ligand_id: req.ligand_id.as_deref(),
        centered_coords: req.centered_ligand_coords.as_deref(),
        poses_sdf: req.poses_sdf.as_ref(),
        receptor_pdbqt: None,
        prep: &req.prep,
    })?;

    let args = vec![
        "type-raw".to_string(),
        rec_path.display().to_string(),
        sdf_path.display().to_string(),
    ];
    let out = run_command_with_timeout(&bin.path, &args, Some(&req.runtime), 60)?;
    if !out.success {
        let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("kite type-raw failed with status {:?}", out.exit_code),
            detail: (!stderr_str.is_empty()).then_some(stderr_str),
        });
    }

    let raw_json = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let val: serde_json::Value =
        serde_json::from_str(&raw_json).map_err(|e| CoreError::ExternalBinaryFailed {
            message: format!("kite type-raw emitted invalid JSON: {e}"),
            detail: Some(raw_json.chars().take(400).collect()),
        })?;

    let mut receptor_channel_counts: BTreeMap<String, usize> = BTreeMap::new();
    let rec_atoms = val
        .get("receptor")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    for a in &rec_atoms {
        let ch = a
            .get("channel")
            .and_then(|v| v.as_u64())
            .map(|c| format!("ch_{c}"))
            .unwrap_or_else(|| "ch_unknown".to_string());
        *receptor_channel_counts.entry(ch).or_insert(0) += 1;
    }

    let raw_poses = val
        .get("poses")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut poses = Vec::with_capacity(raw_poses.len());
    for (idx, p) in raw_poses.iter().enumerate() {
        let c_arr = p.get("center").and_then(|v| v.as_array());
        let center = [
            c_arr
                .and_then(|a| a.first())
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
            c_arr
                .and_then(|a| a.get(1))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
            c_arr
                .and_then(|a| a.get(2))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
        ];
        let atoms_arr = p
            .get("atoms")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let mut lig_counts: BTreeMap<String, usize> = BTreeMap::new();
        for a in &atoms_arr {
            let ch = a
                .get("channel")
                .and_then(|v| v.as_u64())
                .map(|c| format!("ch_{c}"))
                .unwrap_or_else(|| "ch_unknown".to_string());
            *lig_counts.entry(ch).or_insert(0) += 1;
        }
        poses.push(ApexTypeRawPoseSummary {
            pose_index: idx + 1,
            ligand_atom_count: atoms_arr.len(),
            center,
            receptor_channel_counts: receptor_channel_counts.clone(),
            ligand_channel_counts: lig_counts,
        });
    }

    Ok(ApexTypeRawReport {
        pose_count: poses.len(),
        receptor_atom_count: rec_atoms.len(),
        poses,
        raw_json,
    })
}

/// Executes `kite verify-scores REFERENCE.json CANDIDATE.json ABS_TOLERANCE`.
pub(crate) fn run_apex_verify_scores_impl(
    req: ApexVerifyScoresRequest,
) -> Result<ApexVerifyScoresReport, CoreError> {
    let bin = resolve_kite_binary(req.kite_bin_path.as_deref())?;
    let temp_guard = TempDirGuard::create("kite_studio_verify")?;
    let expected_path = temp_guard.path.join("expected.json");
    let actual_path = temp_guard.path.join("actual.json");

    fs::write(&expected_path, &req.expected_json).map_err(|source| CoreError::Io {
        path: expected_path.display().to_string(),
        source,
    })?;
    fs::write(&actual_path, &req.actual_json).map_err(|source| CoreError::Io {
        path: actual_path.display().to_string(),
        source,
    })?;

    let tolerance = req.max_score_diff.unwrap_or(1e-4).clamp(0.0, 1.0);
    let args = vec![
        "verify-scores".to_string(),
        expected_path.display().to_string(),
        actual_path.display().to_string(),
        format!("{tolerance}"),
    ];
    let out = run_command_with_timeout(&bin.path, &args, None, 30)?;
    let raw_json = String::from_utf8_lossy(&out.stdout).trim().to_string();

    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw_json) {
        let passed = val.get("passed").and_then(|v| v.as_bool()).unwrap_or(out.success);
        let first_case = val.get("cases").and_then(|v| v.as_array()).and_then(|a| a.first());
        let pose_count = first_case
            .and_then(|c| c.get("pose_count"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let observed_max_diff = first_case
            .and_then(|c| c.get("max_abs_error_ensemble"))
            .and_then(|v| v.as_f64());
        let outside = first_case
            .and_then(|c| c.get("poses_outside_tolerance"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let message = if passed {
            format!(
                "Score parity verified within tolerance {tolerance} (max ensemble diff: {:.6}).",
                observed_max_diff.unwrap_or(0.0)
            )
        } else {
            format!(
                "Score parity check FAILED ({outside} poses exceeded tolerance {tolerance}; max ensemble diff: {:.6}).",
                observed_max_diff.unwrap_or(0.0)
            )
        };
        return Ok(ApexVerifyScoresReport {
            verified: passed,
            pose_count,
            max_score_diff: observed_max_diff,
            max_affinity_diff: req.max_affinity_diff,
            message,
            raw_json,
        });
    }

    let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
    Err(CoreError::ExternalBinaryFailed {
        message: format!("kite verify-scores failed with status {:?}", out.exit_code),
        detail: (!stderr_str.is_empty()).then_some(stderr_str),
    })
}

fn effective_cite_mode(
    requested: Option<KiteProfile>,
    supports_apex_plus: bool,
) -> Option<KiteProfile> {
    match requested {
        Some(KiteProfile::ApexPlus) if !supports_apex_plus => Some(KiteProfile::Apex),
        other => other,
    }
}

fn fallback_apex_plus_licenses_text(version: &str) -> String {
    format!(
        "{version}\n\
         \n\
         Bundled / upstream attribution summary (standalone `licenses` command is provided by Classic KITE Apex binaries):\n\
         - KITE Apex+ / KITE3 Engine: Apache-2.0\n\
         - Boltz-2 Affinity & Diffusion Weights/Architecture: MIT\n\
         - AutoDock Vina 1.2 / QuickVina 2: Apache-2.0\n\
         - GNINA 1.3 ONNX Models & Scoring: Apache-2.0\n\
         - ONNX Runtime & CUDA Execution Provider: MIT\n"
    )
}

/// Executes `kite cite [--mode hop|cruise|soar|apex|apex+]`.
pub(crate) fn get_apex_citations_impl(req: ApexCiteRequest) -> Result<ApexCiteResponse, CoreError> {
    let requested_mode = req.mode.unwrap_or(KiteProfile::Apex);
    let bin = resolve_kite_binary_for_profile(req.kite_bin_path.as_deref(), requested_mode)?;
    let mut args = vec!["cite".to_string()];
    let mut mode_str = None;
    if let Some(m) = effective_cite_mode(req.mode, bin.supports_apex_plus) {
        let slug = profile_cli_name(m)?;
        args.push("--mode".to_string());
        args.push(slug.to_string());
        mode_str = Some(slug.to_string());
    }
    let out = run_command_with_timeout(&bin.path, &args, None, 15)?;
    if !out.success {
        let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("kite cite failed with status {:?}", out.exit_code),
            detail: (!stderr_str.is_empty()).then_some(stderr_str),
        });
    }
    Ok(ApexCiteResponse {
        mode: mode_str,
        text: String::from_utf8_lossy(&out.stdout).trim().to_string(),
    })
}

/// Executes `kite licenses [--full]`.
pub(crate) fn get_apex_licenses_impl(req: ApexLicensesRequest) -> Result<ApexLicensesResponse, CoreError> {
    let bin = resolve_kite_binary(req.kite_bin_path.as_deref())?;
    let mut args = vec!["licenses".to_string()];
    if req.full {
        args.push("--full".to_string());
    }
    let out = run_command_with_timeout(&bin.path, &args, None, 15)?;
    if out.success {
        return Ok(ApexLicensesResponse {
            full: req.full,
            text: String::from_utf8_lossy(&out.stdout).trim().to_string(),
        });
    }

    let primary_disp = clean_display_path(&bin.path);
    for cand in discover_kite_binaries() {
        if cand.tier == ApexBinaryTier::ClassicApex && cand.path != primary_disp {
            let cand_out = run_command_with_timeout(Path::new(&cand.path), &args, None, 15);
            if let Ok(resp) = cand_out {
                if resp.success {
                    return Ok(ApexLicensesResponse {
                        full: req.full,
                        text: String::from_utf8_lossy(&resp.stdout).trim().to_string(),
                    });
                }
            }
        }
    }

    if bin.tier != ApexBinaryTier::ClassicApex {
        return Ok(ApexLicensesResponse {
            full: req.full,
            text: fallback_apex_plus_licenses_text(&bin.version),
        });
    }

    let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
    Err(CoreError::ExternalBinaryFailed {
        message: format!("kite licenses failed with status {:?}", out.exit_code),
        detail: (!stderr_str.is_empty()).then_some(stderr_str),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cite_mode_clamps_apex_plus_only_when_binary_lacks_support() {
        assert_eq!(
            effective_cite_mode(Some(KiteProfile::ApexPlus), true),
            Some(KiteProfile::ApexPlus)
        );
        assert_eq!(
            effective_cite_mode(Some(KiteProfile::ApexPlus), false),
            Some(KiteProfile::Apex)
        );
        assert_eq!(
            effective_cite_mode(Some(KiteProfile::Cruise), false),
            Some(KiteProfile::Cruise)
        );
        assert_eq!(effective_cite_mode(None, false), None);
    }

    #[test]
    fn fallback_licenses_text_includes_apex_plus_and_boltz2() {
        let text = fallback_apex_plus_licenses_text("kite-apex-plus-aff 1.0.0-alpha.4");
        assert!(text.contains("kite-apex-plus-aff 1.0.0-alpha.4"));
        assert!(text.contains("Boltz-2"));
        assert!(text.contains("Apache-2.0"));
    }
}
