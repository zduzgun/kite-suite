//! External KITE Apex (`kite`, `kite-apex-aff`, `kite-apex-plus-aff`) docking orchestrator and
//! compatibility facade re-exporting decomposed `discovery`, `writers`, `parse`, and `commands`.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use kite_proto::{
    ApexPipeline, ComputeDevice, DockingJobResult, DockingJobSpec, DockingProgressEvent, GridBox,
    KiteProfile, PocketFormat, PrepConfig, PreparedInputsConfig, RuntimeConfig,
};

use crate::apex::prep::{prepare_docking_inputs_from_parts, PreppedDockingInputs};
use crate::runtime::process::acquire_gpu_permit;
use crate::{CoreError, ParsedAtom, ParsedComplex, StudioCore};

pub(crate) use super::commands::diagnostics::{
    get_apex_citations_impl, get_apex_licenses_impl, run_apex_calibrate_impl, run_apex_score_impl,
    run_apex_type_raw_impl, run_apex_verify_scores_impl,
};
pub(crate) use super::commands::doctor::run_apex_doctor_impl;
pub use super::discovery::discover_kite_binaries;
pub(crate) use super::discovery::{
    default_profiles_detail, discover_affinity_binaries, resolve_affinity_binary,
    resolve_kite_binary, resolve_kite_binary_for_job,
};
pub(crate) use super::parse::run_dir::{parse_apex_output_directory, ApexOutputParseContext};
#[allow(unused_imports)]
pub(crate) use super::writers::{
    infer_kekule_bond_orders_from_3d, stage_msa_inputs, write_auto_receptor_pdbqt,
    write_filtered_receptor_pdb, write_inline_payload, write_ligand_kekule_sdf,
    write_multi_pose_kekule_sdf, write_pocket_file, TempDirGuard,
};

/// Formats a filesystem path cleanly without the Windows `\\?\` verbatim prefix.
pub(crate) fn clean_display_path(path: &Path) -> String {
    let raw = path.display().to_string();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw
    }
}

pub(crate) fn default_calibration_cache_path() -> PathBuf {
    std::env::temp_dir()
        .join("kite_studio_cache")
        .join("apex_calibration.json")
}

fn map_spawn_io_error(bin: &str, err: std::io::Error) -> CoreError {
    let raw = err.raw_os_error();
    let is_unavail = matches!(err.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied)
        || matches!(raw, Some(2) | Some(3) | Some(5) | Some(193));
    if is_unavail {
        CoreError::UnavailableKiteBinary(format!("failed to launch KITE Apex binary {bin:?}: {err}"))
    } else {
        CoreError::ExternalBinaryFailed {
            message: format!("failed to execute KITE Apex binary {bin:?}: {err}"),
            detail: raw.map(|c| format!("os_error={c}")),
        }
    }
}

pub(crate) fn configure_kite_command(
    bin: &Path,
    args: &[String],
    runtime: Option<&RuntimeConfig>,
) -> Command {
    let mut cmd = Command::new(bin);
    cmd.args(args).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    if let Some(rt) = runtime {
        let mut path_prefixes: Vec<PathBuf> = Vec::new();
        if let Some(ort) = rt
            .ort_dylib_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cmd.env("ORT_DYLIB_PATH", ort);
            let ort_path = Path::new(ort);
            if let Some(ort_dir) = ort_path.parent() {
                if ort_dir.is_dir() {
                    path_prefixes.push(ort_dir.to_path_buf());
                }
                if let Some(site_pkgs) = ort_dir.parent().and_then(|p| p.parent()) {
                    let nvidia_dir = site_pkgs.join("nvidia");
                    if let Ok(entries) = fs::read_dir(&nvidia_dir) {
                        for entry in entries.flatten() {
                            let bin_dir = entry.path().join("bin");
                            if bin_dir.is_dir() {
                                path_prefixes.push(bin_dir);
                            }
                        }
                    }
                }
            }
        }
        if !path_prefixes.is_empty() {
            if let Some(existing) = std::env::var_os("PATH") {
                path_prefixes.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(path_prefixes) {
                cmd.env("PATH", joined);
            }
        }
        if let Some(cuda_dev) = rt
            .cuda_visible_devices
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cmd.env("CUDA_VISIBLE_DEVICES", cuda_dev);
        }
        if let Some(model_dir) = rt
            .cnn_model_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cmd.env("KITE_CNN_MODEL_DIR", model_dir);
        }
        if let Some(mmff) = rt
            .mmff94_data_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cmd.env("KITE_MMFF94_DATA", mmff);
        }
    }

    cmd
}

pub(crate) fn spawn_kite_command(
    bin: &Path,
    args: &[String],
    runtime: Option<&RuntimeConfig>,
) -> Result<Child, CoreError> {
    let bin_str = bin.display().to_string();
    let mut cmd = configure_kite_command(bin, args, runtime);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.spawn().map_err(|e| map_spawn_io_error(&bin_str, e))
}

pub(crate) struct SubprocessOutput {
    pub exit_code: Option<i32>,
    pub success: bool,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

pub(crate) fn parse_kite_progress_line(line: &str) -> Option<(u8, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let after_bar = if let Some(rest) = trimmed.strip_prefix('[') {
        let close = rest.find(']')?;
        rest[close + 1..].trim_start()
    } else {
        trimmed
    };
    let pct_idx = after_bar.find('%')?;
    let pct_str = after_bar[..pct_idx].trim();
    if pct_str.is_empty() || !pct_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let pct = pct_str.parse::<u16>().ok()?.min(100) as u8;
    let mut stage = after_bar[pct_idx + 1..].trim();
    if stage.ends_with("s)") {
        if let Some(open_idx) = stage.rfind(" (") {
            let inner = &stage[open_idx + 2..stage.len() - 2];
            if !inner.is_empty() && inner.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
                stage = stage[..open_idx].trim();
            }
        }
    }
    if stage.is_empty() {
        return None;
    }
    Some((pct, stage.to_string()))
}

fn emit_stderr_progress_line<F>(
    line: &str,
    started_at: Instant,
    scale_for_affinity: bool,
    last_pct: &mut u8,
    last_stage: &mut String,
    on_progress: &mut F,
) where
    F: FnMut(DockingProgressEvent),
{
    if let Some((pct, stage)) = parse_kite_progress_line(line) {
        if scale_for_affinity {
            if pct >= 100 {
                *last_pct = (*last_pct).max(86);
                let next_stage = "Running Boltz-2 GPU Affinity inference".to_string();
                *last_stage = next_stage.clone();
                on_progress(DockingProgressEvent {
                    percent: *last_pct,
                    stage: next_stage,
                    elapsed_ms: started_at.elapsed().as_millis() as u64,
                    detail: None,
                });
            } else {
                let scaled = ((u16::from(pct) * 82) / 100) as u8;
                *last_pct = (*last_pct).max(scaled);
                *last_stage = stage.clone();
                on_progress(DockingProgressEvent {
                    percent: *last_pct,
                    stage,
                    elapsed_ms: started_at.elapsed().as_millis() as u64,
                    detail: None,
                });
            }
        } else {
            *last_pct = (*last_pct).max(pct);
            *last_stage = stage.clone();
            on_progress(DockingProgressEvent {
                percent: *last_pct,
                stage,
                elapsed_ms: started_at.elapsed().as_millis() as u64,
                detail: None,
            });
        }
    } else if scale_for_affinity && line.contains("--auto-msa:") {
        *last_pct = (*last_pct).max(88);
        let next_stage = "Fetching MMseqs2 MSA alignment".to_string();
        *last_stage = next_stage.clone();
        on_progress(DockingProgressEvent {
            percent: *last_pct,
            stage: next_stage,
            elapsed_ms: started_at.elapsed().as_millis() as u64,
            detail: None,
        });
    } else if line.starts_with("CUDA ") && !last_stage.is_empty() {
        on_progress(DockingProgressEvent {
            percent: *last_pct,
            stage: last_stage.clone(),
            elapsed_ms: started_at.elapsed().as_millis() as u64,
            detail: Some(line.to_string()),
        });
    }
}

pub(crate) fn run_command_with_timeout_and_progress<F>(
    bin: &Path,
    args: &[String],
    runtime: Option<&RuntimeConfig>,
    timeout_secs: u64,
    started_at: Instant,
    scale_for_affinity: bool,
    mut on_progress: F,
) -> Result<SubprocessOutput, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    let child = spawn_kite_command(bin, args, runtime)?;
    let bin_label = clean_display_path(bin);
    let mut last_pct: u8 = 0;
    let mut last_stage = String::new();
    let out = crate::runtime::process::supervise_child(
        child,
        &bin_label,
        timeout_secs,
        None,
        |line| {
            emit_stderr_progress_line(
                line,
                started_at,
                scale_for_affinity,
                &mut last_pct,
                &mut last_stage,
                &mut on_progress,
            )
        },
    )?;
    Ok(SubprocessOutput {
        exit_code: out.exit_code,
        success: out.success,
        stdout: out.stdout,
        stderr: out.stderr,
    })
}

pub(crate) fn run_command_with_poll<F>(
    bin: &Path,
    args: &[String],
    runtime: Option<&RuntimeConfig>,
    timeout_secs: u64,
    cancel_flag: Option<&std::sync::atomic::AtomicBool>,
    poll_interval: Duration,
    mut on_poll: F,
) -> Result<SubprocessOutput, CoreError>
where
    F: FnMut(),
{
    let child = spawn_kite_command(bin, args, runtime)?;
    let bin_label = clean_display_path(bin);
    let mut last_poll = Instant::now();
    let out = crate::runtime::process::supervise_child_with_tick(
        child,
        &bin_label,
        timeout_secs,
        cancel_flag,
        |_| {},
        || {
            if last_poll.elapsed() >= poll_interval {
                last_poll = Instant::now();
                on_poll();
            }
        },
    )?;
    on_poll();
    Ok(SubprocessOutput {
        exit_code: out.exit_code,
        success: out.success,
        stdout: out.stdout,
        stderr: out.stderr,
    })
}

pub(crate) fn run_command_with_cancel(
    bin: &Path,
    args: &[String],
    runtime: Option<&RuntimeConfig>,
    timeout_secs: u64,
    cancel_flag: Option<&std::sync::atomic::AtomicBool>,
) -> Result<SubprocessOutput, CoreError> {
    let child = spawn_kite_command(bin, args, runtime)?;
    let bin_label = clean_display_path(bin);
    let out = crate::runtime::process::supervise_child(
        child,
        &bin_label,
        timeout_secs,
        cancel_flag,
        |_| {},
    )?;
    Ok(SubprocessOutput {
        exit_code: out.exit_code,
        success: out.success,
        stdout: out.stdout,
        stderr: out.stderr,
    })
}

pub(crate) fn run_command_with_timeout(
    bin: &Path,
    args: &[String],
    runtime: Option<&RuntimeConfig>,
    timeout_secs: u64,
) -> Result<SubprocessOutput, CoreError> {
    run_command_with_timeout_and_progress(
        bin,
        args,
        runtime,
        timeout_secs,
        Instant::now(),
        false,
        |_| {},
    )
}

pub(crate) fn profile_cli_name(profile: KiteProfile) -> Result<&'static str, CoreError> {
    match profile {
        KiteProfile::Hop => Ok("hop"),
        KiteProfile::Cruise => Ok("cruise"),
        KiteProfile::Soar => Ok("soar"),
        KiteProfile::Apex => Ok("apex"),
        KiteProfile::ApexPlus => Ok("apex+"),
        KiteProfile::Custom => Err(CoreError::InvalidDockingConfig {
            field: "profile".to_string(),
            reason: "real KITE Apex supports named modes: hop, cruise, soar, apex, apex+"
                .to_string(),
        }),
    }
}

pub(crate) fn device_cli_name(dev: ComputeDevice) -> &'static str {
    match dev {
        ComputeDevice::Auto => "auto",
        ComputeDevice::Cpu => "cpu",
        ComputeDevice::Cuda => "cuda",
    }
}

pub(crate) fn quantize_resources_pct(pct: u32) -> &'static str {
    if pct <= 60 {
        "60"
    } else if pct <= 80 {
        "80"
    } else {
        "100"
    }
}

pub(crate) fn push_prepared_dock_flags(
    dir: &Path,
    prepared: &PreparedInputsConfig,
    args: &mut Vec<String>,
) -> Result<(), CoreError> {
    let has_ref = prepared.gnina_reference_sdf.is_some() || prepared.ga_reference_sdf.is_some();
    if has_ref
        && (prepared.vina_receptor_pdbqt.is_none()
            || prepared.vina_ligand_pdbqt.is_none()
            || prepared.ga_receptor_pdbqt.is_none()
            || prepared.gnina_reference_sdf.is_none()
            || prepared.ga_reference_sdf.is_none())
    {
        return Err(CoreError::InvalidDockingConfig {
            field: "prepared_inputs".to_string(),
            reason: "--reference-ligands requires both --vina-pdbqt (receptor & ligand .pdbqt) and --ga-receptor-pdbqt".to_string(),
        });
    }

    if let (Some(vrec), Some(vlig)) = (&prepared.vina_receptor_pdbqt, &prepared.vina_ligand_pdbqt) {
        let rp = write_inline_payload(dir, "vina_receptor.pdbqt", vrec)?;
        let lp = write_inline_payload(dir, "vina_ligand.pdbqt", vlig)?;
        args.push("--vina-pdbqt".to_string());
        args.push(rp.display().to_string());
        args.push(lp.display().to_string());
    } else if prepared.vina_receptor_pdbqt.is_some() || prepared.vina_ligand_pdbqt.is_some() {
        return Err(CoreError::InvalidDockingConfig {
            field: "prepared_inputs".to_string(),
            reason: "--vina-pdbqt requires both receptor PDBQT and query ligand PDBQT".to_string(),
        });
    }

    if let Some(ga_rec) = &prepared.ga_receptor_pdbqt {
        let gp = write_inline_payload(dir, "ga_receptor.pdbqt", ga_rec)?;
        args.push("--ga-receptor-pdbqt".to_string());
        args.push(gp.display().to_string());
    }

    if let (Some(gn_ref), Some(ga_ref)) =
        (&prepared.gnina_reference_sdf, &prepared.ga_reference_sdf)
    {
        let p1 = write_inline_payload(dir, "gnina_reference.sdf", gn_ref)?;
        let p2 = write_inline_payload(dir, "ga_reference.sdf", ga_ref)?;
        args.push("--reference-ligands".to_string());
        args.push(p1.display().to_string());
        args.push(p2.display().to_string());
    }

    Ok(())
}

#[derive(Clone)]
pub(crate) struct ResolvedDockTarget {
    pub(crate) complex: ParsedComplex,
    pub(crate) metals: Vec<ParsedAtom>,
    pub(crate) inputs: PreppedDockingInputs,
    pub(crate) explicit_orders: Option<Vec<u8>>,
    #[allow(dead_code)]
    pub(crate) explicit_h: Vec<[f64; 3]>,
    pub(crate) mol_name: String,
}

/// Resolves the target complex + ligand (`ligand_id` override or crystal ligand) for single docking / scoring.
pub(crate) fn resolve_single_dock_target(
    core: &StudioCore,
    complex_id: &str,
    ligand_id: Option<&str>,
    prep: &PrepConfig,
    grid_box: &GridBox,
) -> Result<ResolvedDockTarget, CoreError> {
    let bundle = core.load_receptor_bundle(complex_id)?;
    let metals = crate::formats::aux_metals_to_parsed_atoms(&bundle.aux);
    let mut complex = bundle.complex;

    let clean_lid = ligand_id.map(str::trim).filter(|s| !s.is_empty());
    let (inputs, explicit_orders, explicit_h, mol_name) = if let Some(lid) = clean_lid {
        let stored = {
            let reg = core.registry().read().map_err(|_| CoreError::Parse {
                id: complex.summary.id.clone(),
                reason: "session registry lock poisoned".to_string(),
            })?;
            reg.get_ligand(lid)
                .cloned()
                .ok_or_else(|| CoreError::LigandNotFound(lid.to_string()))?
        };
        if stored.parsed.atoms.is_empty() {
            return Err(CoreError::NoLigandAtoms(lid.to_string()));
        }
        let mut shifted_atoms = stored.parsed.atoms.clone();
        for a in &mut shifted_atoms {
            a.x = (f64::from(a.x) - complex.centroid[0]) as f32;
            a.y = (f64::from(a.y) - complex.centroid[1]) as f32;
            a.z = (f64::from(a.z) - complex.centroid[2]) as f32;
        }
        complex.ligand_atoms = shifted_atoms;
        complex.summary.ligand_res = stored.item.name.clone();
        complex.summary.ligand_atom_count = complex.ligand_atoms.len();
        let shifted_h: Vec<[f64; 3]> = stored
            .parsed
            .explicit_h
            .iter()
            .map(|&[hx, hy, hz]| {
                [
                    hx - complex.centroid[0],
                    hy - complex.centroid[1],
                    hz - complex.centroid[2],
                ]
            })
            .collect();
        let inputs = prepare_docking_inputs_from_parts(
            &complex,
            &bundle.aux,
            Some(&complex.ligand_atoms),
            Some(&stored.parsed.bonds),
            Some(&shifted_h),
            grid_box,
            prep,
        )?;
        let orders = (!stored.parsed.bond_orders.is_empty()).then_some(stored.parsed.bond_orders);
        (inputs, orders, shifted_h, stored.item.name)
    } else {
        if complex.ligand_atoms.is_empty() {
            return Err(CoreError::NoLigandAtoms(complex.summary.id));
        }
        let inputs = prepare_docking_inputs_from_parts(
            &complex,
            &bundle.aux,
            None,
            None,
            None,
            grid_box,
            prep,
        )?;
        let name = complex.summary.ligand_res.clone();
        (inputs, None, bundle.aux.explicit_ligand_h.clone(), name)
    };

    Ok(ResolvedDockTarget {
        complex,
        metals,
        inputs,
        explicit_orders,
        explicit_h,
        mol_name,
    })
}

/// Executes external `kite` docking and forwards real-time stderr progress updates.
pub(crate) fn run_docking_job_external_with_progress<F>(
    core: &StudioCore,
    spec: &DockingJobSpec,
    mut on_progress: F,
) -> Result<DockingJobResult, CoreError>
where
    F: FnMut(DockingProgressEvent),
{
    let start = Instant::now();
    on_progress(DockingProgressEvent {
        percent: 0,
        stage: "Preparing receptor & ligand inputs".to_string(),
        elapsed_ms: 0,
        detail: None,
    });
    let wants_affinity = spec.affinity.as_ref().is_some_and(|a| a.enabled);
    let bin = resolve_kite_binary_for_job(
        spec.execution.kite_bin_path.as_deref(),
        spec.profile,
        wants_affinity,
    )?;
    if spec.profile == KiteProfile::ApexPlus && !bin.supports_apex_plus {
        return Err(CoreError::InvalidDockingConfig {
            field: "profile".to_string(),
            reason: format!(
                "Apex+ profile requires `kite-apex-plus-aff`, but resolved binary `{}` does not advertise `apex+`",
                clean_display_path(&bin.path)
            ),
        });
    }
    let needs_integrated_affinity =
        wants_affinity && spec.pipeline == ApexPipeline::Dock && bin.supports_boltz2_affinity;
    let needs_stage2_rescore = wants_affinity && !needs_integrated_affinity;
    if needs_stage2_rescore {
        // Fail fast BEFORE running docking if no Tier 2 affinity binary is installed.
        let _ = resolve_affinity_binary(None, core.bundled_bin_dir())?;
    }
    let _gpu_permit = if spec.profile == KiteProfile::ApexPlus || needs_integrated_affinity {
        Some(acquire_gpu_permit(None, Duration::from_secs(spec.execution.timeout_secs.max(60)))?)
    } else {
        None
    };

    let ResolvedDockTarget {
        complex,
        metals,
        inputs,
        explicit_orders,
        explicit_h: _,
        mol_name,
    } = resolve_single_dock_target(
        core,
        &spec.complex_id,
        spec.ligand_id.as_deref(),
        &spec.prep,
        &spec.grid_box,
    )?;

    let temp_guard = TempDirGuard::create("kite_studio_dock")?;
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    let lig_sdf = temp_guard.path.join("ligand.sdf");
    let out_dir = temp_guard.path.join("out");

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

    let pocket_fmt = match spec.pipeline {
        ApexPipeline::Dock => spec.execution.pocket_format,
        ApexPipeline::DockNative | ApexPipeline::GninaOriginal | ApexPipeline::AutoDockVina => {
            PocketFormat::BoxJson
        }
    };
    let (pocket_path, pocket_text) = write_pocket_file(&temp_guard.path, &spec.grid_box, pocket_fmt)?;

    let mut args: Vec<String> = Vec::new();
    match spec.pipeline {
        ApexPipeline::Dock => {
            let mode = profile_cli_name(spec.profile)?;
            args.push("dock".to_string());
            args.push("--mode".to_string());
            args.push(mode.to_string());
            args.push("--output-poses".to_string());
            args.push(if spec.export_all_poses {
                "all".to_string()
            } else {
                spec.num_modes.to_string()
            });
            args.push("--resources".to_string());
            args.push(quantize_resources_pct(spec.runtime.resources_pct).to_string());
            args.push("--device".to_string());
            args.push(device_cli_name(spec.runtime.compute_device).to_string());

            if spec.runtime.use_calibration {
                let cal_path = spec
                    .runtime
                    .calibration_file
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(default_calibration_cache_path);
                if !cal_path.is_file() {
                    return Err(CoreError::InvalidDockingConfig {
                        field: "runtime.calibration_file".to_string(),
                        reason: format!(
                            "calibration file not found at {}; run `Calibrate Host` first",
                            cal_path.display()
                        ),
                    });
                }
                args.push("--calibration".to_string());
                args.push(cal_path.display().to_string());
            }

            push_prepared_dock_flags(&temp_guard.path, &spec.prepared_inputs, &mut args)?;
            if needs_integrated_affinity {
                if let Some(ref aff) = spec.affinity {
                    args.push("--affinity".to_string());
                    args.push("--affinity-mode".to_string());
                    args.push(aff.mode.as_cli_str().to_string());
                    args.push("--affinity-top-k".to_string());
                    args.push(match aff.top_k {
                        Some(k) if k >= 1 => k.to_string(),
                        _ => "all".to_string(),
                    });
                    super::commands::rescore::append_affinity_msa_and_featurizer_flags(
                        &temp_guard.path,
                        aff,
                        bin.tier,
                        true,
                        true,
                        false,
                        &mut args,
                    )?;
                }
            }
            args.push("--".to_string());
            args.push(rec_pdb.display().to_string());
            args.push(lig_sdf.display().to_string());
            args.push(pocket_path.display().to_string());
            args.push(out_dir.display().to_string());
        }
        ApexPipeline::DockNative => {
            args.push("dock-native".to_string());
            args.push(rec_pdb.display().to_string());
            args.push(lig_sdf.display().to_string());
            args.push(pocket_path.display().to_string());
            args.push(out_dir.display().to_string());
        }
        ApexPipeline::GninaOriginal => {
            let rec_pdbqt = if let Some(ref payload) = spec.prepared_inputs.vina_receptor_pdbqt {
                write_inline_payload(&temp_guard.path, "receptor.pdbqt", payload)?
            } else {
                let auto_pdbqt = temp_guard.path.join("receptor_auto.pdbqt");
                write_auto_receptor_pdbqt(&auto_pdbqt, &inputs, complex.centroid)?;
                auto_pdbqt
            };
            args.push("gnina-original".to_string());
            if spec.prepared_inputs.pass_cnn_receptor_pdb {
                args.push("--cnn-receptor-pdb".to_string());
                args.push(rec_pdb.display().to_string());
            }
            args.push(rec_pdbqt.display().to_string());
            args.push(lig_sdf.display().to_string());
            args.push(pocket_path.display().to_string());
            args.push(out_dir.display().to_string());
        }
        ApexPipeline::AutoDockVina => {
            return Err(CoreError::InvalidDockingConfig {
                field: "pipeline".to_string(),
                reason: "AutoDock Vina pipeline must execute through apex::vina".to_string(),
            });
        }
    }

    if spec.pipeline == ApexPipeline::DockNative {
        on_progress(DockingProgressEvent {
            percent: 15,
            stage: "Running KITE3 native physical search".to_string(),
            elapsed_ms: start.elapsed().as_millis() as u64,
            detail: None,
        });
    }

    let out = run_command_with_timeout_and_progress(
        &bin.path,
        &args,
        Some(&spec.runtime),
        spec.execution.timeout_secs,
        start,
        wants_affinity,
        |mut evt| {
            if !wants_affinity {
                evt.percent = ((evt.percent as u16 * 95) / 100) as u8;
                if evt.stage.eq_ignore_ascii_case("Complete") {
                    evt.stage = "CLI finished writing outputs".to_string();
                }
            }
            on_progress(evt);
        },
    )?;
    if !out.success {
        let stderr_str = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let stdout_str = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let detail = match (stderr_str.is_empty(), stdout_str.is_empty()) {
            (false, _) => Some(stderr_str),
            (true, false) => Some(stdout_str),
            (true, true) => None,
        };
        return Err(CoreError::ExternalBinaryFailed {
            message: format!(
                "KITE Apex exited with status {:?} during {:?}",
                out.exit_code, spec.pipeline
            ),
            detail,
        });
    }

    on_progress(DockingProgressEvent {
        percent: 96,
        stage: "Parsing ranked poses & interactions".to_string(),
        elapsed_ms: start.elapsed().as_millis() as u64,
        detail: None,
    });
    let pose_cap = (!spec.export_all_poses).then_some(spec.num_modes as usize);
    let mut result = parse_apex_output_directory(ApexOutputParseContext {
        out_dir: &out_dir,
        pocket_text,
        complex: &complex,
        ligand_id: spec.ligand_id.as_deref(),
        metals: &metals,
        inputs: &inputs,
        pipeline: spec.pipeline,
        profile: spec.profile,
        grid_box: &spec.grid_box,
        seed_fallback: spec.seed,
        bin_path: &bin.path,
        bin_version: &bin.version,
        elapsed_ms: start.elapsed().as_millis() as u64,
        pose_cap,
        affinity_requested: needs_integrated_affinity
            .then(|| spec.affinity.as_ref().map(|a| a.mode).unwrap_or_default()),
        resolved_bin: &bin,
    })?;
    if needs_stage2_rescore {
        if let Some(ref aff) = spec.affinity {
            on_progress(DockingProgressEvent {
                percent: 88,
                stage: "Running Stage 2 Boltz-2 GPU Affinity rescore".to_string(),
                elapsed_ms: start.elapsed().as_millis() as u64,
                detail: None,
            });
            super::commands::rescore::rescore_docking_job_result(
                core,
                &mut result,
                aff,
                None,
                &spec.prep,
            )?;
        }
    }
    on_progress(DockingProgressEvent {
        percent: 100,
        stage: "Complete".to_string(),
        elapsed_ms: start.elapsed().as_millis() as u64,
        detail: None,
    });
    Ok(result)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{clean_display_path, parse_kite_progress_line};

    #[test]
    fn clean_display_path_strips_windows_verbatim_prefixes() {
        assert_eq!(
            clean_display_path(Path::new(r"\\?\C:\foo\bar.exe")),
            r"C:\foo\bar.exe"
        );
        assert_eq!(
            clean_display_path(Path::new(r"\\?\UNC\server\share\kite.exe")),
            r"\\server\share\kite.exe"
        );
        assert_eq!(
            clean_display_path(Path::new("/usr/local/bin/vina")),
            "/usr/local/bin/vina"
        );
    }

    #[test]
    fn parses_real_kite_stderr_progress_lines() {
        assert_eq!(
            parse_kite_progress_line("[<^>--------------------]   0%  Preparing inputs (0.0s)"),
            Some((0, "Preparing inputs".to_string()))
        );
        assert_eq!(
            parse_kite_progress_line(
                "[=====<^>---------------]  25%  QuickVina 2 and GNINA search in parallel (0.5s)"
            ),
            Some((25, "QuickVina 2 and GNINA search in parallel".to_string()))
        );
        assert_eq!(
            parse_kite_progress_line(
                "[===============<^>-----]  75%  Scoring poses with three CNNs (72/72) (8.2s)"
            ),
            Some((75, "Scoring poses with three CNNs (72/72)".to_string()))
        );
        assert_eq!(
            parse_kite_progress_line("[====================<^>] 100%  Complete (8.2s)"),
            Some((100, "Complete".to_string()))
        );
        assert_eq!(
            parse_kite_progress_line("CUDA unavailable. Scoring the complete pool on CPU."),
            None
        );
    }
}
