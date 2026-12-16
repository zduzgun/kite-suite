//! Per-tier `doctor` adapters handling Classic Apex, Apex+ / Apex-Affinity, and standalone `kite-affinity`.

use std::time::Duration;

use kite_proto::{ApexBinaryTier, ApexDoctorReport, ApexDoctorRequest, Boltz2GpuEngineInfo, RuntimeConfig};

use crate::apex::discovery::{resolve_affinity_binary, resolve_kite_binary, ResolvedBinary};
use crate::apex::external::{clean_display_path, device_cli_name, quantize_resources_pct, run_command_with_timeout};
use crate::runtime::process::acquire_gpu_permit;
use crate::CoreError;

fn resolve_doctor_target(req: &ApexDoctorRequest) -> Result<ResolvedBinary, CoreError> {
    if let Some(raw) = req.kite_bin_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(resolved) = resolve_kite_binary(Some(raw)) {
            if resolved.tier != ApexBinaryTier::ClassicApex {
                return Ok(resolved);
            }
            if let Ok(aff) = resolve_affinity_binary(Some(raw), None) {
                return Ok(aff);
            }
            return Ok(resolved);
        }
        return resolve_affinity_binary(Some(raw), None);
    }
    resolve_kite_binary(None)
}

pub(crate) fn parse_doctor_json(
    bin: &ResolvedBinary,
    val: &serde_json::Value,
    cmd_success: bool,
) -> ApexDoctorReport {
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    match bin.tier {
        ApexBinaryTier::ApexAffinity | ApexBinaryTier::ApexPlusAffinity => {
            let gpu_obj = val.get("boltz2_gpu_engine");
            let cnn_obj = val.get("embedded_gnina_cnn");
            let cnn_backend = cnn_obj
                .and_then(|c| c.get("backend"))
                .and_then(|v| v.as_str())
                .unwrap_or("cpu")
                .to_string();
            let cnn_status = cnn_obj
                .and_then(|c| c.get("status"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let status = val
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or(if cmd_success { "ok" } else { "failed" })
                .to_string();
            let gpu_info = gpu_obj.map(|g| Boltz2GpuEngineInfo {
                device: g
                    .get("device")
                    .and_then(|v| v.as_str())
                    .unwrap_or("cuda")
                    .to_string(),
                payload_mb: g.get("payload_mb").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                has_affinity_heads: g
                    .get("has_affinity_heads")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                has_structure_diffusion: g
                    .get("has_structure_diffusion")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                cold_ready_s: g
                    .get("cold_ready_s")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32,
                vram_used_mib: g
                    .get("vram_used_mib")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                vram_total_mib: g
                    .get("vram_total_mib")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
            });
            ApexDoctorReport {
                binary_path: clean_display_path(&bin.path),
                version: val
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&bin.version)
                    .to_string(),
                os: std::env::consts::OS.to_string(),
                arch: std::env::consts::ARCH.to_string(),
                logical_cpus,
                default_cpu_resource_percentage: 80,
                default_cpu_workers: logical_cpus,
                requested_device: "auto".to_string(),
                cnn_device: cnn_backend,
                cuda_build_enabled: gpu_info.is_some(),
                onnx_runtime: None,
                cnn_smoke_passed: status == "ok" || cnn_status.to_ascii_lowercase().contains("passed"),
                cuda_fallback_reason: None,
                error: val
                    .get("error")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                cnn_models: vec![
                    "dense_1_3".to_string(),
                    "dense_1_3_PT_KD_3".to_string(),
                    "crossdock_default2018_KD_4".to_string(),
                ],
                cnn_smoke_poses: if status == "ok" { 1 } else { 0 },
                status,
                binary_tier: bin.tier,
                apex_plus_enabled: val
                    .get("apex_plus_enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(bin.supports_apex_plus),
                boltz2_gpu: gpu_info,
            }
        }
        ApexBinaryTier::AffinityOnly => {
            let status = val
                .get("status")
                .and_then(|v| v.as_str())
                .unwrap_or(if cmd_success { "ok" } else { "failed" })
                .to_string();
            let gpu_info = Boltz2GpuEngineInfo {
                device: val
                    .get("device")
                    .and_then(|v| v.as_str())
                    .unwrap_or("cuda")
                    .to_string(),
                payload_mb: val
                    .get("payload_mb")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32,
                has_affinity_heads: true,
                has_structure_diffusion: false,
                cold_ready_s: val
                    .get("cold_ready_s")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32,
                vram_used_mib: val
                    .get("vram_used_mib")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
                vram_total_mib: val
                    .get("vram_total_mib")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32),
            };
            ApexDoctorReport {
                binary_path: clean_display_path(&bin.path),
                version: bin.version.clone(),
                os: std::env::consts::OS.to_string(),
                arch: std::env::consts::ARCH.to_string(),
                logical_cpus,
                default_cpu_resource_percentage: 80,
                default_cpu_workers: logical_cpus,
                requested_device: "cuda".to_string(),
                cnn_device: gpu_info.device.clone(),
                cuda_build_enabled: true,
                onnx_runtime: None,
                cnn_smoke_passed: status == "ok",
                cuda_fallback_reason: None,
                error: val
                    .get("error")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                cnn_models: Vec::new(),
                cnn_smoke_poses: 0,
                status,
                binary_tier: ApexBinaryTier::AffinityOnly,
                apex_plus_enabled: false,
                boltz2_gpu: Some(gpu_info),
            }
        }
        ApexBinaryTier::ClassicApex => {
            let smoke_ok = val
                .get("cnn_smoke_passed")
                .and_then(|v| v.as_bool())
                .unwrap_or(cmd_success);
            let selected_dev = val
                .get("selected_device")
                .or_else(|| val.get("cnn_device"))
                .and_then(|v| v.as_str())
                .unwrap_or(if smoke_ok { "cpu" } else { "unavailable" })
                .to_string();

            ApexDoctorReport {
                binary_path: clean_display_path(&bin.path),
                version: val
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&bin.version)
                    .to_string(),
                os: val
                    .get("os")
                    .and_then(|v| v.as_str())
                    .unwrap_or(std::env::consts::OS)
                    .to_string(),
                arch: val
                    .get("arch")
                    .and_then(|v| v.as_str())
                    .unwrap_or(std::env::consts::ARCH)
                    .to_string(),
                logical_cpus,
                default_cpu_resource_percentage: val
                    .get("cpu_budget_percent")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(80) as u32,
                default_cpu_workers: val
                    .get("cpu_workers")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(logical_cpus as u64) as usize,
                requested_device: val
                    .get("requested_device")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto")
                    .to_string(),
                cnn_device: selected_dev,
                cuda_build_enabled: val
                    .get("cuda_build_enabled")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                onnx_runtime: val
                    .get("onnx_runtime")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                cnn_smoke_passed: smoke_ok,
                cuda_fallback_reason: val
                    .get("cuda_fallback_reason")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                error: val
                    .get("error")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string()),
                cnn_models: vec![
                    "dense_1_3".to_string(),
                    "dense_1_3_PT_KD_3".to_string(),
                    "crossdock_default2018_KD_4".to_string(),
                ],
                cnn_smoke_poses: if smoke_ok { 1 } else { 0 },
                status: if smoke_ok {
                    "ok".to_string()
                } else {
                    "failed".to_string()
                },
                binary_tier: ApexBinaryTier::ClassicApex,
                apex_plus_enabled: false,
                boltz2_gpu: None,
            }
        }
    }
}

/// Runs `doctor` using per-tier CLI flags and serializes GPU weight unpacks via `GPU_ADMISSION_LOCK`.
pub(crate) fn run_apex_doctor_impl(req: ApexDoctorRequest) -> Result<ApexDoctorReport, CoreError> {
    let bin = resolve_doctor_target(&req)?;
    let _gpu_permit = match bin.tier {
        ApexBinaryTier::ClassicApex => None,
        ApexBinaryTier::ApexAffinity | ApexBinaryTier::ApexPlusAffinity | ApexBinaryTier::AffinityOnly => {
            Some(acquire_gpu_permit(None, Duration::from_secs(120))?)
        }
    };

    let args: Vec<String> = match bin.tier {
        ApexBinaryTier::ClassicApex => {
            let mut a = vec!["doctor".to_string()];
            if let Some(dev) = req.compute_device {
                a.push("--device".to_string());
                a.push(device_cli_name(dev).to_string());
            }
            if let Some(pct) = req.resources_pct {
                a.push("--resources".to_string());
                a.push(quantize_resources_pct(pct).to_string());
            }
            a.push("--json".to_string());
            a
        }
        ApexBinaryTier::ApexAffinity | ApexBinaryTier::ApexPlusAffinity => {
            let mut a = vec!["doctor".to_string(), "--json".to_string()];
            if let Some(w) = req
                .weights_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                a.push("--weights".to_string());
                a.push(w.to_string());
            }
            a
        }
        ApexBinaryTier::AffinityOnly => {
            // Standalone `kite-affinity doctor` prints JSON directly and rejects `--json`.
            let mut a = vec!["doctor".to_string()];
            if let Some(w) = req
                .weights_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                a.push("--weights".to_string());
                a.push(w.to_string());
            }
            a
        }
    };

    let rt = RuntimeConfig {
        ort_dylib_path: req.ort_dylib_path,
        cuda_visible_devices: req.cuda_visible_devices,
        cnn_model_dir: req.cnn_model_dir,
        ..Default::default()
    };

    let out = run_command_with_timeout(&bin.path, &args, Some(&rt), 90)?;
    let stdout_str = String::from_utf8_lossy(&out.stdout);
    let parsed: Option<serde_json::Value> = serde_json::from_str(stdout_str.trim()).ok();

    let Some(val) = parsed else {
        let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(CoreError::ExternalBinaryFailed {
            message: format!("kite doctor did not emit valid JSON (exit {:?})", out.exit_code),
            detail: (!err_tail.is_empty()).then_some(err_tail),
        });
    };

    Ok(parse_doctor_json(&bin, &val, out.success))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn parses_all_three_doctor_json_schemas() {
        let classic = ResolvedBinary {
            path: PathBuf::from("kite.exe"),
            version: "1.0.0-alpha.5".to_string(),
            profiles: vec![],
            tier: ApexBinaryTier::ClassicApex,
            supports_apex_plus: false,
            supports_boltz2_affinity: false,
            supports_universal_rescore: false,
        };
        let v_classic: serde_json::Value = serde_json::json!({
            "cnn_smoke_passed": true,
            "selected_device": "cpu",
            "cpu_budget_percent": 80,
            "cpu_workers": 12
        });
        let r1 = parse_doctor_json(&classic, &v_classic, true);
        assert_eq!(r1.binary_tier, ApexBinaryTier::ClassicApex);
        assert_eq!(r1.cnn_device, "cpu");
        assert!(r1.boltz2_gpu.is_none());

        let plus = ResolvedBinary {
            path: PathBuf::from("kite-apex-plus-aff.exe"),
            version: "1.0.0-alpha.4".to_string(),
            profiles: vec![],
            tier: ApexBinaryTier::ApexPlusAffinity,
            supports_apex_plus: true,
            supports_boltz2_affinity: true,
            supports_universal_rescore: true,
        };
        let v_plus: serde_json::Value = serde_json::json!({
            "status": "ok",
            "binary": "kite-apex-plus-aff",
            "version": "1.0.0-alpha.4",
            "apex_plus_enabled": true,
            "embedded_gnina_cnn": { "status": "passed (3 embedded ONNX models)", "backend": "cpu" },
            "boltz2_gpu_engine": {
                "device": "NVIDIA GeForce RTX 4070 Laptop GPU",
                "payload_mb": 516.9,
                "has_affinity_heads": true,
                "has_structure_diffusion": true,
                "cold_ready_s": 3.6,
                "vram_used_mib": 2171.5,
                "vram_total_mib": 8187.5
            }
        });
        let r2 = parse_doctor_json(&plus, &v_plus, true);
        assert_eq!(r2.binary_tier, ApexBinaryTier::ApexPlusAffinity);
        assert!(r2.apex_plus_enabled);
        let gpu = r2.boltz2_gpu.expect("boltz2_gpu present");
        assert!(gpu.has_structure_diffusion);
        assert!(gpu.has_affinity_heads);
        assert!((gpu.payload_mb - 516.9).abs() < 0.05);

        let aff_only = ResolvedBinary {
            path: PathBuf::from("kite-affinity.exe"),
            version: "kite-affinity".to_string(),
            profiles: vec![],
            tier: ApexBinaryTier::AffinityOnly,
            supports_apex_plus: false,
            supports_boltz2_affinity: true,
            supports_universal_rescore: true,
        };
        let v_aff: serde_json::Value = serde_json::json!({
            "status": "ok",
            "prototype": "proto1-kite-affinity",
            "device": "NVIDIA GeForce RTX 4070 Laptop GPU",
            "payload_mb": 236.75,
            "cold_ready_s": 1.19,
            "vram_used_mib": 2171.5,
            "vram_total_mib": 8187.5
        });
        let r3 = parse_doctor_json(&aff_only, &v_aff, true);
        assert_eq!(r3.binary_tier, ApexBinaryTier::AffinityOnly);
        assert!(!r3.apex_plus_enabled);
        let g3 = r3.boltz2_gpu.expect("aff-only boltz2_gpu present");
        assert!(!g3.has_structure_diffusion);
        assert!(g3.has_affinity_heads);
    }
}
