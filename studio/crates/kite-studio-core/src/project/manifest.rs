use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use kite_proto::{
    ApexPipeline, BatchDockingReport, BinaryFingerprint, DockingJobResult, DockingJobSpec,
    ReproducibilityGrade, RunManifest,
};

use crate::sha256::{sha256_hex, sha256_reader};
use crate::{current_epoch_ms, StudioCore};

type BinaryDigestCacheKey = (PathBuf, u128, u64);
static BIN_SHA256_CACHE: OnceLock<Mutex<BTreeMap<BinaryDigestCacheKey, (String, u64)>>> =
    OnceLock::new();

pub(crate) fn hash_json_sha256<T: serde::Serialize>(val: &T) -> String {
    serde_json::to_vec(val)
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_default()
}

/// Computes a streaming SHA-256 [`BinaryFingerprint`] cached by `(canonical_path, mtime, bytes)`.
pub fn fingerprint_binary(
    role: &str,
    binary_path: &str,
    binary_version: &str,
    gpu_device: Option<&str>,
) -> BinaryFingerprint {
    let trimmed_path = binary_path.trim();
    let (sha256, file_bytes) = if !trimmed_path.is_empty() {
        let p = Path::new(trimmed_path);
        if p.is_file() {
            if let (Ok(canon), Ok(meta)) = (fs::canonicalize(p), fs::metadata(p)) {
                let mtime_ns = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let len = meta.len();
                let key = (canon.clone(), mtime_ns, len);
                let cache = BIN_SHA256_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
                let cached = cache.lock().ok().and_then(|g| g.get(&key).cloned());
                if let Some((digest, sz)) = cached {
                    (Some(digest), Some(sz))
                } else if let Ok(file) = File::open(&canon) {
                    if let Ok((digest, sz)) = sha256_reader(file) {
                        if let Ok(mut g) = cache.lock() {
                            g.insert(key, (digest.clone(), sz));
                        }
                        (Some(digest), Some(sz))
                    } else {
                        (None, Some(len))
                    }
                } else {
                    (None, Some(len))
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    BinaryFingerprint {
        role: role.to_string(),
        binary_path: trimmed_path.to_string(),
        binary_version: binary_version.trim().to_string(),
        sha256,
        file_bytes,
        host_os: std::env::consts::OS.to_string(),
        host_arch: std::env::consts::ARCH.to_string(),
        gpu_device: gpu_device
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
    }
}

pub(crate) fn receptor_sha256_for_complex(core: &StudioCore, complex_id: &str) -> String {
    if let Ok(reg) = core.registry().read() {
        if let Some(stored) = reg.get_receptor(complex_id) {
            return sha256_hex(stored.raw_text.as_bytes());
        }
    }
    if let Ok(path) = core.resolve_pdb_path(complex_id) {
        if let Ok(file) = File::open(path) {
            if let Ok((digest, _)) = sha256_reader(file) {
                return digest;
            }
        }
    }
    if let Ok(complex) = core.load_complex(complex_id) {
        return hash_json_sha256(&complex);
    }
    String::new()
}

pub(crate) fn ligand_sha256_for_spec(core: &StudioCore, ligand_id: Option<&str>) -> Option<String> {
    let lid = ligand_id.map(str::trim).filter(|s| !s.is_empty())?;
    let reg = core.registry().read().ok()?;
    let stored = reg.get_ligand(lid)?;
    Some(hash_json_sha256(stored))
}

/// Captures an immutable cryptographic [`RunManifest`] for a completed or rescored docking run.
pub fn build_run_manifest(
    core: &StudioCore,
    run_id: u32,
    spec: &DockingJobSpec,
    result: &DockingJobResult,
) -> RunManifest {
    let gpu_dev = (!result.cnn_device.trim().is_empty()
        && !result.cnn_device.eq_ignore_ascii_case("cpu"))
    .then_some(result.cnn_device.as_str());

    let primary_fp = fingerprint_binary(
        "docking",
        &result.binary_path,
        &result.binary_version,
        gpu_dev,
    );
    let has_pinned_primary = primary_fp.sha256.is_some();

    let mut binaries = vec![primary_fp];
    if let Some(ref aff) = result.boltz2_affinity {
        let aff_path = aff.binary_path.as_deref().unwrap_or("").trim();
        let aff_ver = aff
            .binary_version
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("boltz2-affinity");
        let aff_gpu = (!aff.gpu_device.trim().is_empty()).then_some(aff.gpu_device.as_str());
        binaries.push(fingerprint_binary("boltz2_affinity", aff_path, aff_ver, aff_gpu));
    }

    let reproducibility_grade = if !has_pinned_primary {
        ReproducibilityGrade::ExternalUnpinned
    } else if result.pipeline == ApexPipeline::AutoDockVina && result.boltz2_affinity.is_none() {
        ReproducibilityGrade::ExactDeterministic
    } else {
        ReproducibilityGrade::GpuStochasticSeeded
    };

    let receptor_sha256 = receptor_sha256_for_complex(core, &result.complex_id);
    let ligand_sha256 = ligand_sha256_for_spec(
        core,
        result.ligand_id.as_deref().or(spec.ligand_id.as_deref()),
    );
    let prep_sha256 = hash_json_sha256(&spec.prep);
    let grid_box_sha256 = hash_json_sha256(&result.grid_box);
    let output_poses_sha256 = hash_json_sha256(&result.poses);

    RunManifest {
        manifest_version: kite_proto::KITE_RUN_MANIFEST_VERSION.to_string(),
        run_id,
        captured_at_ms: current_epoch_ms(),
        complex_id: result.complex_id.clone(),
        ligand_id: result.ligand_id.clone().or_else(|| spec.ligand_id.clone()),
        pipeline: result.pipeline,
        profile: result.profile,
        receptor_sha256,
        ligand_sha256,
        prep_sha256,
        grid_box_sha256,
        output_poses_sha256,
        effective_seed: result.seed,
        reproducibility_grade,
        binaries,
    }
}

pub(crate) fn build_batch_stage_fingerprints(
    core: &StudioCore,
    report: &BatchDockingReport,
) -> Vec<BinaryFingerprint> {
    let mut fps = vec![fingerprint_binary(
        "batch_stage_a",
        &report.binary_path,
        &report.binary_version,
        None,
    )];
    if report.boltz2_affinity_enabled {
        let caps_aff = crate::apex::discovery::resolve_affinity_binary_with_fallback(
            None,
            core.bundled_bin_dir(),
        )
        .ok();
        let aff_path = caps_aff
            .as_ref()
            .map(|b| crate::apex::external::clean_display_path(&b.path))
            .unwrap_or_default();
        let aff_ver = caps_aff
            .as_ref()
            .map(|b| b.version.clone())
            .unwrap_or_else(|| "boltz2-affinity".to_string());
        fps.push(fingerprint_binary(
            "batch_stage_b",
            &aff_path,
            &aff_ver,
            report.boltz2_gpu_device.as_deref(),
        ));
    }
    fps
}
