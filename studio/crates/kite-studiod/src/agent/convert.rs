//! Agent argument validation, recursive security checks, and typed spec deserialization.

use std::path::PathBuf;

use axum::http::StatusCode;
use kite_proto::{
    AffinityConfig, ApexPipeline, GridBox, KiteErrorCode, KiteProfile, ScoringFunction,
    StructuredError,
};
use serde_json::Value;

use super::{
    bad_req, core_err_pair, strip_windows_verbatim_local_drive, validate_allowed_dir_path,
    validate_allowed_read_path, AgentBroker, MAX_AGENT_TEXT_FILE_BYTES,
};

const MAX_AGENT_WEIGHTS_BYTES: u64 = 4 * 1024 * 1024 * 1024;

const FORBIDDEN_DOCK_KEYS: &[&str] = &[
    "kite_bin_path",
    "vina_bin_path",
    "affinity_bin_path",
    "docker_bin_path",
    "custom_template",
    "ort_dylib_path",
    "blender_bin_path",
    "execution",
    "output_path",
    "kite_cnn_model_dir",
    "kite_mmff94_data",
    "env_overrides",
    "calibration_file",
];

/// Recursively inspects JSON objects and arrays for executable/filesystem override keys.
pub(crate) fn contains_forbidden_override_keys(val: &Value) -> Option<&'static str> {
    match val {
        Value::Object(map) => {
            for &key in FORBIDDEN_DOCK_KEYS {
                if let Some(v) = map.get(key) {
                    if !v.is_null() {
                        return Some(key);
                    }
                }
            }
            for child in map.values() {
                if let Some(found) = contains_forbidden_override_keys(child) {
                    return Some(found);
                }
            }
            None
        }
        Value::Array(items) => items.iter().find_map(contains_forbidden_override_keys),
        _ => None,
    }
}

pub(crate) fn parse_pipeline(raw: &str) -> Result<ApexPipeline, (StatusCode, StructuredError)> {
    match raw {
        "vina" => Ok(ApexPipeline::AutoDockVina),
        "dock" => Ok(ApexPipeline::Dock),
        "dock_native" => Ok(ApexPipeline::DockNative),
        "gnina_original" => Ok(ApexPipeline::GninaOriginal),
        other => Err(bad_req(
            "pipeline",
            format!("Unsupported pipeline '{other}'"),
        )),
    }
}

pub(crate) fn parse_scoring(raw: &str) -> Result<ScoringFunction, (StatusCode, StructuredError)> {
    match raw {
        "vina" | "vina_empirical" => Ok(ScoringFunction::VinaEmpirical),
        "vinardo" => Ok(ScoringFunction::Vinardo),
        "apex_consensus" => Ok(ScoringFunction::ApexConsensus),
        "chem_plp" => Ok(ScoringFunction::ChemPlp),
        other => Err(bad_req("scoring", format!("Unsupported scoring '{other}'"))),
    }
}

pub(crate) fn parse_profile(raw: &str) -> Result<KiteProfile, (StatusCode, StructuredError)> {
    match raw {
        "hop" => Ok(KiteProfile::Hop),
        "cruise" => Ok(KiteProfile::Cruise),
        "soar" => Ok(KiteProfile::Soar),
        "apex" => Ok(KiteProfile::Apex),
        "apex+" | "apex_plus" | "apex-plus" => Ok(KiteProfile::ApexPlus),
        other => Err(bad_req("profile", format!("Unsupported profile '{other}'"))),
    }
}

/// Deserializes and validates an optional [`AffinityConfig`] payload, enforcing safe local `.a3m` paths.
pub(crate) fn parse_and_validate_affinity(
    val: Option<&Value>,
    allowed_roots: &[PathBuf],
) -> Result<Option<AffinityConfig>, (StatusCode, StructuredError)> {
    let Some(raw_val) = val.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let mut cfg: AffinityConfig = serde_json::from_value(raw_val.clone())
        .map_err(|e| bad_req("affinity", format!("Invalid AffinityConfig: {e}")))?;
    let mut validated_paths = Vec::with_capacity(cfg.msa_paths.len());
    for entry in &cfg.msa_paths {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (chain_prefix, path_part) = if let Some((c, rest)) = trimmed.split_once(':') {
            let is_windows_drive = c.len() == 1
                && c.chars().all(|ch| ch.is_ascii_alphabetic())
                && (rest.starts_with('\\') || rest.starts_with('/'));
            if !is_windows_drive
                && !c.is_empty()
                && c.len() <= 4
                && c.chars().all(|ch| ch.is_ascii_alphanumeric())
            {
                (Some(c), rest)
            } else {
                (None, trimmed)
            }
        } else {
            (None, trimmed)
        };
        let canon = validate_allowed_read_path(
            path_part,
            &["a3m", "gz"],
            MAX_AGENT_TEXT_FILE_BYTES,
            allowed_roots,
        )
        .map_err(|e| (StatusCode::FORBIDDEN, e))?;
        let canon_str = strip_windows_verbatim_local_drive(&canon.to_string_lossy());
        if let Some(ch) = chain_prefix {
            validated_paths.push(format!("{ch}:{canon_str}"));
        } else {
            validated_paths.push(canon_str);
        }
    }
    cfg.msa_paths = validated_paths;
    if let Some(ref w_raw) = cfg.weights_path {
        let trimmed = w_raw.trim();
        if trimmed.is_empty() {
            cfg.weights_path = None;
        } else {
            let canon = validate_allowed_read_path(
                trimmed,
                &["kaff", "kaff2"],
                MAX_AGENT_WEIGHTS_BYTES,
                allowed_roots,
            )
            .map_err(|e| (StatusCode::FORBIDDEN, e))?;
            cfg.weights_path = Some(strip_windows_verbatim_local_drive(&canon.to_string_lossy()));
        }
    }
    if let Some(ref cache_raw) = cfg.msa_cache_dir {
        let trimmed = cache_raw.trim();
        if trimmed.is_empty() {
            cfg.msa_cache_dir = None;
        } else {
            let canon = validate_allowed_dir_path(trimmed, allowed_roots)
                .map_err(|e| (StatusCode::FORBIDDEN, e))?;
            cfg.msa_cache_dir = Some(strip_windows_verbatim_local_drive(&canon.to_string_lossy()));
        }
    }
    Ok(Some(cfg))
}

pub(crate) fn resolve_box_or_auto(
    broker: &AgentBroker,
    args: &Value,
    complex_id: &str,
) -> Result<GridBox, (StatusCode, StructuredError)> {
    if let Some(box_val) = args.get("grid_box").filter(|v| !v.is_null()) {
        if let Some(obj) = box_val.as_object() {
            let has_center = obj.get("center").is_some_and(|v| !v.is_null());
            let has_size = obj.get("size").is_some_and(|v| !v.is_null());
            if !has_center && !has_size {
                let padding = obj
                    .get("padding_angstrom")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(4.0) as f32;
                return broker
                    .core
                    .auto_grid_box(complex_id, padding)
                    .map_err(core_err_pair);
            }
        }
        serde_json::from_value::<GridBox>(box_val.clone())
            .map_err(|e| bad_req("grid_box", format!("Invalid grid_box: {e}")))
    } else if let Some(cached) = broker.core.get_cached_grid_box(complex_id) {
        Ok(cached)
    } else {
        broker
            .core
            .auto_grid_box(complex_id, 4.0)
            .map_err(core_err_pair)
    }
}

pub(crate) fn forbidden_override_response(key: &'static str) -> (StatusCode, StructuredError) {
    (
        StatusCode::FORBIDDEN,
        StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: format!(
                "Executable or arbitrary filesystem override '{key}' is disabled for AI agent tokens."
            ),
            field: Some(key.to_string()),
            detail: None,
        },
    )
}
