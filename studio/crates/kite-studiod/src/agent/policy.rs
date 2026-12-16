//! Centralized Rust authorization & human-approval policy across all 24 KITE Studio tools.
//!
//! Policy is enforced unconditionally in Rust regardless of caller (external HTTP/MCP or internal AI Co-Pilot).

use std::collections::BTreeMap;

use axum::http::StatusCode;
use kite_proto::{ExternalDockerDriver, KiteProfile, StructuredError};
use kite_studio_core::sha256::sha256_hex;
use serde_json::{json, Value};

use crate::agent::convert::{
    contains_forbidden_override_keys, forbidden_override_response, parse_and_validate_affinity,
    parse_pipeline, parse_profile, parse_scoring,
};
use crate::agent::{
    arg_str, bad_req, req_str, validate_allowed_read_path, AgentBroker, MAX_AGENT_TEXT_FILE_BYTES,
};

/// Metadata key stripped before policy hashing & tool dispatch; carries an approved `PendingApproval` ID.
pub const APPROVAL_META_KEY: &str = "_approval_id";

const MAX_AGENT_ARCHIVE_READ_BYTES: u64 = 512 * 1024 * 1024;
const MAX_AGENT_WEIGHTS_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalEnforcement {
    /// Interactive desktop / live-browser / in-app Co-Pilot sessions require explicit UI confirmation.
    InteractiveRequired,
    /// Explicit headless CLI daemon mode (`daemon-headless`) executes pre-authorized batches directly.
    HeadlessPreAuthorized,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallerKind {
    ExternalHttp,
    InAppCopilot,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ApprovalRequirement {
    pub category: String,
    pub summary: String,
    pub action_sha256: String,
    pub details: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PolicyDecision {
    AllowImmediate,
    RequireApproval(ApprovalRequirement),
    Deny(StructuredError),
}

/// Removes `_approval_id` (if supplied) from raw tool arguments prior to canonical hashing and execution.
pub fn strip_approval_meta(raw_args: &Value) -> (Value, Option<String>) {
    let mut cloned = raw_args.clone();
    let mut approval_id = None;
    if let Some(obj) = cloned.as_object_mut() {
        if let Some(val) = obj.remove(APPROVAL_META_KEY) {
            if let Some(s) = val.as_str() {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    approval_id = Some(trimmed.to_string());
                }
            }
        }
    }
    (cloned, approval_id)
}

fn push_canonical_json(out: &mut String, val: &Value) {
    match val {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            if let Ok(encoded) = serde_json::to_string(s) {
                out.push_str(&encoded);
            }
        }
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_canonical_json(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let sorted: BTreeMap<&str, &Value> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (i, (k, v)) in sorted.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Ok(k_enc) = serde_json::to_string(k) {
                    out.push_str(&k_enc);
                }
                out.push(':');
                push_canonical_json(out, v);
            }
            out.push('}');
        }
    }
}

/// Returns a recursively key-sorted JSON representation safe for hashing or equality comparison.
pub fn canonicalize_json(val: &Value) -> Value {
    match val {
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_json).collect()),
        Value::Object(map) => {
            let mut sorted: Vec<(&String, &Value)> = map.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), canonicalize_json(v));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Computes a deterministic SHA-256 commitment binding `(tool, clean_args)`.
pub fn compute_action_sha256(tool: &str, clean_args: &Value) -> String {
    let payload = json!({
        "tool": tool.trim(),
        "arguments": clean_args,
    });
    let mut canonical = String::new();
    push_canonical_json(&mut canonical, &payload);
    sha256_hex(canonical.as_bytes())
}

fn validate_optional_weights_for_policy(
    raw: Option<&str>,
    roots: &[std::path::PathBuf],
) -> Result<(), (StatusCode, StructuredError)> {
    let Some(w) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    validate_allowed_read_path(w, &["kaff", "kaff2"], MAX_AGENT_WEIGHTS_BYTES, roots)
        .map_err(|e| (StatusCode::FORBIDDEN, e))?;
    Ok(())
}

/// Evaluates whether the normalized effective action is allowed immediately or requires user confirmation.
pub fn evaluate_tool_policy(
    broker: &AgentBroker,
    tool: &str,
    clean_args: &Value,
) -> Result<PolicyDecision, (StatusCode, StructuredError)> {
    if let Some(forbidden) = contains_forbidden_override_keys(clean_args) {
        return Err(forbidden_override_response(forbidden));
    }

    let trimmed_tool = tool.trim();
    let roots = broker.allowed_roots();

    match trimmed_tool {
        "kite_dock" => {
            let mut target_ids: Vec<String> = Vec::new();
            if let Some(arr) = clean_args.get("targets").and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(cid) = entry
                        .get("complex_id")
                        .and_then(|v| v.as_str())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        target_ids.push(cid.to_string());
                    } else if let Some(cid) = entry.as_str().map(str::trim).filter(|s| !s.is_empty())
                    {
                        target_ids.push(cid.to_string());
                    }
                }
            } else if let Some(arr) = clean_args.get("complex_ids").and_then(|v| v.as_array()) {
                for entry in arr {
                    if let Some(cid) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        target_ids.push(cid.to_string());
                    }
                }
            }
            let is_multi_protein = !target_ids.is_empty();
            let complex_id = if is_multi_protein {
                target_ids.join(", ")
            } else {
                req_str(clean_args, "complex_id")?.to_string()
            };
            let profile = parse_profile(arg_str(clean_args, "profile").unwrap_or("apex"))?;
            let default_pipeline = if profile == KiteProfile::ApexPlus {
                "dock"
            } else {
                "vina"
            };
            let pipeline = parse_pipeline(arg_str(clean_args, "pipeline").unwrap_or(default_pipeline))?;
            let _scoring = parse_scoring(arg_str(clean_args, "scoring").unwrap_or("vinardo"))?;
            let affinity_cfg = parse_and_validate_affinity(clean_args.get("affinity"), &roots)?;

            let ligand_ids: Vec<String> = clean_args
                .get("ligand_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();
            let batch_flag = clean_args
                .get("batch")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let is_batch = is_multi_protein || batch_flag || ligand_ids.len() > 1;
            let affinity_enabled = (profile == KiteProfile::ApexPlus)
                || affinity_cfg.as_ref().is_some_and(|a| a.enabled);

            if !is_batch && !affinity_enabled {
                return Ok(PolicyDecision::AllowImmediate);
            }

            let effective_ligand_count = if is_batch {
                if ligand_ids.is_empty() {
                    broker.core.list_ligands().len()
                } else {
                    ligand_ids.len()
                }
            } else {
                1
            };
            let category = if is_batch {
                "batch_docking"
            } else {
                "gpu_affinity"
            };
            let summary = if is_multi_protein {
                let n_targets = target_ids.len();
                if affinity_enabled {
                    format!(
                        "Multi-protein matrix docking + Boltz-2 GPU Affinity ({n_targets} proteins × {effective_ligand_count} ligands, profile={profile:?}, pipeline={pipeline:?})"
                    )
                } else {
                    format!(
                        "Multi-protein matrix docking ({n_targets} proteins × {effective_ligand_count} ligands, profile={profile:?}, pipeline={pipeline:?})"
                    )
                }
            } else if is_batch && affinity_enabled {
                format!(
                    "Batch docking + Boltz-2 GPU Affinity on {complex_id} ({effective_ligand_count} ligands, profile={profile:?}, pipeline={pipeline:?})"
                )
            } else if is_batch {
                format!(
                    "Batch docking on {complex_id} ({effective_ligand_count} ligands, profile={profile:?})"
                )
            } else {
                format!(
                    "Boltz-2 GPU Affinity docking on {complex_id} (profile={profile:?}, pipeline={pipeline:?})"
                )
            };

            Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                category: category.to_string(),
                summary,
                action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                details: json!({
                    "complex_id": complex_id,
                    "targets": target_ids,
                    "is_multi_protein": is_multi_protein,
                    "is_batch": is_batch,
                    "ligand_count": effective_ligand_count,
                    "profile": format!("{profile:?}").to_ascii_lowercase(),
                    "affinity_enabled": affinity_enabled,
                }),
            }))
        }
        "kite_rescore" => {
            let complex_id = req_str(clean_args, "complex_id")?.to_string();
            let _ = parse_and_validate_affinity(clean_args.get("affinity"), &roots)?;
            if let Some(raw_path) = arg_str(clean_args, "poses_path") {
                validate_allowed_read_path(
                    raw_path,
                    &["sdf", "pdbqt", "mol2", "pdb"],
                    MAX_AGENT_TEXT_FILE_BYTES,
                    &roots,
                )
                .map_err(|e| (StatusCode::FORBIDDEN, e))?;
            }
            let run_id = clean_args.get("run_id").and_then(|v| v.as_u64());
            let summary = if let Some(rid) = run_id {
                format!("Boltz-2 GPU Affinity rescore on {complex_id} (run #{rid})")
            } else {
                format!("Boltz-2 GPU Affinity rescore on {complex_id}")
            };
            Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                category: "gpu_rescore".to_string(),
                summary,
                action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                details: json!({
                    "complex_id": complex_id,
                    "run_id": run_id,
                    "gpu_affinity": true,
                }),
            }))
        }
        "kite_batch_rescore" => {
            let batch_id = req_str(clean_args, "batch_id")?.to_string();
            let _ = parse_and_validate_affinity(clean_args.get("affinity"), &roots)?;
            let top_n = clean_args
                .get("top_n_ligands")
                .and_then(|v| v.as_u64())
                .unwrap_or(10)
                .clamp(1, 500);
            Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                category: "gpu_rescore".to_string(),
                summary: format!(
                    "Stage B Boltz-2 GPU Affinity rescore on batch {batch_id} (top {top_n} ligands)"
                ),
                action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                details: json!({
                    "batch_id": batch_id,
                    "top_n_ligands": top_n,
                    "gpu_affinity": true,
                }),
            }))
        }
        "kite_affinity" => {
            let action = arg_str(clean_args, "action")
                .or_else(|| arg_str(clean_args, "mode"))
                .ok_or_else(|| bad_req("action", "Missing required string 'action'"))?;
            match action {
                "doctor" | "validate" => Ok(PolicyDecision::AllowImmediate),
                "score_batch" => {
                    let complex_id = req_str(clean_args, "complex_id")?.to_string();
                    let poses_paths: Vec<String> = clean_args
                        .get("poses_paths")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(|s| s.trim().to_string()))
                                .filter(|s| !s.is_empty())
                                .collect()
                        })
                        .unwrap_or_default();
                    if poses_paths.is_empty() {
                        return Err(bad_req(
                            "poses_paths",
                            "score_batch requires a non-empty poses_paths array",
                        ));
                    }
                    for raw_p in &poses_paths {
                        validate_allowed_read_path(
                            raw_p,
                            &["sdf", "pdbqt", "mol2", "pdb"],
                            MAX_AGENT_TEXT_FILE_BYTES,
                            &roots,
                        )
                        .map_err(|e| (StatusCode::FORBIDDEN, e))?;
                    }
                    let _ = parse_and_validate_affinity(clean_args.get("affinity"), &roots)?;
                    validate_optional_weights_for_policy(arg_str(clean_args, "weights_path"), &roots)?;
                    let count = poses_paths.len();
                    Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                        category: "gpu_affinity".to_string(),
                        summary: format!(
                            "Boltz-2 warm-GPU batch pose scoring on {complex_id} ({count} pose files)"
                        ),
                        action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                        details: json!({
                            "action": "score_batch",
                            "complex_id": complex_id,
                            "file_count": count,
                            "gpu_affinity": true,
                        }),
                    }))
                }
                "apex_support" => {
                    let complex_id = req_str(clean_args, "complex_id")?.to_string();
                    let _ = parse_and_validate_affinity(clean_args.get("affinity"), &roots)?;
                    validate_optional_weights_for_policy(arg_str(clean_args, "weights_path"), &roots)?;
                    Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                        category: "gpu_affinity".to_string(),
                        summary: format!(
                            "Standalone kite2 RePaint AtomDiffusion pose generation + Affinity on {complex_id}"
                        ),
                        action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                        details: json!({
                            "action": "apex_support",
                            "complex_id": complex_id,
                            "gpu_affinity": true,
                        }),
                    }))
                }
                "run_docker" => {
                    let complex_id = req_str(clean_args, "complex_id")?.to_string();
                    let driver_str = arg_str(clean_args, "driver").unwrap_or("vina");
                    let _driver = match driver_str {
                        "vina" => ExternalDockerDriver::Vina,
                        "qvina2" => ExternalDockerDriver::Qvina2,
                        "smina" => ExternalDockerDriver::Smina,
                        "gnina" => ExternalDockerDriver::Gnina,
                        "kite" => ExternalDockerDriver::Kite,
                        other => {
                            return Err(bad_req(
                                "driver",
                                format!("Agent tokens only permit preset drivers (vina|qvina2|smina|gnina|kite), got '{other}'"),
                            ));
                        }
                    };
                    let _ = parse_and_validate_affinity(clean_args.get("affinity"), &roots)?;
                    validate_optional_weights_for_policy(arg_str(clean_args, "weights_path"), &roots)?;
                    Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                        category: "gpu_affinity".to_string(),
                        summary: format!(
                            "External preset docker ({driver_str}) + Boltz-2 GPU Affinity on {complex_id}"
                        ),
                        action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                        details: json!({
                            "action": "run_docker",
                            "complex_id": complex_id,
                            "driver": driver_str,
                            "gpu_affinity": true,
                        }),
                    }))
                }
                other => Err(bad_req(
                    "action",
                    format!("Unsupported kite_affinity action '{other}'"),
                )),
            }
        }
        "kite_project_load" => {
            let source_label = if let Some(raw_path) = arg_str(clean_args, "path") {
                let normalized = raw_path
                    .trim()
                    .strip_prefix(r"\\?\")
                    .filter(|rest| {
                        let b = rest.as_bytes();
                        b.len() >= 3
                            && b[0].is_ascii_alphabetic()
                            && b[1] == b':'
                            && (b[2] == b'\\' || b[2] == b'/')
                    })
                    .unwrap_or(raw_path.trim());
                let canon = validate_allowed_read_path(
                    normalized,
                    &["kiteproj"],
                    MAX_AGENT_ARCHIVE_READ_BYTES,
                    &roots,
                )
                .map_err(|e| (StatusCode::FORBIDDEN, e))?;
                canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("project.kiteproj")
                    .to_string()
            } else if let Some(b64) = arg_str(clean_args, "content_base64") {
                let max_b64_len = (MAX_AGENT_TEXT_FILE_BYTES as usize).saturating_mul(2);
                if b64.len() > max_b64_len {
                    return Err((
                        StatusCode::FORBIDDEN,
                        StructuredError {
                            code: kite_proto::KiteErrorCode::AccessDenied,
                            message: "Inline content_base64 .kiteproj upload exceeds 64 MiB limit; pass 'path' instead."
                                .to_string(),
                            field: Some("content_base64".to_string()),
                            detail: None,
                        },
                    ));
                }
                "inline base64 .kiteproj archive".to_string()
            } else {
                return Err(bad_req(
                    "path",
                    "Provide either 'path' (local .kiteproj file) or 'content_base64'.",
                ));
            };

            Ok(PolicyDecision::RequireApproval(ApprovalRequirement {
                category: "project_load".to_string(),
                summary: format!("Replace current workspace state by loading .kiteproj ({source_label})"),
                action_sha256: compute_action_sha256(trimmed_tool, clean_args),
                details: json!({
                    "source": source_label,
                    "replaces_session": true,
                }),
            }))
        }
        _ => Ok(PolicyDecision::AllowImmediate),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use kite_studio_core::StudioCore;

    #[test]
    fn strip_and_action_hash_ignore_key_order_and_approval_meta() {
        let a = json!({
            "_approval_id": "appr_1",
            "complex_id": "2HYY",
            "batch": true,
            "affinity": { "enabled": true, "top_k": 5 }
        });
        let b = json!({
            "affinity": { "top_k": 5, "enabled": true },
            "batch": true,
            "complex_id": "2HYY"
        });
        let (clean_a, meta_a) = strip_approval_meta(&a);
        let (clean_b, meta_b) = strip_approval_meta(&b);
        assert_eq!(meta_a.as_deref(), Some("appr_1"));
        assert_eq!(meta_b, None);
        assert_eq!(
            compute_action_sha256("kite_dock", &clean_a),
            compute_action_sha256("kite_dock", &clean_b)
        );
    }

    #[test]
    fn dock_single_vs_batch_and_affinity_classification() {
        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures");
        let broker = AgentBroker::new(std::sync::Arc::new(StudioCore::new(fixtures)));

        let single = json!({ "complex_id": "2HYY", "profile": "hop", "pipeline": "dock" });
        assert!(matches!(
            evaluate_tool_policy(&broker, "kite_dock", &single).unwrap(),
            PolicyDecision::AllowImmediate
        ));

        let batch = json!({ "complex_id": "2HYY", "batch": true });
        assert!(matches!(
            evaluate_tool_policy(&broker, "kite_dock", &batch).unwrap(),
            PolicyDecision::RequireApproval(_)
        ));

        let apex_plus = json!({ "complex_id": "2HYY", "profile": "apex+" });
        assert!(matches!(
            evaluate_tool_policy(&broker, "kite_dock", &apex_plus).unwrap(),
            PolicyDecision::RequireApproval(_)
        ));

        let doctor = json!({ "action": "doctor" });
        assert!(matches!(
            evaluate_tool_policy(&broker, "kite_affinity", &doctor).unwrap(),
            PolicyDecision::AllowImmediate
        ));

        let multi = json!({
            "targets": [
                { "complex_id": "2HYY", "box_mode": "auto" },
                { "complex_id": "3HTB", "box_mode": "blind" }
            ],
            "ligand_ids": ["lig_1", "lig_2", "lig_3"],
            "pipeline": "vina"
        });
        match evaluate_tool_policy(&broker, "kite_dock", &multi).unwrap() {
            PolicyDecision::RequireApproval(req) => {
                assert_eq!(req.category, "batch_docking");
                assert!(req.summary.contains("2 proteins"));
                assert!(req.summary.contains("3 ligands"));
                assert_eq!(req.details["is_multi_protein"], json!(true));
            }
            other => panic!("expected RequireApproval for multi-protein dock, got {other:?}"),
        }
    }
}
