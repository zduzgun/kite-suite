//! `.kiteproj` reproducibility archive & `RunManifest` agent/MCP tools.

use std::path::PathBuf;
use std::sync::Arc;

use axum::http::StatusCode;
use kite_proto::{
    KiteErrorCode, MdTrajectoryPolicy, ProjectSaveRequest, ProjectViewBookmark, ProvenanceActor,
    StructuredError,
};
use kite_studio_core::{decode_base64_standard, ExternalReferencePolicy};
use serde_json::{json, Value};

use crate::agent::{
    arg_str, core_err_pair, bad_req, validate_allowed_read_path, write_managed_artifact,
    AgentBroker, MAX_AGENT_TEXT_FILE_BYTES,
};

const MAX_AGENT_ARCHIVE_READ_BYTES: u64 = 512 * 1024 * 1024;

fn parse_md_policy(raw: Option<&str>) -> Result<MdTrajectoryPolicy, (StatusCode, StructuredError)> {
    match raw
        .unwrap_or("auto_threshold")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "auto" | "auto_threshold" => Ok(MdTrajectoryPolicy::AutoThreshold),
        "embed" | "always_embed" => Ok(MdTrajectoryPolicy::AlwaysEmbed),
        "external" | "external_ref_only" => Ok(MdTrajectoryPolicy::ExternalRefOnly),
        other => Err(bad_req(
            "md_policy",
            format!("Unsupported md_policy '{other}' (expected auto_threshold, always_embed, or external_ref_only)"),
        )),
    }
}

async fn read_archive_bytes_from_args(
    broker: &AgentBroker,
    args: &Value,
) -> Result<(Vec<u8>, Option<PathBuf>), (StatusCode, StructuredError)> {
    if let Some(raw_path) = arg_str(args, "path") {
        let trimmed = raw_path.trim();
        let normalized_path = if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
            let b = rest.as_bytes();
            if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/') {
                rest
            } else {
                trimmed
            }
        } else {
            trimmed
        };
        let roots = broker.allowed_roots();
        let canon = validate_allowed_read_path(
            normalized_path,
            &["kiteproj"],
            MAX_AGENT_ARCHIVE_READ_BYTES,
            &roots,
        )
        .map_err(|e| (StatusCode::FORBIDDEN, e))?;
        let parent_dir = canon.parent().map(|p| p.to_path_buf());
        let read_path = canon.clone();
        let bytes = tokio::task::spawn_blocking(move || std::fs::read(&read_path))
            .await
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("project read worker join error: {e}"),
                        field: None,
                        detail: None,
                    },
                )
            })?
            .map_err(|err| {
                (
                    StatusCode::BAD_REQUEST,
                    StructuredError {
                        code: KiteErrorCode::IoError,
                        message: format!("Failed to read .kiteproj archive: {err}"),
                        field: Some("path".to_string()),
                        detail: None,
                    },
                )
            })?;
        return Ok((bytes, parent_dir));
    }

    if let Some(b64) = arg_str(args, "content_base64") {
        let max_b64_len = (MAX_AGENT_TEXT_FILE_BYTES as usize).saturating_mul(2);
        if b64.len() > max_b64_len {
            return Err((
                StatusCode::FORBIDDEN,
                StructuredError {
                    code: KiteErrorCode::AccessDenied,
                    message: "Inline content_base64 .kiteproj upload exceeds 64 MiB limit; pass 'path' instead."
                        .to_string(),
                    field: Some("content_base64".to_string()),
                    detail: None,
                },
            ));
        }
        let bytes = decode_base64_standard(b64).map_err(core_err_pair)?;
        return Ok((bytes, None));
    }

    Err(bad_req(
        "path",
        "Provide either 'path' (local .kiteproj file) or 'content_base64'.",
    ))
}

fn compact_warnings(items: &[String]) -> Vec<String> {
    items.iter().take(6).cloned().collect()
}

pub(crate) async fn tool_project_save(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let title = arg_str(&args, "title").map(str::to_string);
    let notes = arg_str(&args, "notes").map(str::to_string);
    let md_trajectory_policy = parse_md_policy(arg_str(&args, "md_policy"))?;
    let name_opt = arg_str(&args, "name")
        .map(str::to_string)
        .or_else(|| title.clone());
    let artifact_dir = broker.artifact_dir();

    let bookmark = broker.ui_relay.current_state().map(|ui| ProjectViewBookmark {
        active_tab: if ui.active_tab.trim().is_empty() {
            None
        } else {
            Some(ui.active_tab)
        },
        active_complex: ui.active_complex,
        active_run_id: ui.active_run_id,
        selected_pose_id: ui.selected_pose_id,
        active_batch_id: None,
        active_md_session_id: ui.md_session_id,
        studio_preset: ui.studio_preset,
        camera: ui.camera,
        view_optics: ui.view_optics,
        residue_overrides: ui.residue_overrides,
        scene_appearance: ui.scene_appearance,
        residue_label_config: ui.residue_label_config,
    });
    let req = ProjectSaveRequest {
        title,
        notes,
        md_trajectory_policy,
        auto_embed_max_bytes: None,
        bookmark,
        campaign: None,
    };

    let core = Arc::clone(&broker.core);
    let (bytes, summary) = tokio::task::spawn_blocking(move || core.save_project(req))
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("project save worker join error: {e}"),
                    field: None,
                    detail: None,
                },
            )
        })?
        .map_err(core_err_pair)?;

    let artifact = write_managed_artifact(
        &artifact_dir,
        "kite_project",
        name_opt.as_deref(),
        "kiteproj",
        "application/vnd.kite-studio.project+zip",
        &bytes,
        None,
    )
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let run_ids: Vec<u32> = summary.run_manifests.iter().map(|r| r.run_id).collect();
    broker.core.append_provenance(
        ProvenanceActor::Agent,
        "kite_project_save",
        json!({
            "project_id": summary.manifest.project_id,
            "title": summary.manifest.title,
            "bytes": artifact.bytes,
        }),
        None,
        Some(summary.manifest.manifest_sha256.clone()),
        Some(json!({ "archive_sha256": summary.archive_sha256 })),
    );

    Ok(json!({
        "artifact": artifact,
        "project_id": summary.manifest.project_id,
        "title": summary.manifest.title,
        "manifest_sha256": summary.manifest.manifest_sha256,
        "archive_sha256": summary.archive_sha256,
        "counts": summary.manifest.counts,
        "run_ids": run_ids,
    }))
}

pub(crate) async fn tool_project_inspect(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let (bytes, _parent_dir) = read_archive_bytes_from_args(broker, &args).await?;
    let core = Arc::clone(&broker.core);
    let report = tokio::task::spawn_blocking(move || {
        core.inspect_project_with_policy(&bytes, None, &ExternalReferencePolicy::Deny)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StructuredError {
                code: KiteErrorCode::InternalError,
                message: format!("project inspect worker join error: {e}"),
                field: None,
                detail: None,
            },
        )
    })?
    .map_err(core_err_pair)?;

    let run_summaries: Vec<Value> = report
        .run_manifests
        .iter()
        .take(12)
        .map(|rm| {
            json!({
                "run_id": rm.run_id,
                "complex_id": rm.complex_id,
                "grade": rm.reproducibility_grade,
                "seed": rm.effective_seed,
            })
        })
        .collect();
    let md_session_ids: Vec<String> = report
        .md_sessions
        .iter()
        .take(12)
        .map(|m| m.session_id.clone())
        .collect();

    Ok(json!({
        "project_id": report.manifest.project_id,
        "title": report.manifest.title,
        "schema_version": report.manifest.schema_version,
        "created_at_ms": report.manifest.created_at_ms,
        "manifest_sha256": report.manifest.manifest_sha256,
        "counts": report.manifest.counts,
        "integrity": {
            "verified": report.integrity.verified,
            "manifest_sha256_ok": report.integrity.manifest_sha256_ok,
            "verified_blob_count": report.integrity.verified_blob_count,
            "tampered_blobs": compact_warnings(&report.integrity.tampered_blobs),
            "fixture_drift_warnings": compact_warnings(&report.integrity.fixture_drift_warnings),
            "binary_drift_warnings": compact_warnings(&report.integrity.binary_drift_warnings),
            "missing_external_trajectories": compact_warnings(&report.integrity.missing_external_trajectories),
        },
        "runs": run_summaries,
        "batch_ids": report.batch_ids.iter().take(12).collect::<Vec<_>>(),
        "md_session_ids": md_session_ids,
    }))
}

pub(crate) async fn tool_project_load(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let (bytes, parent_dir) = read_archive_bytes_from_args(broker, &args).await?;
    let policy = ExternalReferencePolicy::GrantedRoots(broker.allowed_roots());
    let core = Arc::clone(&broker.core);
    let load_resp = tokio::task::spawn_blocking(move || {
        core.load_project_with_policy(&bytes, parent_dir.as_deref(), &policy)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            StructuredError {
                code: KiteErrorCode::InternalError,
                message: format!("project load worker join error: {e}"),
                field: None,
                detail: None,
            },
        )
    })?
    .map_err(core_err_pair)?;

    let md_session_ids: Vec<String> = load_resp
        .restored_md_sessions
        .iter()
        .take(12)
        .map(|m| m.session_id.clone())
        .collect();

    let compact = json!({
        "loaded": true,
        "project_id": load_resp.manifest.project_id,
        "title": load_resp.manifest.title,
        "manifest_sha256": load_resp.manifest.manifest_sha256,
        "integrity": {
            "verified": load_resp.integrity.verified,
            "manifest_sha256_ok": load_resp.integrity.manifest_sha256_ok,
            "verified_blob_count": load_resp.integrity.verified_blob_count,
            "binary_drift_warnings": compact_warnings(&load_resp.integrity.binary_drift_warnings),
            "missing_external_trajectories": compact_warnings(&load_resp.integrity.missing_external_trajectories),
        },
        "restored_complexes_count": load_resp.restored_complexes.len(),
        "restored_ligands_count": load_resp.restored_ligands_count,
        "restored_run_ids": load_resp.restored_run_ids,
        "restored_batch_ids": load_resp.restored_batch_ids,
        "restored_md_session_ids": md_session_ids,
    });

    if broker.ui_relay.current_state().is_some() {
        broker
            .ui_relay
            .notify_ui("sync_project_loaded", json!({ "response": load_resp }));
    }

    Ok(compact)
}
