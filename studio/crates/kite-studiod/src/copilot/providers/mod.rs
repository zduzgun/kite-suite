//! LLM & Local CLI provider adapters + shared bounded tool-execution runner.

pub mod anthropic;
pub mod gemini;
pub mod local_cli;
pub mod openai_compat;

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use kite_proto::{
    ApprovalStatus, BatchItemStatus, CopilotAttachment, CopilotRankingRow, CopilotStreamEvent,
    CopilotToolCallStep, KiteErrorCode, PendingApprovalSummary, StructuredError,
};
use serde_json::{json, Map, Value};
use tokio::sync::Notify;

use crate::agent::disclosure::{finalize_error_body, sanitize_agent_string};
use crate::agent::policy::{ToolCallerKind, APPROVAL_META_KEY};
use crate::agent::{cap_reply_json, strip_windows_verbatim_local_drive, AgentBroker, MAX_AGENT_REPLY_BYTES};

use super::credentials::redact_secret;

pub const MAX_TOOL_ITERATIONS: usize = 16;
pub const APPROVAL_WAIT_TIMEOUT: Duration = Duration::from_secs(120);

/// Internal-only endpoint overrides used by unit tests to hit local `axum` mock servers.
#[derive(Debug, Clone, Default)]
pub struct CopilotEndpointOverrides {
    pub gemini_origin: Option<String>,
    pub anthropic_origin: Option<String>,
}

/// Shared execution context passed into each provider's multi-step turn loop.
pub struct CopilotTurnRuntime<'a> {
    pub turn_id: &'a str,
    pub broker: &'a AgentBroker,
    pub cancelled: &'a AtomicBool,
    pub cancel_notify: &'a Notify,
    pub active_secret: Option<&'a str>,
    pub emit: &'a (dyn Fn(CopilotStreamEvent) + Send + Sync),
    pub tool_steps: &'a Mutex<Vec<CopilotToolCallStep>>,
    pub overrides: &'a CopilotEndpointOverrides,
    pub granted_paths: &'a [String],
    pub attachments: &'a Mutex<Vec<CopilotAttachment>>,
}

impl<'a> CopilotTurnRuntime<'a> {
    pub fn emit_event(&self, event: CopilotStreamEvent) {
        (self.emit)(event);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Executes a single KITE Studio tool on behalf of the in-app Co-Pilot (`ToolCallerKind::InAppCopilot`),
/// seamlessly pausing for inline 1-click user confirmation whenever policy requires `PendingApproval`.
pub async fn execute_copilot_tool(
    runtime: &CopilotTurnRuntime<'_>,
    call_id: &str,
    tool: &str,
    raw_arguments: Value,
) -> Result<(Value, bool), StructuredError> {
    if runtime.is_cancelled() {
        return Err(StructuredError {
            code: KiteErrorCode::BatchCancelled,
            message: "Co-Pilot turn cancelled before running tool.".to_string(),
            field: None,
            detail: None,
        });
    }

    let tool_clean = tool.trim().to_string();
    let args_obj = normalize_args_value(raw_arguments);
    let args_preview = summarize_args(&args_obj);
    runtime.broker.touch_activity();

    {
        let mut steps = runtime.tool_steps.lock().expect("tool_steps poisoned");
        steps.push(CopilotToolCallStep {
            call_id: call_id.to_string(),
            tool: tool_clean.clone(),
            status: "running".to_string(),
            duration_ms: None,
            summary: Some(args_preview.clone()),
            is_error: false,
        });
    }

    runtime.emit_event(CopilotStreamEvent::ToolCallStarted {
        turn_id: runtime.turn_id.to_string(),
        call_id: call_id.to_string(),
        tool: tool_clean.clone(),
        args_preview,
    });

    let started = Instant::now();
    let mut result = runtime
        .broker
        .execute_tool_with_caller(ToolCallerKind::InAppCopilot, &tool_clean, args_obj.clone())
        .await;

    if let Err((StatusCode::CONFLICT, ref err)) = result {
        if err.code == KiteErrorCode::ApprovalRequired {
            if let Some(approval) = err
                .detail
                .as_deref()
                .and_then(|d| serde_json::from_str::<PendingApprovalSummary>(d).ok())
            {
                runtime.emit_event(CopilotStreamEvent::ApprovalRequired {
                    turn_id: runtime.turn_id.to_string(),
                    approval: approval.clone(),
                });

                let decision = tokio::select! {
                    biased;
                    _ = runtime.cancel_notify.notified() => None,
                    status = runtime.broker.approvals.wait_for_resolution(
                        &approval.approval_id,
                        runtime.broker.session_epoch(),
                        APPROVAL_WAIT_TIMEOUT,
                    ) => Some(status),
                };

                let Some(status) = decision else {
                    let _ = runtime.broker.approvals.resolve_from_trusted_ui(
                        &approval.approval_id,
                        false,
                        runtime.broker.session_epoch(),
                    );
                    let elapsed = started.elapsed().as_millis() as u64;
                    finish_step(runtime, call_id, &tool_clean, false, elapsed, "Cancelled by user.");
                    return Err(StructuredError {
                        code: KiteErrorCode::BatchCancelled,
                        message: "Co-Pilot turn cancelled while awaiting confirmation.".to_string(),
                        field: None,
                        detail: None,
                    });
                };

                runtime.emit_event(CopilotStreamEvent::ApprovalResolved {
                    turn_id: runtime.turn_id.to_string(),
                    approval_id: approval.approval_id.clone(),
                    status,
                });

                if runtime.is_cancelled() {
                    let elapsed = started.elapsed().as_millis() as u64;
                    finish_step(runtime, call_id, &tool_clean, false, elapsed, "Cancelled by user.");
                    return Err(StructuredError {
                        code: KiteErrorCode::BatchCancelled,
                        message: "Co-Pilot turn cancelled.".to_string(),
                        field: None,
                        detail: None,
                    });
                }

                if status == ApprovalStatus::Approved {
                    let mut retry_map = match args_obj {
                        Value::Object(m) => m,
                        _ => Map::new(),
                    };
                    retry_map.insert(
                        APPROVAL_META_KEY.to_string(),
                        Value::String(approval.approval_id.clone()),
                    );
                    result = runtime
                        .broker
                        .execute_tool_with_caller(
                            ToolCallerKind::InAppCopilot,
                            &tool_clean,
                            Value::Object(retry_map),
                        )
                        .await;
                } else {
                    let elapsed = started.elapsed().as_millis() as u64;
                    let summary = format!("User confirmation {status:?} for {tool_clean}.");
                    finish_step(runtime, call_id, &tool_clean, false, elapsed, &summary);
                    let denied_payload = json!({
                        "ok": false,
                        "approval_status": status,
                        "error": {
                            "code": if status == ApprovalStatus::Denied { "APPROVAL_DENIED" } else { "APPROVAL_EXPIRED" },
                            "message": summary,
                        }
                    });
                    return Ok((denied_payload, true));
                }
            }
        }
    }

    let elapsed = started.elapsed().as_millis() as u64;
    match result {
        Ok(raw_val) => {
            collect_tool_attachments(runtime, &tool_clean, &raw_val);
            let capped = cap_reply_json(raw_val, MAX_AGENT_REPLY_BYTES);
            let summary = summarize_tool_output(&tool_clean, &capped);
            finish_step(runtime, call_id, &tool_clean, true, elapsed, &summary);
            Ok((capped, false))
        }
        Err((_status, err)) => {
            let clean_err = finalize_error_body(err, MAX_AGENT_REPLY_BYTES);
            let clean_msg = redact_secret(&clean_err.message, runtime.active_secret);
            finish_step(runtime, call_id, &tool_clean, false, elapsed, &clean_msg);
            let err_val = json!({
                "ok": false,
                "error": {
                    "code": clean_err.code.as_str(),
                    "message": clean_msg,
                    "field": clean_err.field,
                }
            });
            Ok((cap_reply_json(err_val, MAX_AGENT_REPLY_BYTES), true))
        }
    }
}

fn encode_base64_standard(bytes: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        out.push(TBL[b0 >> 2] as char);
        out.push(TBL[((b0 & 0x03) << 4) | (b1 >> 4)] as char);
        if chunk.len() > 1 {
            out.push(TBL[((b1 & 0x0f) << 2) | (b2 >> 6)] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TBL[b2 & 0x3f] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn read_managed_artifact_bytes(broker: &AgentBroker, raw_path: &str, max_bytes: usize) -> Option<Vec<u8>> {
    let art_root = fs::canonicalize(broker.artifact_dir()).ok()?;
    let sym = fs::symlink_metadata(Path::new(raw_path)).ok()?;
    if sym.file_type().is_symlink() {
        return None;
    }
    let canon = fs::canonicalize(Path::new(raw_path)).ok()?;
    if !canon.starts_with(&art_root) || !canon.is_file() {
        return None;
    }
    let meta = fs::metadata(&canon).ok()?;
    if meta.len() == 0 || meta.len() > max_bytes as u64 {
        return None;
    }
    fs::read(&canon).ok()
}

fn push_unique_attachment(list: &mut Vec<CopilotAttachment>, next: CopilotAttachment) {
    match &next {
        CopilotAttachment::Figure { sha256, .. } => {
            if list.iter().any(|a| matches!(a, CopilotAttachment::Figure { sha256: s, .. } if s == sha256)) {
                return;
            }
        }
        CopilotAttachment::ArtifactFile { sha256, .. } => {
            if list.iter().any(|a| matches!(a, CopilotAttachment::ArtifactFile { sha256: s, .. } if s == sha256)) {
                return;
            }
        }
        CopilotAttachment::RankingTable { batch_id, run_id, .. } => {
            list.retain(|a| {
                !matches!(
                    a,
                    CopilotAttachment::RankingTable { batch_id: b, run_id: r, .. }
                        if (batch_id.is_some() && b == batch_id) || (run_id.is_some() && r == run_id)
                )
            });
        }
    }
    list.push(next);
}

fn collect_tool_attachments(runtime: &CopilotTurnRuntime<'_>, tool: &str, val: &Value) {
    let Ok(mut guard) = runtime.attachments.lock() else {
        return;
    };

    if matches!(tool, "kite_render" | "kite_export" | "kite_project_save") {
        if let Some(art) = val.get("artifact").and_then(|v| v.as_object()) {
            let filename = art.get("filename").and_then(|v| v.as_str()).unwrap_or("artifact").to_string();
            let raw_path = art.get("path").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let display_path = strip_windows_verbatim_local_drive(&raw_path);
            let mime = art.get("mime_type").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let sha = art.get("sha256").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let kind_str = art.get("kind").and_then(|v| v.as_str()).unwrap_or(tool).to_string();
            let bytes_len = art.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let width = art.get("width").and_then(|v| v.as_u64()).map(|n| n as u32);
            let height = art.get("height").and_then(|v| v.as_u64()).map(|n| n as u32);

            if mime == "image/png" || mime == "image/svg+xml" {
                let limit = if mime == "image/png" { 8 * 1024 * 1024 } else { 4 * 1024 * 1024 };
                if let Some(raw_bytes) = read_managed_artifact_bytes(runtime.broker, &raw_path, limit) {
                    let b64 = encode_base64_standard(&raw_bytes);
                    let data_url = format!("data:{mime};base64,{b64}");
                    let title = if mime == "image/svg+xml" {
                        "2B Protein-Ligand Etkileşim Diyagramı".to_string()
                    } else if val.get("backend").and_then(|v| v.as_str()) == Some("studio_webgpu") {
                        "3B WebGPU + Intel OIDN Stüdyo Figürü".to_string()
                    } else {
                        "3B Yapısal Görünüm Figürü".to_string()
                    };
                    push_unique_attachment(
                        &mut guard,
                        CopilotAttachment::Figure {
                            title,
                            filename,
                            path: display_path,
                            mime_type: mime,
                            data_url,
                            width,
                            height,
                            sha256: sha,
                        },
                    );
                    return;
                }
            }

            let label = match kind_str.as_str() {
                "batch_csv" => "Toplu Tarama Sonuçları (CSV)".to_string(),
                "affinity_csv" => "Boltz-2 Afinite Tablosu (CSV)".to_string(),
                "batch_xlsx" => "Toplu Tarama Raporu (Excel .xlsx)".to_string(),
                "matrix_csv" => "Çoklu Protein Seçicilik Matrisi (CSV)".to_string(),
                "matrix_xlsx" => "Çoklu Protein Seçicilik Raporu (Excel .xlsx)".to_string(),
                "kite_project" => "KITE Proje Arşivi (.kiteproj)".to_string(),
                "poses_sdf" => "Docking Pozları (.sdf)".to_string(),
                "poses_pdbqt" => "Docking Pozları (.pdbqt)".to_string(),
                _ => filename.clone(),
            };
            push_unique_attachment(
                &mut guard,
                CopilotAttachment::ArtifactFile {
                    label,
                    file_kind: kind_str,
                    filename,
                    path: display_path,
                    bytes: bytes_len,
                    sha256: sha,
                },
            );
            return;
        }
    }

    if matches!(tool, "kite_dock" | "kite_job" | "kite_batch_rescore")
        && val.get("status").and_then(|v| v.as_str()) == Some("completed")
    {
        if let Some(mid) = val.get("matrix_id").and_then(|v| v.as_str()) {
            if let Ok(report) = runtime.broker.core.get_multi_protein_report(mid) {
                let rows: Vec<CopilotRankingRow> = report
                    .matrix_rows
                    .iter()
                    .take(15)
                    .enumerate()
                    .filter_map(|(idx, row)| {
                        let score = row.best_affinity_kcal?;
                        let best_target = row
                            .best_complex_id
                            .clone()
                            .unwrap_or_else(|| "—".to_string());
                        let mut parts = Vec::new();
                        if let Some(delta) = row.selectivity_delta_kcal {
                            parts.push(format!("Δ {delta:.2} kcal/mol"));
                        }
                        let scored_targets = row
                            .cells
                            .iter()
                            .filter(|c| c.best_affinity_kcal.is_some())
                            .count();
                        parts.push(format!("{scored_targets}/{} hedef", report.total_targets));
                        Some(CopilotRankingRow {
                            rank: idx + 1,
                            label: format!("{} → {}", row.ligand_name, best_target),
                            ligand_id: Some(row.ligand_id.clone()),
                            pose_id: None,
                            score,
                            secondary: Some(parts.join(" · ")),
                            rmsd_a: None,
                            hbonds: row
                                .cells
                                .iter()
                                .find(|c| Some(c.complex_id.as_str()) == row.best_complex_id.as_deref())
                                .map(|c| c.best_hbond_count as u32),
                        })
                    })
                    .collect();
                if !rows.is_empty() {
                    let top_complex = report
                        .matrix_rows
                        .first()
                        .and_then(|r| r.best_complex_id.clone())
                        .or_else(|| report.targets.first().map(|t| t.complex_id.clone()))
                        .unwrap_or_else(|| "MATRIX".to_string());
                    let subtitle = format!(
                        "{} protein × {} ligand ({}/{} çift tamamlandı)",
                        report.total_targets,
                        report.total_ligands,
                        report.completed_pairs,
                        report.total_pairs
                    );
                    push_unique_attachment(
                        &mut guard,
                        CopilotAttachment::RankingTable {
                            title: format!(
                                "Çoklu Protein Seçicilik Matrisi ({} × {})",
                                report.total_targets, report.total_ligands
                            ),
                            subtitle,
                            metric_label: "En İyi Bağlanma Enerjisi".to_string(),
                            unit: "kcal/mol".to_string(),
                            complex_id: top_complex,
                            batch_id: Some(report.matrix_id.clone()),
                            run_id: None,
                            rows,
                        },
                    );
                }
            }
            return;
        }

        if let Some(bid) = val.get("batch_id").and_then(|v| v.as_str()) {
            if let Ok(report) = runtime.broker.core.get_batch_report(bid) {
                let use_boltz = report.boltz2_affinity_enabled
                    && report
                        .results
                        .iter()
                        .any(|r| r.status == BatchItemStatus::Completed && r.boltz2_hybrid_pk.is_some());
                let use_cnn_pk = !use_boltz
                    && report
                        .results
                        .iter()
                        .any(|r| r.status == BatchItemStatus::Completed && r.best_cnn_affinity_pk.is_some());
                let (metric_label, unit) = if use_boltz {
                    ("Boltz-2 Hybrid pK".to_string(), "pK".to_string())
                } else if use_cnn_pk {
                    ("CNN Afinite".to_string(), "pK".to_string())
                } else {
                    ("Bağlanma Enerjisi".to_string(), "kcal/mol".to_string())
                };
                let rows: Vec<CopilotRankingRow> = report
                    .results
                    .iter()
                    .filter(|r| r.status == BatchItemStatus::Completed)
                    .take(15)
                    .filter_map(|r| {
                        let score = if use_boltz {
                            r.boltz2_hybrid_pk?
                        } else if use_cnn_pk {
                            r.best_cnn_affinity_pk?
                        } else {
                            r.best_affinity_kcal?
                        };
                        let mut parts = Vec::new();
                        if use_boltz {
                            if let Some(pb) = r.boltz2_best_p_bind {
                                parts.push(format!("p_bind {pb:.2}"));
                            }
                        }
                        if (use_boltz || use_cnn_pk) && r.best_affinity_kcal.is_some() {
                            if let Some(e) = r.best_affinity_kcal {
                                parts.push(format!("{e:.2} kcal/mol"));
                            }
                        } else if let Some(cnn) = r.best_cnn_score {
                            parts.push(format!("CNN {cnn:.2}"));
                        }
                        if !r.best_source_engine.is_empty() {
                            parts.push(r.best_source_engine.clone());
                        }
                        Some(CopilotRankingRow {
                            rank: r.rank,
                            label: r.ligand_name.clone(),
                            ligand_id: Some(r.ligand_id.clone()),
                            pose_id: r.poses.first().map(|p| p.pose_id),
                            score,
                            secondary: if parts.is_empty() {
                                None
                            } else {
                                Some(parts.join(" · "))
                            },
                            rmsd_a: r.poses.first().and_then(|p| p.crystal_rmsd_angstrom),
                            hbonds: Some(r.best_hbond_count as u32),
                        })
                    })
                    .collect();

                if !rows.is_empty() {
                    let subtitle = format!(
                        "{} / {} ligand tamamlandı",
                        report.completed_ligands, report.total_ligands
                    );
                    push_unique_attachment(
                        &mut guard,
                        CopilotAttachment::RankingTable {
                            title: format!("Çoklu Docking Sıralaması ({})", report.complex_id),
                            subtitle,
                            metric_label,
                            unit,
                            complex_id: report.complex_id.clone(),
                            batch_id: Some(report.batch_id.clone()),
                            run_id: None,
                            rows,
                        },
                    );
                }
            }
            return;
        }

        if let Some(rid) = val.get("run_id").and_then(|v| v.as_u64()) {
            if let Some(stored) = runtime.broker.core.get_docking_run(rid as u32) {
                let run = &stored.result;
                let rows: Vec<CopilotRankingRow> = run
                    .poses
                    .iter()
                    .take(10)
                    .enumerate()
                    .map(|(i, p)| {
                        let mut parts = Vec::new();
                        if let Some(c) = p.cnn_score {
                            parts.push(format!("CNN {c:.2}"));
                        }
                        if let Some(ref b) = p.boltz2_affinity {
                            parts.push(format!("pK {:.2}", b.est_pk));
                        }
                        CopilotRankingRow {
                            rank: i + 1,
                            label: format!("Poz #{}", p.pose_id),
                            ligand_id: run.ligand_id.clone(),
                            pose_id: Some(p.pose_id),
                            score: p.affinity_kcal,
                            secondary: if parts.is_empty() { None } else { Some(parts.join(" · ")) },
                            rmsd_a: p.crystal_rmsd_angstrom,
                            hbonds: Some(p.hbond_count as u32),
                        }
                    })
                    .collect();
                if !rows.is_empty() {
                    push_unique_attachment(
                        &mut guard,
                        CopilotAttachment::RankingTable {
                            title: format!("Docking Poz Sıralaması ({} · #{})", run.complex_id, run.run_id),
                            subtitle: format!("{} · {} poz", run.engine_mode, run.poses.len()),
                            metric_label: "Bağlanma Enerjisi".to_string(),
                            unit: "kcal/mol".to_string(),
                            complex_id: run.complex_id.clone(),
                            batch_id: None,
                            run_id: Some(run.run_id),
                            rows,
                        },
                    );
                }
            }
        }
    }
}

pub fn sanitize_preview(raw: &str, max_chars: usize) -> String {
    let cleaned = sanitize_agent_string(raw);
    let trimmed = cleaned.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

fn finish_step(
    runtime: &CopilotTurnRuntime<'_>,
    call_id: &str,
    tool: &str,
    ok: bool,
    duration_ms: u64,
    summary: &str,
) {
    let clean_summary = sanitize_preview(summary, 240);
    {
        let mut steps = runtime.tool_steps.lock().expect("tool_steps poisoned");
        if let Some(step) = steps.iter_mut().rev().find(|s| s.call_id == call_id) {
            step.status = if ok {
                "ok".to_string()
            } else {
                "error".to_string()
            };
            step.duration_ms = Some(duration_ms);
            step.summary = Some(clean_summary.clone());
            step.is_error = !ok;
        }
    }
    runtime.emit_event(CopilotStreamEvent::ToolCallFinished {
        turn_id: runtime.turn_id.to_string(),
        call_id: call_id.to_string(),
        tool: tool.to_string(),
        ok,
        duration_ms,
        summary: clean_summary,
    });
}

fn normalize_args_value(raw: Value) -> Value {
    match raw {
        Value::Object(m) => Value::Object(m),
        Value::Null => Value::Object(Map::new()),
        other => json!({ "value": other }),
    }
}

fn summarize_args(args: &Value) -> String {
    let raw = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_string());
    sanitize_preview(&raw, 140)
}

fn summarize_tool_output(tool: &str, val: &Value) -> String {
    if let Some(msg) = val.get("summary").and_then(|v| v.as_str()) {
        return sanitize_preview(msg, 180);
    }
    if let Some(complex) = val.get("complex_id").and_then(|v| v.as_str()) {
        return format!("{tool}: {complex}");
    }
    if let Some(ok) = val.get("ok").and_then(|v| v.as_bool()) {
        return format!("{tool}: ok={ok}");
    }
    let s = serde_json::to_string(val).unwrap_or_else(|_| "{}".to_string());
    sanitize_preview(&s, 180)
}

/// Extracts concise safe error text from a non-2xx HTTP JSON payload.
pub fn extract_http_error_message(
    status: u16,
    body: &[u8],
    secret: Option<&str>,
) -> StructuredError {
    if (300..400).contains(&status) {
        return StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: format!(
                "AI endpoint responded with HTTP redirect ({status}); automatic cross-origin redirects are disabled for security."
            ),
            field: Some("base_url".to_string()),
            detail: None,
        };
    }

    let raw_str = String::from_utf8_lossy(body);
    let extracted = serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| {
                    e.get("message")
                        .and_then(|m| m.as_str())
                        .or_else(|| e.as_str())
                })
                .or_else(|| v.get("message").and_then(|m| m.as_str()))
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| raw_str.trim().to_string());

    let clean = sanitize_preview(&redact_secret(&extracted, secret), 360);
    let code = if status == 401 || status == 403 {
        KiteErrorCode::AccessDenied
    } else {
        KiteErrorCode::ExternalBinaryFailed
    };
    StructuredError {
        code,
        message: if clean.is_empty() {
            format!("AI provider returned HTTP {status}.")
        } else {
            format!("AI provider HTTP {status}: {clean}")
        },
        field: None,
        detail: None,
    }
}
