//! Scoped AI Agent & Co-Pilot Broker (`AgentBroker` + `UiRelayBroker`) hosted by `kite-studiod`.
//!
//! Exposes a unified 24-tool contract (`/api/agent/tools`, `/api/agent/call`, `/api/agent/ping`)
//! backed by `StudioCore` (headless & live) plus a WebSocket bidirectional UI relay (`/api/agent/ui-ws`).

pub mod approval;
pub mod convert;
pub mod disclosure;
pub mod jobs;
pub mod policy;
pub mod schema;
pub mod tools;

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use kite_proto::{
    AgentArtifactInfo, AgentSessionRecord, KiteErrorCode, MdAnalysisReport, PendingApprovalSummary,
    ProvenanceActor, StructuredError, UiRelayClientMsg, UiRelayServerMsg, WorkbenchUiState,
};
use kite_studio_core::{
    agent_state_dir, current_epoch_ms, default_agent_artifact_dir, sanitize_artifact_stem,
    sha256::sha256_hex, CoreError, StudioCore,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::{mpsc, oneshot, Mutex};

use crate::{constant_time_eq, core_error_response, DaemonState, ErrorResponseBody};

use approval::ApprovalRegistry;
use jobs::JobRegistryState;
use policy::{
    evaluate_tool_policy, strip_approval_meta, ApprovalEnforcement, PolicyDecision, ToolCallerKind,
    APPROVAL_META_KEY,
};

pub use schema::agent_tool_definitions;

/// Hard maximum UTF-8 JSON reply budget returned by agent tool calls and `kite-cli ctl`.
pub const MAX_AGENT_REPLY_BYTES: usize = 4096;

/// Maximum input file size permitted for structure/ligand uploads (64 MiB).
pub const MAX_AGENT_TEXT_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum input file size permitted for MD trajectories opened via agent tools (2 GiB).
pub const MAX_AGENT_TRAJECTORY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Generates a CSPRNG 256-bit hexadecimal token using `getrandom` (with mixed entropy fallback).
pub fn generate_csprng_token_hex() -> String {
    let mut buf = [0u8; 32];
    if getrandom::fill(&mut buf).is_err() {
        let fallback = crate::generate_session_token();
        return format!("{fallback}{}", crate::generate_session_token());
    }
    let mut out = String::with_capacity(64);
    for byte in buf {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Strips the Windows local-drive `\\?\` verbatim prefix while keeping UNC paths intact.
pub(crate) fn strip_windows_verbatim_local_drive(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix(r"\\?\") {
        if rest.as_bytes().get(1) == Some(&b':') {
            return rest.to_string();
        }
    }
    raw.to_string()
}

/// Validates and canonicalizes a user/agent-supplied directory path against configured roots.
pub(crate) fn validate_allowed_dir_path(
    raw: &str,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, StructuredError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\0')
        || trimmed.starts_with(r"\\?\")
        || trimmed.starts_with(r"\\.\")
    {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Directory path is empty or uses a disallowed UNC/device prefix.".to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    let candidate = Path::new(trimmed);
    for comp in candidate.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(StructuredError {
                code: KiteErrorCode::AccessDenied,
                message: "Parent directory traversal ('..') is not permitted in directory paths."
                    .to_string(),
                field: Some("path".to_string()),
                detail: None,
            });
        }
    }
    let sym_meta = fs::symlink_metadata(candidate).map_err(|_| StructuredError {
        code: KiteErrorCode::AccessDenied,
        message: "Directory not found or unreadable within allowed roots.".to_string(),
        field: Some("path".to_string()),
        detail: None,
    })?;
    if sym_meta.file_type().is_symlink() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Symbolic links are not permitted for agent directory paths.".to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    let canon = fs::canonicalize(candidate).map_err(|_| StructuredError {
        code: KiteErrorCode::AccessDenied,
        message: "Failed to canonicalize directory path.".to_string(),
        field: Some("path".to_string()),
        detail: None,
    })?;
    if !canon.is_dir() || !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Directory sits outside permitted workspace roots (grant via --allow-root)."
                .to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    Ok(canon)
}

/// Validates and canonicalizes a user/agent-supplied file path against configured read roots.
pub fn validate_allowed_read_path(
    raw: &str,
    allowed_exts: &[&str],
    max_bytes: u64,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, StructuredError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Input file path must not be empty.".to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    if trimmed.contains('\0') || trimmed.starts_with(r"\\?\") || trimmed.starts_with(r"\\.\") {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Raw device/UNC paths are not permitted.".to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    let candidate = Path::new(trimmed);
    for comp in candidate.components() {
        if matches!(comp, std::path::Component::ParentDir) {
            return Err(StructuredError {
                code: KiteErrorCode::AccessDenied,
                message: "Parent directory traversal ('..') is not permitted in input paths."
                    .to_string(),
                field: Some("path".to_string()),
                detail: None,
            });
        }
    }
    let ext = candidate
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if !allowed_exts.iter().any(|allowed| *allowed == ext) {
        return Err(StructuredError {
            code: KiteErrorCode::UnsupportedFormat,
            message: format!(
                "Unsupported file extension '.{ext}'. Allowed: {}",
                allowed_exts.join(", ")
            ),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    let sym_meta = fs::symlink_metadata(candidate).map_err(|_| StructuredError {
        code: KiteErrorCode::AccessDenied,
        message: "Input file not found or unreadable within allowed roots.".to_string(),
        field: Some("path".to_string()),
        detail: None,
    })?;
    if sym_meta.file_type().is_symlink() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Symbolic links and reparse points are not permitted for agent file reads."
                .to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    let canon = fs::canonicalize(candidate).map_err(|_| StructuredError {
        code: KiteErrorCode::AccessDenied,
        message: "Failed to canonicalize input file path.".to_string(),
        field: Some("path".to_string()),
        detail: None,
    })?;
    let in_root = allowed_roots.iter().any(|root| canon.starts_with(root));
    if !in_root {
        let roots_desc = allowed_roots
            .iter()
            .take(4)
            .map(|r| r.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: format!(
                "Path sits outside permitted workspace/fixture roots ({roots_desc}). Grant the folder with --allow-root or desktop file picker."
            ),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    let meta = fs::metadata(&canon).map_err(|_| StructuredError {
        code: KiteErrorCode::IoError,
        message: "Unable to read input file metadata.".to_string(),
        field: Some("path".to_string()),
        detail: None,
    })?;
    if !meta.is_file() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Input path must reference a regular file.".to_string(),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    if meta.len() > max_bytes {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: format!("Input file exceeds maximum permitted size ({max_bytes} bytes)."),
            field: Some("path".to_string()),
            detail: None,
        });
    }
    Ok(canon)
}

/// Writes bytes safely under `artifact_dir` using `create_new(true)` so existing files are never overwritten.
pub fn write_managed_artifact(
    artifact_dir: &Path,
    kind: &str,
    name_opt: Option<&str>,
    ext: &str,
    mime_type: &str,
    bytes: &[u8],
    dims: Option<(u32, u32)>,
) -> Result<AgentArtifactInfo, StructuredError> {
    fs::create_dir_all(artifact_dir).map_err(|err| StructuredError {
        code: KiteErrorCode::IoError,
        message: format!("Failed to prepare artifact directory: {err}"),
        field: None,
        detail: None,
    })?;
    let canon_dir = fs::canonicalize(artifact_dir).map_err(|err| StructuredError {
        code: KiteErrorCode::IoError,
        message: format!("Failed to canonicalize artifact directory: {err}"),
        field: None,
        detail: None,
    })?;
    let stem = sanitize_artifact_stem(name_opt.unwrap_or(kind), kind, 64);
    let clean_ext = ext.trim_start_matches('.').to_ascii_lowercase();
    let digest = sha256_hex(bytes);

    for attempt in 0..=999usize {
        let filename = if attempt == 0 {
            format!("{stem}.{clean_ext}")
        } else {
            format!("{stem}-{}.{}", attempt + 1, clean_ext)
        };
        let candidate = canon_dir.join(&filename);
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(mut file) => {
                if !canon_dir.is_dir() {
                    return Err(StructuredError {
                        code: KiteErrorCode::IoError,
                        message: "Artifact directory invalid".to_string(),
                        field: None,
                        detail: None,
                    });
                }
                let canon_written = fs::canonicalize(&candidate).map_err(|err| StructuredError {
                    code: KiteErrorCode::IoError,
                    message: format!("Artifact canonicalize failed: {err}"),
                    field: None,
                    detail: None,
                })?;
                if !canon_written.starts_with(&canon_dir) {
                    let _ = fs::remove_file(&candidate);
                    return Err(StructuredError {
                        code: KiteErrorCode::AccessDenied,
                        message: "Refused artifact write escaping artifact directory.".to_string(),
                        field: Some("name".to_string()),
                        detail: None,
                    });
                }
                file.write_all(bytes).map_err(|err| StructuredError {
                    code: KiteErrorCode::IoError,
                    message: format!("Failed writing artifact: {err}"),
                    field: None,
                    detail: None,
                })?;
                let _ = file.flush();
                return Ok(AgentArtifactInfo {
                    artifact_id: format!("art_{}", &digest[..12]),
                    kind: kind.to_string(),
                    filename,
                    path: canon_written.to_string_lossy().to_string(),
                    mime_type: mime_type.to_string(),
                    bytes: bytes.len(),
                    sha256: digest,
                    width: dims.map(|d| d.0),
                    height: dims.map(|d| d.1),
                });
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(StructuredError {
                    code: KiteErrorCode::IoError,
                    message: format!("Failed creating managed artifact file: {err}"),
                    field: Some("name".to_string()),
                    detail: None,
                });
            }
        }
    }

    Err(StructuredError {
        code: KiteErrorCode::IoError,
        message: "Too many colliding artifact filenames in artifact directory.".to_string(),
        field: Some("name".to_string()),
        detail: None,
    })
}

/// Ensures any serialized tool reply fits strictly inside `max_bytes` while preserving IDs and redacting secrets.
pub fn cap_reply_json(value: Value, max_bytes: usize) -> Value {
    disclosure::finalize_tool_result(value, max_bytes)
}

pub(crate) fn structured_error_response(status: StatusCode, error: StructuredError) -> Response {
    let sanitized = disclosure::finalize_error_body(error, MAX_AGENT_REPLY_BYTES);
    (status, Json(ErrorResponseBody { error: sanitized })).into_response()
}

/// Active WebSocket enrollment for one KITE Studio UI window.
struct UiWindowConnection {
    window_id: String,
    connection_epoch: u64,
    cmd_tx: mpsc::UnboundedSender<UiRelayServerMsg>,
    state: WorkbenchUiState,
}

#[derive(Debug)]
struct UiAckPayload {
    ok: bool,
    ui_revision: u64,
    data: Option<Value>,
    error: Option<StructuredError>,
}

/// Coordinates bidirectional state snapshots and acknowledged commands with an open KITE Studio window.
/// Holds separate slots for an in-process Tauri UI relay (`direct_window`, zero open ports) and
/// an external `/api/agent/ui-ws` WebSocket relay (`ws_window`), preferring `direct_window` when active.
pub struct UiRelayBroker {
    direct_window: RwLock<Option<UiWindowConnection>>,
    ws_window: RwLock<Option<UiWindowConnection>>,
    pending_acks: Mutex<BTreeMap<String, oneshot::Sender<UiAckPayload>>>,
    req_counter: AtomicU64,
    conn_counter: AtomicU64,
}

impl Default for UiRelayBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl UiRelayBroker {
    pub fn new() -> Self {
        Self {
            direct_window: RwLock::new(None),
            ws_window: RwLock::new(None),
            pending_acks: Mutex::new(BTreeMap::new()),
            req_counter: AtomicU64::new(1),
            conn_counter: AtomicU64::new(1),
        }
    }

    pub fn current_state(&self) -> Option<WorkbenchUiState> {
        if let Some(st) = self
            .direct_window
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|w| w.state.clone()))
        {
            return Some(st);
        }
        self.ws_window
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|w| w.state.clone()))
    }

    pub fn is_connected(&self) -> bool {
        let has_direct = self
            .direct_window
            .read()
            .map(|g| g.is_some())
            .unwrap_or(false);
        has_direct
            || self
                .ws_window
                .read()
                .map(|g| g.is_some())
                .unwrap_or(false)
    }

    fn active_command_target(&self) -> Result<Option<(String, u64, mpsc::UnboundedSender<UiRelayServerMsg>)>, StructuredError> {
        if let Ok(guard) = self.direct_window.read() {
            if let Some(conn) = guard.as_ref() {
                return Ok(Some((
                    conn.window_id.clone(),
                    conn.state.ui_revision,
                    conn.cmd_tx.clone(),
                )));
            }
        }
        let guard = self.ws_window.read().map_err(|_| StructuredError {
            code: KiteErrorCode::InternalError,
            message: "UI relay lock poisoned".to_string(),
            field: None,
            detail: None,
        })?;
        Ok(guard.as_ref().map(|conn| {
            (
                conn.window_id.clone(),
                conn.state.ui_revision,
                conn.cmd_tx.clone(),
            )
        }))
    }

    fn apply_client_state_to_slot(
        slot: &RwLock<Option<UiWindowConnection>>,
        expected_window: &str,
        my_epoch: u64,
        mut next_state: WorkbenchUiState,
    ) {
        next_state.updated_at_ms = current_epoch_ms();
        if next_state.window_id.trim().is_empty() {
            next_state.window_id = expected_window.to_string();
        }
        if let Ok(mut guard) = slot.write() {
            if let Some(conn) = guard.as_mut() {
                if conn.connection_epoch == my_epoch
                    && conn.window_id == next_state.window_id
                    && next_state.ui_revision >= conn.state.ui_revision
                {
                    conn.state = next_state;
                }
            }
        }
    }

    fn apply_client_ack_to_slot(
        slot: &RwLock<Option<UiWindowConnection>>,
        window_id: &str,
        my_epoch: u64,
        ui_revision: u64,
        ack_state: Option<Box<WorkbenchUiState>>,
    ) {
        let now_ms = current_epoch_ms();
        if let Ok(mut guard) = slot.write() {
            if let Some(conn) = guard.as_mut() {
                if conn.connection_epoch == my_epoch && conn.window_id == window_id {
                    if let Some(mut next_state) = ack_state {
                        next_state.window_id = window_id.to_string();
                        if next_state.ui_revision < ui_revision {
                            next_state.ui_revision = ui_revision;
                        }
                        next_state.updated_at_ms = now_ms;
                        if next_state.ui_revision >= conn.state.ui_revision {
                            conn.state = *next_state;
                        }
                    } else if ui_revision >= conn.state.ui_revision {
                        conn.state.ui_revision = ui_revision;
                        conn.state.updated_at_ms = now_ms;
                    }
                }
            }
        }
    }

    /// Fires a non-blocking synchronization hint (`sync_*`) to the connected window if present.
    pub fn notify_ui(&self, action: &str, payload: Value) -> bool {
        let Ok(Some((_, _, cmd_tx))) = self.active_command_target() else {
            return false;
        };
        let req_id = format!(
            "notify_{}",
            self.req_counter.fetch_add(1, Ordering::Relaxed)
        );
        cmd_tx
            .send(UiRelayServerMsg::Command {
                request_id: req_id,
                action: action.to_string(),
                payload,
            })
            .is_ok()
    }

    /// Enrolls an in-process Tauri desktop window into `direct_window` without opening any TCP port.
    pub async fn enroll_direct_window(
        &self,
        window_id: &str,
        mut ui_state: WorkbenchUiState,
    ) -> (u64, mpsc::UnboundedReceiver<UiRelayServerMsg>) {
        let clean_window_id = if window_id.trim().is_empty() {
            "main".to_string()
        } else {
            window_id.trim().to_string()
        };
        ui_state.window_id = clean_window_id.clone();
        ui_state.updated_at_ms = current_epoch_ms();

        let my_epoch = self.conn_counter.fetch_add(1, Ordering::SeqCst);
        let has_ws = self.ws_window.read().map(|g| g.is_some()).unwrap_or(false);
        if !has_ws {
            self.clear_pending().await;
        }
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<UiRelayServerMsg>();
        if let Ok(mut guard) = self.direct_window.write() {
            *guard = Some(UiWindowConnection {
                window_id: clean_window_id,
                connection_epoch: my_epoch,
                cmd_tx,
                state: ui_state,
            });
        }
        (my_epoch, cmd_rx)
    }

    /// Handles a client message (`State`, `Ack`, `HumanEvent`) from the enrolled in-process window.
    pub async fn handle_direct_client_msg(
        &self,
        broker: &AgentBroker,
        window_id: &str,
        connection_epoch: u64,
        msg: UiRelayClientMsg,
    ) {
        let clean_window_id = if window_id.trim().is_empty() {
            "main"
        } else {
            window_id.trim()
        };
        match msg {
            UiRelayClientMsg::State {
                window_id: wid,
                state: next_state,
            } => {
                broker.touch_activity();
                let target_win = if wid.trim().is_empty() {
                    clean_window_id
                } else {
                    wid.trim()
                };
                Self::apply_client_state_to_slot(
                    &self.direct_window,
                    target_win,
                    connection_epoch,
                    next_state,
                );
            }
            UiRelayClientMsg::Ack {
                request_id,
                ok,
                ui_revision,
                data,
                error,
                state: ack_state,
            } => {
                broker.touch_activity();
                Self::apply_client_ack_to_slot(
                    &self.direct_window,
                    clean_window_id,
                    connection_epoch,
                    ui_revision,
                    ack_state,
                );
                self.resolve_ack(
                    &request_id,
                    UiAckPayload {
                        ok,
                        ui_revision,
                        data,
                        error,
                    },
                )
                .await;
            }
            UiRelayClientMsg::HumanEvent {
                action,
                params,
                input_sha256,
                output_sha256,
            } => {
                broker.touch_activity();
                broker.core.append_provenance(
                    ProvenanceActor::Human,
                    action,
                    params,
                    input_sha256,
                    output_sha256,
                    None,
                );
            }
            UiRelayClientMsg::Hello { .. } => {}
        }
    }

    /// Disconnects the in-process Tauri window slot when `window_id` (and optional epoch) matches.
    pub async fn disconnect_direct_window(
        &self,
        window_id: &str,
        connection_epoch: Option<u64>,
    ) {
        let clean_window_id = if window_id.trim().is_empty() {
            "main"
        } else {
            window_id.trim()
        };
        let mut cleared = false;
        if let Ok(mut guard) = self.direct_window.write() {
            let matches = guard.as_ref().is_some_and(|w| {
                w.window_id == clean_window_id
                    && connection_epoch.is_none_or(|ep| ep == w.connection_epoch)
            });
            if matches {
                *guard = None;
                cleared = true;
            }
        }
        if cleared && !self.ws_window.read().map(|g| g.is_some()).unwrap_or(false) {
            self.clear_pending().await;
        }
    }

    /// Dispatches a command to the connected UI window and waits for an explicit `Ack`.
    pub(crate) async fn call_ui(
        &self,
        expected_window: Option<&str>,
        expected_revision: Option<u64>,
        action: &str,
        payload: Value,
        timeout: Duration,
    ) -> Result<(u64, Option<Value>), StructuredError> {
        let Some((window_id, ui_revision, cmd_tx)) = self.active_command_target()? else {
            return Err(StructuredError {
                code: KiteErrorCode::RequiresLiveWindow,
                message: format!(
                    "'{action}' requires a connected live KITE Studio window (enable AI Chat or AI Bridge)."
                ),
                field: None,
                detail: None,
            });
        };

        if let Some(exp_win) = expected_window.map(str::trim).filter(|s| !s.is_empty()) {
            if exp_win != window_id {
                return Err(StructuredError {
                    code: KiteErrorCode::RequiresLiveWindow,
                    message: format!(
                        "Requested window '{exp_win}' does not match connected window '{window_id}'."
                    ),
                    field: Some("window_id".to_string()),
                    detail: None,
                });
            }
        }
        if let Some(exp_rev) = expected_revision {
            if exp_rev != ui_revision {
                return Err(StructuredError {
                    code: KiteErrorCode::RevisionConflict,
                    message: format!(
                        "Window UI revision mismatch: expected {exp_rev}, current is {ui_revision}."
                    ),
                    field: Some("expected_revision".to_string()),
                    detail: None,
                });
            }
        }

        let req_id = format!("req_{}", self.req_counter.fetch_add(1, Ordering::SeqCst));
        let (tx, rx) = oneshot::channel();
        {
            let mut pending = self.pending_acks.lock().await;
            pending.insert(req_id.clone(), tx);
        }

        if cmd_tx
            .send(UiRelayServerMsg::Command {
                request_id: req_id.clone(),
                action: action.to_string(),
                payload,
            })
            .is_err()
        {
            let mut pending = self.pending_acks.lock().await;
            pending.remove(&req_id);
            return Err(StructuredError {
                code: KiteErrorCode::SessionLost,
                message: "Live UI window channel disconnected while dispatching command."
                    .to_string(),
                field: None,
                detail: None,
            });
        }

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(ack)) => {
                if ack.ok {
                    Ok((ack.ui_revision, ack.data))
                } else {
                    Err(ack.error.unwrap_or(StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("UI window rejected '{action}'"),
                        field: None,
                        detail: None,
                    }))
                }
            }
            Ok(Err(_)) => Err(StructuredError {
                code: KiteErrorCode::SessionLost,
                message: "Live UI window closed before acknowledging command.".to_string(),
                field: None,
                detail: None,
            }),
            Err(_) => {
                let mut pending = self.pending_acks.lock().await;
                pending.remove(&req_id);
                Err(StructuredError {
                    code: KiteErrorCode::SessionLost,
                    message: format!("Timed out waiting for live UI window ack on '{action}'."),
                    field: None,
                    detail: None,
                })
            }
        }
    }

    async fn resolve_ack(&self, req_id: &str, payload: UiAckPayload) {
        let sender = {
            let mut pending = self.pending_acks.lock().await;
            pending.remove(req_id)
        };
        if let Some(tx) = sender {
            let _ = tx.send(payload);
        }
    }

    async fn clear_pending(&self) {
        let mut pending = self.pending_acks.lock().await;
        pending.clear();
    }
}

/// Shared AI bridge & Co-Pilot broker hosted inside [`DaemonState`] / desktop [`AppState`].
pub struct AgentBroker {
    pub core: Arc<StudioCore>,
    agent_token: RwLock<Option<String>>,
    session_mode: RwLock<String>,
    session_epoch: AtomicU64,
    approval_enforcement: RwLock<ApprovalEnforcement>,
    artifact_dir: RwLock<PathBuf>,
    baseline_roots: Vec<PathBuf>,
    allowed_roots: RwLock<Vec<PathBuf>>,
    last_activity_ms: AtomicU64,
    pub(crate) job_counter: AtomicU64,
    pub(crate) job_registry: StdMutex<JobRegistryState>,
    pub(crate) md_reports: Arc<RwLock<BTreeMap<String, MdAnalysisReport>>>,
    pub approvals: Arc<ApprovalRegistry>,
    pub ui_relay: Arc<UiRelayBroker>,
}

impl AgentBroker {
    /// Creates a new [`AgentBroker`] defaulting to OFF (`agent_token: None`) and interactive approval enforcement.
    pub fn new(core: Arc<StudioCore>) -> Self {
        let mut initial_roots = Vec::new();
        if let Ok(canon) = fs::canonicalize(core.fixtures_dir()) {
            initial_roots.push(canon);
        }
        let default_art = default_agent_artifact_dir();
        let _ = fs::create_dir_all(&default_art);
        if let Ok(canon) = fs::canonicalize(&default_art) {
            if !initial_roots.contains(&canon) {
                initial_roots.push(canon);
            }
        }
        Self {
            core,
            agent_token: RwLock::new(None),
            session_mode: RwLock::new("disabled".to_string()),
            session_epoch: AtomicU64::new(1),
            approval_enforcement: RwLock::new(ApprovalEnforcement::InteractiveRequired),
            artifact_dir: RwLock::new(default_art),
            baseline_roots: initial_roots.clone(),
            allowed_roots: RwLock::new(initial_roots),
            last_activity_ms: AtomicU64::new(current_epoch_ms()),
            job_counter: AtomicU64::new(1),
            job_registry: StdMutex::new(JobRegistryState::default()),
            md_reports: Arc::new(RwLock::new(BTreeMap::new())),
            approvals: Arc::new(ApprovalRegistry::default()),
            ui_relay: Arc::new(UiRelayBroker::new()),
        }
    }

    pub fn touch_activity(&self) {
        self.last_activity_ms
            .store(current_epoch_ms(), Ordering::Relaxed);
    }

    pub fn last_activity_ms(&self) -> u64 {
        self.last_activity_ms.load(Ordering::Relaxed)
    }

    pub fn session_epoch(&self) -> u64 {
        self.session_epoch.load(Ordering::SeqCst)
    }

    pub fn approval_enforcement(&self) -> ApprovalEnforcement {
        self.approval_enforcement
            .read()
            .map(|g| *g)
            .unwrap_or(ApprovalEnforcement::InteractiveRequired)
    }

    pub fn set_approval_enforcement(&self, mode: ApprovalEnforcement) {
        if let Ok(mut g) = self.approval_enforcement.write() {
            *g = mode;
        }
    }

    /// Enables AI Bridge, rotating a fresh CSPRNG scoped `agent_token` and recording `allowed_roots`.
    pub fn enable(
        &self,
        base_url: &str,
        mode: &str,
        artifact_dir_override: Option<PathBuf>,
        extra_roots: &[PathBuf],
    ) -> AgentSessionRecord {
        self.approvals.cancel_all();
        self.session_epoch.fetch_add(1, Ordering::SeqCst);

        let token = generate_csprng_token_hex();
        let art_dir = artifact_dir_override.unwrap_or_else(default_agent_artifact_dir);
        let _ = fs::create_dir_all(&art_dir);
        if let Ok(mut g) = self.artifact_dir.write() {
            *g = art_dir.clone();
        }
        if let Ok(mut guard) = self.allowed_roots.write() {
            *guard = self.baseline_roots.clone();
        }
        self.add_allowed_roots(extra_roots);
        self.add_allowed_roots(std::slice::from_ref(&art_dir));

        let next_enf = if mode.trim().eq_ignore_ascii_case("headless-daemon") {
            ApprovalEnforcement::HeadlessPreAuthorized
        } else {
            ApprovalEnforcement::InteractiveRequired
        };
        self.set_approval_enforcement(next_enf);

        if let Ok(mut g) = self.session_mode.write() {
            *g = mode.to_string();
        }
        if let Ok(mut g) = self.agent_token.write() {
            *g = Some(token.clone());
        }
        self.touch_activity();
        AgentSessionRecord {
            pid: std::process::id(),
            started_at_ms: current_epoch_ms(),
            mode: mode.to_string(),
            base_url: base_url.to_string(),
            agent_token: token,
            artifact_dir: art_dir.to_string_lossy().to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// Disables AI Bridge, revokes tokens & session roots, cancels pending approvals, and halts active jobs.
    pub fn disable(&self) {
        if let Ok(mut g) = self.agent_token.write() {
            *g = None;
        }
        if let Ok(mut g) = self.session_mode.write() {
            *g = "disabled".to_string();
        }
        self.set_approval_enforcement(ApprovalEnforcement::InteractiveRequired);
        self.session_epoch.fetch_add(1, Ordering::SeqCst);

        let art_dir = self.artifact_dir();
        if let Ok(mut guard) = self.allowed_roots.write() {
            *guard = self.baseline_roots.clone();
            if let Ok(canon) = fs::canonicalize(&art_dir) {
                if !guard.contains(&canon) {
                    guard.push(canon);
                }
            }
        }
        self.approvals.cancel_all();
        let _ = self.cancel_all_running_jobs();
    }

    /// Lists unexpired `Pending` approvals belonging to the current session epoch.
    pub fn list_pending_approvals(&self) -> Vec<PendingApprovalSummary> {
        self.approvals.list_pending(self.session_epoch())
    }

    /// Resolves a `Pending` approval exclusively from trusted UI IPC and writes human audit provenance.
    pub fn resolve_approval_from_ui(
        &self,
        approval_id: &str,
        approved: bool,
    ) -> Result<PendingApprovalSummary, StructuredError> {
        let summary =
            self.approvals
                .resolve_from_trusted_ui(approval_id, approved, self.session_epoch())?;
        self.core.append_provenance(
            ProvenanceActor::Human,
            "agent_approval_decision",
            json!({
                "approval_id": summary.approval_id,
                "tool": summary.tool,
                "category": summary.category,
                "status": summary.status,
                "action_sha256": summary.action_sha256,
            }),
            None,
            None,
            None,
        );
        Ok(summary)
    }

    /// Unified Rust policy gate + tool dispatch entry point across external HTTP/MCP and in-app Co-Pilot.
    pub async fn execute_tool_with_caller(
        &self,
        caller: ToolCallerKind,
        tool: &str,
        raw_args: Value,
    ) -> Result<Value, (StatusCode, StructuredError)> {
        let (clean_args, supplied_approval_id) = strip_approval_meta(&raw_args);
        let enforce_interactive = caller == ToolCallerKind::InAppCopilot
            || self.approval_enforcement() == ApprovalEnforcement::InteractiveRequired;

        match evaluate_tool_policy(self, tool, &clean_args)? {
            PolicyDecision::AllowImmediate => tools::dispatch_agent_tool(self, tool, clean_args).await,
            PolicyDecision::Deny(err) => Err((StatusCode::FORBIDDEN, err)),
            PolicyDecision::RequireApproval(req) => {
                if !enforce_interactive {
                    return tools::dispatch_agent_tool(self, tool, clean_args).await;
                }
                if let Some(appr_id) = supplied_approval_id {
                    let consumed = self.approvals.consume_approved(
                        &appr_id,
                        self.session_epoch(),
                        tool.trim(),
                        &req.action_sha256,
                    )?;
                    self.core.append_provenance(
                        ProvenanceActor::Human,
                        "agent_approval_consumed",
                        json!({
                            "approval_id": consumed.approval_id,
                            "tool": consumed.tool,
                            "action_sha256": consumed.action_sha256,
                        }),
                        None,
                        None,
                        None,
                    );
                    return tools::dispatch_agent_tool(self, tool, clean_args).await;
                }
                let summary =
                    self.approvals
                        .create_or_reuse_pending(self.session_epoch(), tool.trim(), &req);
                self.ui_relay
                    .notify_ui("pending_approval", json!({ "approval": &summary }));
                Err((
                    StatusCode::CONFLICT,
                    StructuredError {
                        code: KiteErrorCode::ApprovalRequired,
                        message: format!(
                            "User confirmation required in KITE Studio: {} (approval_id={})",
                            summary.summary, summary.approval_id
                        ),
                        field: Some(APPROVAL_META_KEY.to_string()),
                        detail: serde_json::to_string(&summary).ok(),
                    },
                ))
            }
        }
    }

    pub fn add_allowed_roots(&self, extra_roots: &[PathBuf]) {
        if let Ok(mut guard) = self.allowed_roots.write() {
            for r in extra_roots {
                if let Ok(canon) = fs::canonicalize(r) {
                    if !guard.contains(&canon) {
                        guard.push(canon);
                    }
                }
            }
        }
    }

    pub fn is_authorized_agent_token(&self, bearer: Option<&str>) -> bool {
        let Some(provided) = bearer else {
            return false;
        };
        let Ok(guard) = self.agent_token.read() else {
            return false;
        };
        let Some(active) = guard.as_deref() else {
            return false;
        };
        constant_time_eq(provided, active)
    }

    pub fn artifact_dir(&self) -> PathBuf {
        self.artifact_dir
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| default_agent_artifact_dir())
    }

    pub fn session_mode(&self) -> String {
        self.session_mode
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "disabled".to_string())
    }

    pub fn allowed_roots(&self) -> Vec<PathBuf> {
        self.allowed_roots
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn status_snapshot(&self) -> Value {
        let caps = self.core.docking_capabilities();
        let blender_caps = self.core.discover_blender_capabilities(None);
        let complexes = self.core.list_complexes();
        let complex_ids: Vec<String> = complexes.iter().take(12).map(|c| c.id.clone()).collect();
        let runs: Vec<Value> = self
            .core
            .list_docking_runs()
            .into_iter()
            .rev()
            .take(8)
            .map(|r| {
                json!({
                    "run_id": r.run_id,
                    "complex_id": r.result.complex_id,
                    "engine_mode": r.result.engine_mode,
                    "poses": r.result.poses.len(),
                })
            })
            .collect();
        let md_sessions: Vec<Value> = self
            .core
            .list_md_sessions()
            .into_iter()
            .take(6)
            .map(|s| {
                json!({
                    "session_id": s.session_id,
                    "frames": s.frame_count,
                    "solute_atoms": s.solute_atoms,
                })
            })
            .collect();
        let ui_state = self.ui_relay.current_state();
        let audit = self.core.project_audit_snapshot();
        let active_project = audit.active_project.map(|m| {
            json!({
                "project_id": m.project_id,
                "title": m.title,
                "manifest_sha256": m.manifest_sha256,
                "verified": audit.integrity.as_ref().is_some_and(|i| i.verified),
            })
        });
        json!({
            "session_mode": self.session_mode(),
            "pid": std::process::id(),
            "version": env!("CARGO_PKG_VERSION"),
            "capabilities": {
                "vina": caps.resolved_vina_bin_path.is_some(),
                "kite_apex": caps.resolved_kite_bin_path.is_some(),
                "apex_plus": caps.supports_apex_plus,
                "boltz2_affinity": caps.supports_boltz2_affinity,
                "universal_rescore": caps.supports_universal_rescore,
                "blender": blender_caps.available,
                "live_window": ui_state.is_some(),
            },
            "ui_connected": ui_state.is_some(),
            "window_id": ui_state.as_ref().map(|s| s.window_id.clone()),
            "ui_revision": ui_state.as_ref().map(|s| s.ui_revision),
            "artifact_dir": self.artifact_dir().to_string_lossy(),
            "complexes_count": complexes.len(),
            "complex_ids": complex_ids,
            "stored_runs": runs,
            "md_sessions": md_sessions,
            "provenance_count": self.core.list_provenance().len(),
            "active_project": active_project,
        })
    }
}

#[derive(Debug, Deserialize)]
pub struct AgentCallRequest {
    pub tool: String,
    #[serde(default)]
    pub arguments: Value,
}

pub async fn handle_agent_ping(State(state): State<DaemonState>) -> Json<Value> {
    state.agent_broker.touch_activity();
    Json(json!({
        "ok": true,
        "session_mode": state.agent_broker.session_mode(),
        "pid": std::process::id(),
        "version": env!("CARGO_PKG_VERSION"),
        "ui_connected": state.agent_broker.ui_relay.is_connected(),
    }))
}

pub async fn handle_agent_tools(State(state): State<DaemonState>) -> Json<Value> {
    state.agent_broker.touch_activity();
    Json(json!({
        "tools": agent_tool_definitions(),
    }))
}

pub async fn handle_agent_call(
    State(state): State<DaemonState>,
    Json(req): Json<AgentCallRequest>,
) -> Response {
    state.agent_broker.touch_activity();
    match state
        .agent_broker
        .execute_tool_with_caller(ToolCallerKind::ExternalHttp, &req.tool, req.arguments)
        .await
    {
        Ok(val) => Json(cap_reply_json(val, MAX_AGENT_REPLY_BYTES)).into_response(),
        Err((status, err)) => structured_error_response(status, err),
    }
}

/// WebSocket relay endpoint (`/api/agent/ui-ws`).
/// Authenticates strictly via the first `UiRelayClientMsg::Hello { token, window_id, state }`
/// using the daemon UI token (external `agent_token` holders are explicitly denied).
pub async fn handle_agent_ui_ws(mut socket: WebSocket, state: DaemonState) {
    let first = tokio::time::timeout(Duration::from_secs(5), socket.recv()).await;
    let first_text = match first {
        Ok(Some(Ok(Message::Text(t)))) => t,
        _ => {
            let _ = socket.send(Message::Close(None)).await;
            return;
        }
    };
    let Ok(UiRelayClientMsg::Hello {
        token,
        window_id,
        state: mut ui_state,
    }) = serde_json::from_str::<UiRelayClientMsg>(&first_text)
    else {
        let _ = socket.send(Message::Close(None)).await;
        return;
    };

    let trimmed_tok = token.trim();
    if !constant_time_eq(trimmed_tok, &state.token) {
        let _ = socket.send(Message::Close(None)).await;
        return;
    }

    let clean_window_id = if window_id.trim().is_empty() {
        "main".to_string()
    } else {
        window_id.trim().to_string()
    };
    ui_state.window_id = clean_window_id.clone();
    ui_state.updated_at_ms = current_epoch_ms();

    let my_epoch = state
        .agent_broker
        .ui_relay
        .conn_counter
        .fetch_add(1, Ordering::SeqCst);
    let has_direct = state
        .agent_broker
        .ui_relay
        .direct_window
        .read()
        .map(|g| g.is_some())
        .unwrap_or(false);
    if !has_direct {
        state.agent_broker.ui_relay.clear_pending().await;
    }

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<UiRelayServerMsg>();
    {
        if let Ok(mut guard) = state.agent_broker.ui_relay.ws_window.write() {
            *guard = Some(UiWindowConnection {
                window_id: clean_window_id.clone(),
                connection_epoch: my_epoch,
                cmd_tx,
                state: ui_state.clone(),
            });
        }
    }

    let welcome = UiRelayServerMsg::Welcome {
        session_mode: state.agent_broker.session_mode(),
        ui_revision: ui_state.ui_revision,
        artifact_dir: state.agent_broker.artifact_dir().to_string_lossy().to_string(),
    };
    if let Ok(text) = serde_json::to_string(&welcome) {
        if socket.send(Message::Text(text.into())).await.is_err() {
            cleanup_ui_window(&state, &clean_window_id, my_epoch).await;
            return;
        }
    }

    loop {
        tokio::select! {
            biased;
            maybe_cmd = cmd_rx.recv() => {
                let Some(server_msg) = maybe_cmd else { break };
                let Ok(text) = serde_json::to_string(&server_msg) else { continue };
                if socket.send(Message::Text(text.into())).await.is_err() {
                    break;
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<UiRelayClientMsg>(&text) {
                            Ok(UiRelayClientMsg::State { window_id: wid, state: next_state }) => {
                                state.agent_broker.touch_activity();
                                let target_win = if wid.trim().is_empty() {
                                    clean_window_id.as_str()
                                } else {
                                    wid.trim()
                                };
                                UiRelayBroker::apply_client_state_to_slot(
                                    &state.agent_broker.ui_relay.ws_window,
                                    target_win,
                                    my_epoch,
                                    next_state,
                                );
                            }
                            Ok(UiRelayClientMsg::Ack {
                                request_id,
                                ok,
                                ui_revision,
                                data,
                                error,
                                state: ack_state,
                            }) => {
                                state.agent_broker.touch_activity();
                                UiRelayBroker::apply_client_ack_to_slot(
                                    &state.agent_broker.ui_relay.ws_window,
                                    &clean_window_id,
                                    my_epoch,
                                    ui_revision,
                                    ack_state,
                                );
                                state.agent_broker.ui_relay.resolve_ack(
                                    &request_id,
                                    UiAckPayload { ok, ui_revision, data, error },
                                ).await;
                            }
                            Ok(UiRelayClientMsg::HumanEvent { action, params, input_sha256, output_sha256 }) => {
                                state.agent_broker.touch_activity();
                                state.agent_broker.core.append_provenance(
                                    ProvenanceActor::Human,
                                    action,
                                    params,
                                    input_sha256,
                                    output_sha256,
                                    None,
                                );
                            }
                            Ok(UiRelayClientMsg::Hello { .. }) | Err(_) => {}
                        }
                    }
                    Some(Ok(Message::Ping(p))) => {
                        if socket.send(Message::Pong(p)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                    _ => {}
                }
            }
        }
    }

    cleanup_ui_window(&state, &clean_window_id, my_epoch).await;
}

async fn cleanup_ui_window(state: &DaemonState, window_id: &str, my_epoch: u64) {
    let mut cleared = false;
    if let Ok(mut guard) = state.agent_broker.ui_relay.ws_window.write() {
        if guard
            .as_ref()
            .is_some_and(|w| w.window_id == window_id && w.connection_epoch == my_epoch)
        {
            *guard = None;
            cleared = true;
        }
    }
    let has_direct = state
        .agent_broker
        .ui_relay
        .direct_window
        .read()
        .map(|g| g.is_some())
        .unwrap_or(false);
    if cleared && !has_direct {
        state.agent_broker.ui_relay.clear_pending().await;
    }
}

pub(crate) fn core_err_pair(err: CoreError) -> (StatusCode, StructuredError) {
    let structured = err.to_structured_error();
    let resp = core_error_response(err);
    (resp.status(), structured)
}

pub(crate) fn bad_req(field: &str, message: impl Into<String>) -> (StatusCode, StructuredError) {
    (
        StatusCode::BAD_REQUEST,
        StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: message.into(),
            field: Some(field.to_string()),
            detail: None,
        },
    )
}

pub(crate) fn arg_str<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

pub(crate) fn req_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, (StatusCode, StructuredError)> {
    arg_str(args, key).ok_or_else(|| bad_req(key, format!("Missing required string '{key}'")))
}

/// Atomically writes an agent session discovery JSON file with restrictive owner-only permissions.
pub fn write_agent_session_file(path: &Path, record: &AgentSessionRecord) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create session dir failed: {e}"))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let json_bytes = serde_json::to_vec_pretty(record)
        .map_err(|e| format!("serialize session record failed: {e}"))?;
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("open temp session file failed: {e}"))?;
        f.write_all(&json_bytes)
            .map_err(|e| format!("write temp session file failed: {e}"))?;
        let _ = f.flush();
    }
    if fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(path);
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("rename session file failed: {e}")
        })?;
    }
    Ok(())
}

/// Removes the agent session file only if it still points to the current process PID.
pub fn remove_agent_session_file_if_owned(path: &Path) {
    let Ok(bytes) = fs::read(path) else {
        return;
    };
    let Ok(rec) = serde_json::from_slice::<AgentSessionRecord>(&bytes) else {
        return;
    };
    if rec.pid == std::process::id() {
        let _ = fs::remove_file(path);
    }
}

/// Convenience helper returning the live UI session file path (`live-session.json`).
pub fn live_session_file_path() -> PathBuf {
    agent_state_dir().join("live-session.json")
}

/// Convenience helper returning the headless daemon session file path (`headless-session.json`).
pub fn headless_session_file_path() -> PathBuf {
    agent_state_dir().join("headless-session.json")
}
