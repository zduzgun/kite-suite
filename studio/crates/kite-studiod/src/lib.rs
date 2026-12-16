//! Localhost-only HTTP & WebSocket daemon serving `kite-proto` binary frames with token & Origin checks.

pub mod agent;
pub mod copilot;

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{DefaultBodyLimit, Path as AxumPath, RawQuery, Request, State};
use axum::http::header::{
    ACCESS_CONTROL_ALLOW_HEADERS, ACCESS_CONTROL_ALLOW_METHODS, ACCESS_CONTROL_ALLOW_ORIGIN,
    ACCESS_CONTROL_EXPOSE_HEADERS, AUTHORIZATION, CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE,
    ORIGIN, VARY,
};
use axum::http::{HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use kite_proto::{
    AffinityValidationReport, AffinityValidationRequest, ApexCalibrateRequest,
    ApexCalibrationReport, ApexCiteRequest, ApexCiteResponse, ApexDoctorReport, ApexDoctorRequest,
    ApexLicensesRequest, ApexLicensesResponse, ApexRescoreReport, ApexRescoreRequest,
    ApexScoreReport, ApexScoreRequest, ApexSupportReport, ApexSupportRequest, ApexTypeRawReport,
    ApexTypeRawRequest, ApexVerifyScoresReport, ApexVerifyScoresRequest, BatchDockingReport,
    BatchDockingSpec, BatchExportFormat, BatchProgressEvent, BatchRescoreTopRequest,
    BlenderBridgeScriptInfo, BlenderRenderResult, BlenderSceneManifest, ComplexSequenceReport,
    ComplexSummary, DockingCapabilities, DockingJobResult, DockingJobSpec, DockingProgressEvent,
    GridBox, InteractionDiagram2dReport, InteractionRow, KiteErrorCode, LigandLibraryItem,
    MdAlignMode, MdAnalysisReport, MdAnalyzeRequest, MdExportKind, MdOpenRequest, MdSessionSummary,
    MdUploadRequest, MeasureGeometryRequest, MeasurementResult, MolecularSurfaceRequest,
    MultiProteinBatchProgressEvent, MultiProteinBatchReport, MultiProteinBatchSpec,
    PoseComparisonReport, PoseComparisonRequest, PrepConfig, ProjectAuditSnapshot,
    ProjectInspectReport, ProjectLoadResponse, ProjectSaveRequest, ReceptorPrepReport,
    ResolvedMatrixPlan, RunExternalDockerAffinityReport, RunExternalDockerAffinityRequest,
    RuntimeManifest,
    StagedBlenderScene, StructuredError, SuperposeRequest, SuperposeResult,
    UniversalScoreBatchReport, UniversalScoreBatchRequest, UploadLigandsRequest,
    UploadLigandsResponse, UploadReceptorRequest, UploadedReceptorResponse,
    WholeReceptorBoxRequest,
};
use kite_studio_core::{CoreError, StudioCore};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

/// Maximum single benchmark blob size accepted by HTTP/WS endpoints (64 MiB).
pub const MAX_BENCH_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of pose frames streamed per `stream_poses` request.
pub const MAX_POSE_STREAM_COUNT: u32 = 1000;

/// Resolves a relative frontend asset path (e.g. `"index.html"` or `"assets/index.js"`)
/// into raw bytes and its HTTP `Content-Type` header.
pub type StaticAssetResolver = Arc<dyn Fn(&str) -> Option<(Vec<u8>, String)> + Send + Sync>;

/// Infers a web MIME type from a path's file extension, preferring known web extensions
/// so module scripts and WASM assets never fail strict browser MIME checks.
pub fn infer_mime_type(path: &str, fallback: Option<&str>) -> String {
    let clean = path.split(['?', '#']).next().unwrap_or(path);
    let ext = clean
        .rsplit_once('.')
        .map(|(_, e)| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8".to_string(),
        "js" | "mjs" => "application/javascript; charset=utf-8".to_string(),
        "css" => "text/css; charset=utf-8".to_string(),
        "json" => "application/json; charset=utf-8".to_string(),
        "svg" => "image/svg+xml".to_string(),
        "png" => "image/png".to_string(),
        "jpg" | "jpeg" => "image/jpeg".to_string(),
        "wasm" => "application/wasm".to_string(),
        "tza" | "bin" | "glb" => "application/octet-stream".to_string(),
        "pdb" | "cif" | "mmcif" | "sdf" | "mol2" | "txt" => "text/plain; charset=utf-8".to_string(),
        "ico" => "image/x-icon".to_string(),
        _ => fallback
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("application/octet-stream")
            .to_string(),
    }
}

/// Builds a [`StaticAssetResolver`] that safely serves files from a built frontend directory (`dist/`).
pub fn dir_asset_resolver(root: PathBuf) -> StaticAssetResolver {
    let Ok(canon_root) = std::fs::canonicalize(&root) else {
        return Arc::new(|_| None);
    };
    Arc::new(move |raw_path: &str| {
        if raw_path.contains('\\') || raw_path.contains('\0') {
            return None;
        }
        let clean = raw_path.trim_start_matches('/');
        let rel = if clean.is_empty() { "index.html" } else { clean };
        let rel_path = Path::new(rel);
        for comp in rel_path.components() {
            match comp {
                Component::Normal(_) | Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
            }
        }
        let candidate = canon_root.join(rel_path);
        let canon_file = std::fs::canonicalize(&candidate).ok()?;
        if !canon_file.starts_with(&canon_root) || !canon_file.is_file() {
            return None;
        }
        let bytes = std::fs::read(&canon_file).ok()?;
        let mime = infer_mime_type(rel, None);
        Some((bytes, mime))
    })
}

fn encode_uri_component_ascii(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Shared daemon state.
#[derive(Clone)]
pub struct DaemonState {
    pub core: Arc<StudioCore>,
    pub token: Arc<String>,
    pub static_assets: Option<StaticAssetResolver>,
    pub studio_handoff: Arc<RwLock<Option<serde_json::Value>>>,
    pub agent_broker: Arc<agent::AgentBroker>,
}

/// Handle to a running `kite-studiod` instance bound strictly to `127.0.0.1`.
pub struct RunningDaemon {
    pub addr: SocketAddr,
    pub token: String,
    pub core: Arc<StudioCore>,
    pub agent_broker: Arc<agent::AgentBroker>,
    studio_handoff: Arc<RwLock<Option<serde_json::Value>>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: JoinHandle<Result<(), std::io::Error>>,
}

impl RunningDaemon {
    /// Returns the base HTTP URL (`http://127.0.0.1:<port>`).
    pub fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    /// Returns the authenticated WebSocket URL (`ws://127.0.0.1:<port>/ws?token=...`).
    pub fn ws_url(&self) -> String {
        format!("ws://{}/ws?token={}", self.addr, self.token)
    }

    /// Returns the `/api/agent/ui-ws` WebSocket URL for live window enrollment (authenticates via first message).
    pub fn agent_ui_ws_url(&self) -> String {
        format!("ws://{}/api/agent/ui-ws", self.addr)
    }

    /// Enables the scoped AI Agent Bridge (`live-desktop`, `live-browser`, or `headless-daemon`)
    /// and returns a fresh CSPRNG [`kite_proto::AgentSessionRecord`].
    pub fn enable_agent_bridge(
        &self,
        mode: &str,
        artifact_dir: Option<PathBuf>,
        extra_roots: &[PathBuf],
    ) -> kite_proto::AgentSessionRecord {
        self.agent_broker
            .enable(&self.base_url(), mode, artifact_dir, extra_roots)
    }

    /// Disables the scoped AI Agent Bridge and revokes its bearer token immediately.
    pub fn disable_agent_bridge(&self) {
        self.agent_broker.disable();
    }

    /// Returns lightweight agent bridge & UI connection telemetry.
    pub fn agent_status(&self) -> serde_json::Value {
        self.agent_broker.status_snapshot()
    }

    /// Returns the last Unix timestamp (ms) when any agent route or UI relay event ran.
    pub fn last_agent_activity_ms(&self) -> u64 {
        self.agent_broker.last_activity_ms()
    }

    /// Stores the latest desktop -> browser handoff state (camera, appearance, pose, labels).
    pub fn set_studio_handoff(&self, payload: Option<serde_json::Value>) {
        if let Ok(mut guard) = self.studio_handoff.write() {
            *guard = payload;
        }
    }

    /// Returns an authenticated browser URL targeting Tab 3 Studio Render (WebGPU + OIDN).
    pub fn browser_studio_url(&self, complex_id: Option<&str>, handoff: bool) -> String {
        let base = self.base_url();
        let mut qs = vec!["tab=studio".to_string()];
        if handoff {
            qs.push("handoff=1".to_string());
        }
        if let Some(cid) = complex_id.map(str::trim).filter(|s| !s.is_empty()) {
            qs.push(format!("complex={}", encode_uri_component_ascii(cid)));
        }
        qs.push(format!("daemon={}", encode_uri_component_ascii(&base)));
        qs.push(format!("token={}", encode_uri_component_ascii(&self.token)));
        format!("{base}/?{}", qs.join("&"))
    }

    /// Signals graceful shutdown and awaits server completion.
    pub async fn shutdown(mut self) -> Result<(), std::io::Error> {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        match self.join_handle.await {
            Ok(res) => res,
            Err(join_err) => Err(std::io::Error::other(join_err.to_string())),
        }
    }

    /// Awaits server completion (until external shutdown or error).
    pub async fn wait(self) -> Result<(), std::io::Error> {
        match self.join_handle.await {
            Ok(res) => res,
            Err(join_err) => Err(std::io::Error::other(join_err.to_string())),
        }
    }
}

/// Generates an unpredictable CSPRNG session token using `getrandom` (with mixed fallback).
pub fn generate_session_token() -> String {
    let mut buf = [0u8; 16];
    if getrandom::fill(&mut buf).is_ok() {
        let mut out = String::with_capacity(32);
        for byte in buf {
            use std::fmt::Write as _;
            let _ = write!(out, "{byte:02x}");
        }
        return out;
    }
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());

    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(nanos);
    h1.write_u64(seq);

    let mut h2 = RandomState::new().build_hasher();
    h2.write_u64(pid);
    h2.write_u64(nanos.rotate_left(19) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));

    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

/// Validates whether a request `Origin` header belongs to an approved local/Tauri origin.
pub fn is_allowed_origin(origin: &str) -> bool {
    if origin == "tauri://localhost" || origin == "http://tauri.localhost" {
        return true;
    }

    for prefix in ["http://localhost", "http://127.0.0.1"] {
        if let Some(rest) = origin.strip_prefix(prefix) {
            if rest.is_empty() {
                return true;
            }
            if let Some(port_str) = rest.strip_prefix(':') {
                return !port_str.is_empty()
                    && port_str.bytes().all(|b| b.is_ascii_digit())
                    && port_str.parse::<u16>().is_ok();
            }
        }
    }

    false
}

/// Builds the Axum router with token and `Origin` validation middleware.
pub fn build_router(core: StudioCore, token: String) -> Router {
    build_router_with_assets(core, token, None).0
}

/// Builds the Axum router with optional static frontend serving (`GET`/`HEAD` fallback)
/// alongside token-protected `/api/*`, `/ws`, and scoped `/api/agent/*` endpoints.
pub fn build_router_with_assets(
    core: StudioCore,
    token: String,
    static_assets: Option<StaticAssetResolver>,
) -> (Router, Arc<RwLock<Option<serde_json::Value>>>) {
    let (router, studio_handoff, _core_arc, _broker) =
        build_router_full(core, token, static_assets, None);
    (router, studio_handoff)
}

type BuiltRouter = (
    Router,
    Arc<RwLock<Option<serde_json::Value>>>,
    Arc<StudioCore>,
    Arc<agent::AgentBroker>,
);

fn build_router_full(
    core: StudioCore,
    token: String,
    static_assets: Option<StaticAssetResolver>,
    agent_broker_override: Option<Arc<agent::AgentBroker>>,
) -> BuiltRouter {
    let studio_handoff = Arc::new(RwLock::new(None));
    let (core_arc, agent_broker) = match agent_broker_override {
        Some(broker) => (Arc::clone(&broker.core), broker),
        None => {
            let core_arc = Arc::new(core);
            let broker = Arc::new(agent::AgentBroker::new(Arc::clone(&core_arc)));
            (core_arc, broker)
        }
    };
    let state = DaemonState {
        core: Arc::clone(&core_arc),
        token: Arc::new(token),
        static_assets,
        studio_handoff: Arc::clone(&studio_handoff),
        agent_broker: Arc::clone(&agent_broker),
    };

    let router = Router::new()
        .route("/api/manifest", get(handle_manifest))
        .route(
            "/api/studio/handoff",
            get(handle_get_studio_handoff).post(handle_set_studio_handoff),
        )
        .route("/api/complexes", get(handle_complexes))
        .route("/api/complex/{id}", get(handle_complex_frame))
        .route("/api/receptors/upload", post(handle_upload_receptor))
        .route("/api/ligands/upload", post(handle_upload_ligands))
        .route("/api/ligands", get(handle_list_ligands))
        .route("/api/ligands/remove", post(handle_remove_ligand))
        .route("/api/ligands/clear", post(handle_clear_ligands))
        .route("/api/prep/{id}", get(handle_receptor_prep))
        .route("/api/prep/inspect", post(handle_receptor_prep_inspect))
        .route("/api/grid-box/auto", post(handle_auto_grid_box))
        .route("/api/grid-box/blind", post(handle_blind_grid_box))
        .route("/api/apex/doctor", post(handle_apex_doctor))
        .route("/api/apex/calibrate", post(handle_apex_calibrate))
        .route("/api/apex/score", post(handle_apex_score))
        .route("/api/apex/rescore", post(handle_apex_rescore))
        .route("/api/apex/score-batch", post(handle_apex_score_batch))
        .route("/api/apex/run-docker", post(handle_apex_run_docker))
        .route("/api/apex/support", post(handle_apex_support))
        .route("/api/affinity/validate", post(handle_affinity_validate))
        .route("/api/apex/type-raw", post(handle_apex_type_raw))
        .route("/api/apex/verify-scores", post(handle_apex_verify_scores))
        .route("/api/apex/cite", post(handle_apex_cite))
        .route("/api/apex/licenses", post(handle_apex_licenses))
        .route("/api/interactions", post(handle_interactions))
        .route("/api/diagram-2d/{id}", get(handle_get_diagram_2d))
        .route("/api/diagram-2d", post(handle_post_diagram_2d))
        .route("/api/sequence/{id}", get(handle_get_sequence))
        .route("/api/sequence", post(handle_post_sequence))
        .route("/api/measure", post(handle_measure_geometry))
        .route("/api/analyze/superpose", post(handle_analyze_superpose))
        .route("/api/analyze/compare-poses", post(handle_analyze_compare_poses))
        .route("/api/surface/mesh", post(handle_surface_mesh))
        .route("/api/md/open", post(handle_md_open))
        .route("/api/md/upload", post(handle_md_upload))
        .route("/api/md/sessions", get(handle_md_list))
        .route("/api/md/sessions/{id}", delete(handle_md_close))
        .route("/api/md/sessions/{id}/topology", get(handle_md_topology))
        .route("/api/md/sessions/{id}/frame/{index}", get(handle_md_frame))
        .route("/api/md/analyze", post(handle_md_analyze))
        .route("/api/md/sessions/{id}/export/{kind}", get(handle_md_export))
        .route("/api/md/sessions/{id}/snapshot/{index}", post(handle_md_snapshot))
        .route("/api/dock/capabilities", get(handle_dock_capabilities))
        .route("/api/dock/run", post(handle_dock_run))
        .route("/api/dock/batch/run", post(handle_batch_dock_run))
        .route("/api/dock/batch/rescore", post(handle_batch_dock_rescore))
        .route("/api/dock/batch/cancel", post(handle_batch_dock_cancel))
        .route("/api/dock/batch/{batch_id}", get(handle_get_batch_report))
        .route(
            "/api/dock/batch/{batch_id}/export/{format}",
            get(handle_export_batch),
        )
        .route(
            "/api/dock/multi-batch/resolve",
            post(handle_resolve_campaign),
        )
        .route(
            "/api/dock/multi-batch/bundle",
            post(handle_export_campaign_bundle),
        )
        .route(
            "/api/dock/multi-batch/bundle/artifact",
            post(handle_write_campaign_bundle_artifact),
        )
        .route(
            "/api/dock/multi-batch/run",
            post(handle_multi_protein_batch_run),
        )
        .route(
            "/api/dock/multi-batch/{matrix_id}",
            get(handle_get_multi_protein_report),
        )
        .route(
            "/api/dock/multi-batch/{matrix_id}/export/{format}",
            get(handle_export_multi_protein),
        )
        .route("/api/bench/{size}", get(handle_bench_frame))
        .route("/api/blender/capabilities", get(handle_blender_capabilities))
        .route("/api/blender/probe", get(handle_blender_probe))
        .route("/api/blender/stage", post(handle_blender_stage))
        .route("/api/blender/stage/{stage_id}/glb", get(handle_blender_stage_glb))
        .route("/api/blender/stage/{stage_id}/live", post(handle_blender_live_frame))
        .route("/api/blender/live/stop", post(handle_blender_live_stop))
        .route("/api/blender/intro/ack", post(handle_blender_intro_ack))
        .route("/api/blender/bridge-script", get(handle_blender_bridge_script))
        .route("/api/blender/render", post(handle_blender_render))
        .route("/api/blender/render/{render_id}/png", get(handle_blender_render_png))
        .route("/api/blender/render/{render_id}/output", get(handle_blender_render_output))
        .route("/api/blender/cancel", post(handle_blender_cancel))
        .route("/api/project/audit", get(handle_project_audit))
        .route("/api/project/save", post(handle_project_save))
        .route(
            "/api/project/inspect",
            post(handle_project_inspect).layer(DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route(
            "/api/project/load",
            post(handle_project_load).layer(DefaultBodyLimit::max(512 * 1024 * 1024)),
        )
        .route("/api/agent/ping", get(agent::handle_agent_ping))
        .route("/api/agent/tools", get(agent::handle_agent_tools))
        .route("/api/agent/call", post(agent::handle_agent_call))
        .route("/api/agent/ui-ws", get(handle_agent_ui_ws_upgrade))
        .route("/ws", get(handle_ws_upgrade))
        .fallback(handle_static_asset)
        .layer(DefaultBodyLimit::max(256 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_and_origin_middleware,
        ))
        .with_state(state);

    (router, studio_handoff, core_arc, agent_broker)
}

/// Binds strictly to `127.0.0.1:<port>`, generates a session token, and spawns the server.
pub async fn bind_and_serve(core: StudioCore, port: u16) -> Result<RunningDaemon, std::io::Error> {
    bind_and_serve_with_assets(core, port, None).await
}

/// Binds strictly to `127.0.0.1:<port>` with optional static frontend serving (`static_assets`).
pub async fn bind_and_serve_with_assets(
    core: StudioCore,
    port: u16,
    static_assets: Option<StaticAssetResolver>,
) -> Result<RunningDaemon, std::io::Error> {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let token = generate_session_token();
    let (app, studio_handoff, core_arc, agent_broker) =
        build_router_full(core, token.clone(), static_assets, None);

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let join_handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await
    });

    Ok(RunningDaemon {
        addr: bound_addr,
        token,
        core: core_arc,
        agent_broker,
        studio_handoff,
        shutdown_tx: Some(shutdown_tx),
        join_handle,
    })
}

/// Binds strictly to `127.0.0.1:<port>` reusing a caller-owned persistent [`agent::AgentBroker`].
pub async fn bind_and_serve_with_broker(
    core: StudioCore,
    agent_broker: Arc<agent::AgentBroker>,
    port: u16,
    static_assets: Option<StaticAssetResolver>,
) -> Result<RunningDaemon, std::io::Error> {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let token = generate_session_token();
    let (app, studio_handoff, core_arc, agent_broker) =
        build_router_full(core, token.clone(), static_assets, Some(agent_broker));

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let join_handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = shutdown_rx.await;
            })
            .await
    });

    Ok(RunningDaemon {
        addr: bound_addr,
        token,
        core: core_arc,
        agent_broker,
        studio_handoff,
        shutdown_tx: Some(shutdown_tx),
        join_handle,
    })
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

async fn auth_and_origin_middleware(
    State(state): State<DaemonState>,
    req: Request,
    next: Next,
) -> Response {
    let allowed_origin = match req.headers().get(ORIGIN) {
        Some(raw) => {
            let Ok(origin_str) = raw.to_str() else {
                return (StatusCode::FORBIDDEN, "Invalid Origin header").into_response();
            };
            if !is_allowed_origin(origin_str) {
                return (StatusCode::FORBIDDEN, "Origin not allowed").into_response();
            }
            Some(origin_str.to_string())
        }
        None => None,
    };

    if req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(&mut resp, allowed_origin.as_deref());
        return resp;
    }

    let path = req.uri().path();
    let is_static_get = state.static_assets.is_some()
        && !path.starts_with("/api/")
        && path != "/ws"
        && matches!(*req.method(), Method::GET | Method::HEAD);

    if !is_static_get {
        if path == "/api/agent/ui-ws" {
            // Live UI WebSocket authenticates via first UiRelayClientMsg::Hello message (never query URL token).
        } else if path.starts_with("/api/agent/") {
            let bearer_token = req
                .headers()
                .get(AUTHORIZATION)
                .and_then(|h| h.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "));
            if !state.agent_broker.is_authorized_agent_token(bearer_token) {
                let mut resp = (
                    StatusCode::UNAUTHORIZED,
                    "Missing, disabled, or invalid AI agent bearer token",
                )
                    .into_response();
                apply_cors_headers(&mut resp, allowed_origin.as_deref());
                return resp;
            }
        } else {
            let query_token = req
                .uri()
                .query()
                .and_then(|q| extract_query_param(q, "token"));
            let bearer_token = req
                .headers()
                .get(AUTHORIZATION)
                .and_then(|h| h.to_str().ok())
                .and_then(|s| s.strip_prefix("Bearer "));

            let provided = query_token.or(bearer_token);
            let authorized = provided.is_some_and(|tok| constant_time_eq(tok, &state.token));
            if !authorized {
                let mut resp =
                    (StatusCode::UNAUTHORIZED, "Missing or invalid session token").into_response();
                apply_cors_headers(&mut resp, allowed_origin.as_deref());
                return resp;
            }
        }
    }

    let mut resp = next.run(req).await;
    apply_cors_headers(&mut resp, allowed_origin.as_deref());
    resp
}

fn apply_cors_headers(resp: &mut Response, allowed_origin: Option<&str>) {
    let Some(origin) = allowed_origin else {
        return;
    };
    if let Ok(val) = HeaderValue::from_str(origin) {
        let headers = resp.headers_mut();
        headers.insert(ACCESS_CONTROL_ALLOW_ORIGIN, val);
        headers.insert(VARY, HeaderValue::from_static("Origin"));
        headers.insert(
            ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, DELETE, OPTIONS"),
        );
        headers.insert(
            ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("Authorization, Content-Type"),
        );
        headers.insert(
            ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static(
                "X-Kite-Filename, X-Kite-Archive-Sha256, X-Kite-Summary-Json",
            ),
        );
    }
}

async fn handle_get_studio_handoff(State(state): State<DaemonState>) -> Json<serde_json::Value> {
    let val = state
        .studio_handoff
        .read()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or(serde_json::Value::Null);
    Json(val)
}

async fn handle_set_studio_handoff(
    State(state): State<DaemonState>,
    Json(payload): Json<serde_json::Value>,
) -> Json<serde_json::Value> {
    if let Ok(mut guard) = state.studio_handoff.write() {
        *guard = if payload.is_null() { None } else { Some(payload) };
    }
    Json(serde_json::json!({ "ok": true }))
}

fn decode_query_component(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (h1, h2) {
                out.push(((a << 4) | b) as u8);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[derive(Debug, Deserialize)]
struct BlenderRenderHttpRequest {
    stage_id: String,
    manifest: BlenderSceneManifest,
}

async fn handle_blender_capabilities(
    State(state): State<DaemonState>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let bin_override = raw_q
        .as_deref()
        .and_then(|q| extract_query_param(q, "bin"))
        .map(decode_query_component)
        .filter(|s| !s.trim().is_empty());
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.discover_blender_capabilities(bin_override.as_deref())
    })
    .await
    {
        Ok(caps) => Json(caps).into_response(),
        Err(err) => internal_join_error("Blender discovery worker join error", err),
    }
}

async fn handle_blender_probe(
    State(state): State<DaemonState>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let bin_override = raw_q
        .as_deref()
        .and_then(|q| extract_query_param(q, "bin"))
        .map(decode_query_component)
        .filter(|s| !s.trim().is_empty());
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.probe_blender_bridge(bin_override.as_deref()))
        .await
    {
        Ok(caps) => Json(caps).into_response(),
        Err(err) => internal_join_error("Blender probe worker join error", err),
    }
}

async fn handle_blender_stage(State(state): State<DaemonState>, body: Bytes) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.stage_blender_glb(&body)).await {
        Ok(Ok(staged)) => Json::<StagedBlenderScene>(staged).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(err) => internal_join_error("Blender stage worker join error", err),
    }
}

async fn handle_blender_stage_glb(
    State(state): State<DaemonState>,
    AxumPath(stage_id): AxumPath<String>,
) -> Response {
    match state.core.get_staged_blender_glb(&stage_id) {
        Ok(bytes) => {
            let mut resp = (StatusCode::OK, Bytes::from(bytes)).into_response();
            resp.headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("model/gltf-binary"));
            resp
        }
        Err(err) => core_error_response(err),
    }
}

async fn handle_blender_render(
    State(state): State<DaemonState>,
    Json(req): Json<BlenderRenderHttpRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.run_blender_render(&req.stage_id, req.manifest, |_| {})
    })
    .await
    {
        Ok(Ok(res)) => Json::<BlenderRenderResult>(res).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(err) => internal_join_error("Blender render worker join error", err),
    }
}

async fn handle_blender_render_output(
    State(state): State<DaemonState>,
    AxumPath(render_id): AxumPath<String>,
) -> Response {
    match state.core.get_blender_render_output(&render_id) {
        Ok((filename, mime, bytes)) => {
            let safe_filename: String = filename
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                .collect();
            let disp = format!("attachment; filename=\"{safe_filename}\"");
            let mut resp = (StatusCode::OK, Bytes::from(bytes)).into_response();
            if let Ok(ct) = HeaderValue::from_str(&mime) {
                resp.headers_mut().insert(CONTENT_TYPE, ct);
            }
            if let Ok(cd) = HeaderValue::from_str(&disp) {
                resp.headers_mut().insert(CONTENT_DISPOSITION, cd);
            }
            resp
        }
        Err(err) => core_error_response(err),
    }
}

async fn handle_blender_render_png(
    State(state): State<DaemonState>,
    AxumPath(render_id): AxumPath<String>,
) -> Response {
    handle_blender_render_output(State(state), AxumPath(render_id)).await
}

async fn handle_blender_cancel(State(state): State<DaemonState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "cancelled": state.core.cancel_blender_render() }))
}

async fn handle_blender_live_frame(
    State(state): State<DaemonState>,
    AxumPath(stage_id): AxumPath<String>,
    Json(manifest): Json<BlenderSceneManifest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.render_live_blender_frame(&stage_id, manifest))
        .await
    {
        Ok(Ok(res)) => Json::<BlenderRenderResult>(res).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(err) => internal_join_error("Blender live worker join error", err),
    }
}

async fn handle_blender_live_stop(State(state): State<DaemonState>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "stopped": state.core.stop_live_blender_worker() }))
}

#[derive(Debug, Default, Deserialize)]
struct BlenderIntroAckHttpRequest {
    #[serde(default)]
    version: Option<u32>,
}

async fn handle_blender_intro_ack(
    State(state): State<DaemonState>,
    body: Bytes,
) -> Response {
    let req: BlenderIntroAckHttpRequest = if body.is_empty() {
        BlenderIntroAckHttpRequest::default()
    } else {
        serde_json::from_slice(&body).unwrap_or_default()
    };
    match state
        .core
        .acknowledge_blender_intro(req.version.unwrap_or(1))
    {
        Ok(ver) => Json(serde_json::json!({ "intro_ack_version": ver })).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_blender_bridge_script(State(state): State<DaemonState>) -> Response {
    match state.core.get_blender_bridge_script_info() {
        Ok(info) => Json::<BlenderBridgeScriptInfo>(info).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_static_asset(State(state): State<DaemonState>, req: Request) -> Response {
    let Some(resolver) = &state.static_assets else {
        return (StatusCode::NOT_FOUND, "Not Found").into_response();
    };
    if !matches!(*req.method(), Method::GET | Method::HEAD) {
        return (StatusCode::METHOD_NOT_ALLOWED, "Method Not Allowed").into_response();
    }
    let path = req.uri().path();
    if path.contains("..") || path.contains('\\') {
        return (StatusCode::BAD_REQUEST, "Invalid asset path").into_response();
    }
    let Some((bytes, mime)) = (resolver)(path) else {
        return (StatusCode::NOT_FOUND, "Asset not found").into_response();
    };
    let cache = if path == "/" || path.ends_with(".html") {
        "no-store"
    } else {
        "public, max-age=3600"
    };
    let body = if *req.method() == Method::HEAD {
        Body::empty()
    } else {
        Body::from(bytes)
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, mime)
        .header(CACHE_CONTROL, cache)
        .body(body)
        .unwrap_or_else(|_| (StatusCode::INTERNAL_SERVER_ERROR, "Response build error").into_response())
}

async fn handle_manifest(State(state): State<DaemonState>) -> Json<RuntimeManifest> {
    Json(state.core.runtime_manifest())
}

async fn handle_complexes(State(state): State<DaemonState>) -> Json<Vec<ComplexSummary>> {
    Json(state.core.list_complexes())
}

async fn handle_complex_frame(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.core.load_complex_frame(&id, 1) {
        Ok(frame) => (
            StatusCode::OK,
            [(CONTENT_TYPE, "application/octet-stream")],
            Bytes::from(frame),
        )
            .into_response(),
        Err(err) => core_error_response(err),
    }
}

#[derive(Debug, Serialize)]
struct ErrorResponseBody {
    error: StructuredError,
}

fn core_error_response(err: CoreError) -> Response {
    let status = match &err {
        CoreError::InvalidComplexId(_)
        | CoreError::InvalidLigandCoords { .. }
        | CoreError::InvalidGridBox(_)
        | CoreError::InvalidDockingConfig { .. }
        | CoreError::NoSearchEnginesSelected
        | CoreError::UnsupportedFormat(_)
        | CoreError::EmptyLigandLibrary(_)
        | CoreError::InvalidMeasurement(_)
        | CoreError::InvalidSuperpose(_)
        | CoreError::InvalidMdInput(_)
        | CoreError::InvalidProjectArchive(_)
        | CoreError::CampaignEmptyTarget(_)
        | CoreError::CampaignApoBlindUnconfirmed(_)
        | CoreError::CampaignUnresolvedSet(_) => StatusCode::BAD_REQUEST,
        CoreError::ComplexNotFound { .. }
        | CoreError::LigandNotFound(_)
        | CoreError::BatchNotFound(_)
        | CoreError::MdSessionNotFound(_) => StatusCode::NOT_FOUND,
        CoreError::BatchCancelled(_) | CoreError::RevisionConflict(_) => StatusCode::CONFLICT,
        CoreError::RequiresLiveWindow(_) => StatusCode::PRECONDITION_REQUIRED,
        CoreError::AccessDenied(_) => StatusCode::FORBIDDEN,
        CoreError::SessionLost(_) => StatusCode::GONE,
        CoreError::NoLigandAtoms(_)
        | CoreError::UnsupportedComputeDevice(_)
        | CoreError::ProjectIntegrityFailed(_) => {
            StatusCode::UNPROCESSABLE_ENTITY
        }
        CoreError::ExternalBinaryFailed { .. } => StatusCode::BAD_GATEWAY,
        CoreError::UnavailableKiteBinary(_) => StatusCode::SERVICE_UNAVAILABLE,
        CoreError::Io { .. } | CoreError::Parse { .. } | CoreError::Serialize(_) => {
            StatusCode::INTERNAL_SERVER_ERROR
        }
    };
    let error = err.to_structured_error();
    (status, Json(ErrorResponseBody { error })).into_response()
}

async fn handle_analyze_superpose(
    State(state): State<DaemonState>,
    Json(req): Json<SuperposeRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.superpose_complexes(&req)).await {
        Ok(Ok(res)) => Json::<SuperposeResult>(res).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponseBody {
                error: StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("Superpose worker join error: {err}"),
                    field: None,
                    detail: None,
                },
            }),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct PrepInspectRequest {
    id: String,
    #[serde(default)]
    prep: PrepConfig,
}

#[derive(Debug, Deserialize)]
struct AutoGridBoxRequest {
    id: String,
    #[serde(default = "default_padding_angstrom")]
    padding_angstrom: f32,
}

fn default_padding_angstrom() -> f32 {
    4.0
}

#[derive(Debug, Deserialize)]
struct InteractionsRequest {
    id: String,
    #[serde(default)]
    centered_ligand_coords: Option<Vec<f32>>,
    #[serde(default)]
    ligand_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SequenceRequest {
    id: String,
    #[serde(default)]
    ligand_id: Option<String>,
    #[serde(default)]
    centered_ligand_coords: Option<Vec<f32>>,
}

#[derive(Debug, Deserialize)]
struct RemoveLigandRequest {
    ligand_id: String,
}

#[derive(Debug, Serialize)]
struct RemoveLigandResponse {
    removed: bool,
}

#[derive(Debug, Serialize)]
struct ClearLigandsResponse {
    cleared: usize,
}

#[derive(Debug, Deserialize)]
struct BatchCancelRequest {
    #[serde(default)]
    batch_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct BatchCancelResponse {
    cancelled: bool,
}

fn internal_join_error(context: &str, join_err: tokio::task::JoinError) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorResponseBody {
            error: StructuredError {
                code: KiteErrorCode::InternalError,
                message: format!("{context}: {join_err}"),
                field: None,
                detail: None,
            },
        }),
    )
        .into_response()
}

async fn handle_upload_receptor(
    State(state): State<DaemonState>,
    Json(payload): Json<UploadReceptorRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.register_receptor(payload)).await {
        Ok(Ok(resp)) => Json::<UploadedReceptorResponse>(resp).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Receptor upload worker join error", join_err),
    }
}

async fn handle_upload_ligands(
    State(state): State<DaemonState>,
    Json(payload): Json<UploadLigandsRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.register_ligands(payload)).await {
        Ok(Ok(resp)) => Json::<UploadLigandsResponse>(resp).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Ligand upload worker join error", join_err),
    }
}

async fn handle_list_ligands(State(state): State<DaemonState>) -> Json<Vec<LigandLibraryItem>> {
    Json(state.core.list_ligands())
}

async fn handle_remove_ligand(
    State(state): State<DaemonState>,
    Json(payload): Json<RemoveLigandRequest>,
) -> Response {
    match state.core.remove_ligand(&payload.ligand_id) {
        Ok(removed) => Json(RemoveLigandResponse { removed }).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_clear_ligands(State(state): State<DaemonState>) -> Json<ClearLigandsResponse> {
    Json(ClearLigandsResponse {
        cleared: state.core.clear_ligands(),
    })
}

async fn handle_receptor_prep(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.core.inspect_receptor_prep(&id) {
        Ok(report) => Json::<ReceptorPrepReport>(report).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_receptor_prep_inspect(
    State(state): State<DaemonState>,
    Json(payload): Json<PrepInspectRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.inspect_receptor_prep_with_config(&payload.id, &payload.prep)
    })
    .await
    {
        Ok(Ok(report)) => Json::<ReceptorPrepReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Prep worker join error", join_err),
    }
}

async fn handle_dock_capabilities(State(state): State<DaemonState>) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.docking_capabilities()).await {
        Ok(caps) => Json::<DockingCapabilities>(caps).into_response(),
        Err(join_err) => internal_join_error("Docking capabilities worker join error", join_err),
    }
}

async fn handle_auto_grid_box(
    State(state): State<DaemonState>,
    Json(payload): Json<AutoGridBoxRequest>,
) -> Response {
    match state
        .core
        .auto_grid_box(&payload.id, payload.padding_angstrom)
    {
        Ok(grid_box) => Json::<GridBox>(grid_box).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_blind_grid_box(
    State(state): State<DaemonState>,
    Json(payload): Json<WholeReceptorBoxRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.whole_receptor_grid_box(&payload.id, payload.padding_angstrom.unwrap_or(4.0))
    })
    .await
    {
        Ok(Ok(grid_box)) => Json::<GridBox>(grid_box).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Blind grid box worker join error", join_err),
    }
}

async fn handle_apex_doctor(
    State(state): State<DaemonState>,
    Json(req): Json<ApexDoctorRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_doctor(req)).await {
        Ok(Ok(report)) => Json::<ApexDoctorReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex doctor worker join error", join_err),
    }
}

async fn handle_apex_calibrate(
    State(state): State<DaemonState>,
    Json(req): Json<ApexCalibrateRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_calibrate(req)).await {
        Ok(Ok(report)) => Json::<ApexCalibrationReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex calibrate worker join error", join_err),
    }
}

async fn handle_apex_score(
    State(state): State<DaemonState>,
    Json(req): Json<ApexScoreRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_score(req)).await {
        Ok(Ok(report)) => Json::<ApexScoreReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex score worker join error", join_err),
    }
}

async fn handle_apex_rescore(
    State(state): State<DaemonState>,
    Json(req): Json<ApexRescoreRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_rescore(req)).await {
        Ok(Ok(report)) => Json::<ApexRescoreReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex rescore worker join error", join_err),
    }
}

async fn handle_apex_score_batch(
    State(state): State<DaemonState>,
    Json(req): Json<UniversalScoreBatchRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_universal_score_batch(req)).await {
        Ok(Ok(report)) => Json::<UniversalScoreBatchReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Universal score-batch worker join error", join_err),
    }
}

async fn handle_apex_run_docker(
    State(state): State<DaemonState>,
    Json(req): Json<RunExternalDockerAffinityRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_external_docker_affinity(req)).await {
        Ok(Ok(report)) => Json::<RunExternalDockerAffinityReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("External docker affinity worker join error", join_err),
    }
}

async fn handle_apex_support(
    State(state): State<DaemonState>,
    Json(req): Json<ApexSupportRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_support(req)).await {
        Ok(Ok(report)) => Json::<ApexSupportReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex-support worker join error", join_err),
    }
}

async fn handle_affinity_validate(
    State(state): State<DaemonState>,
    Json(req): Json<AffinityValidationRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.evaluate_affinity_benchmark(req)).await {
        Ok(Ok(report)) => Json::<AffinityValidationReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Affinity benchmark validation worker join error", join_err),
    }
}

async fn handle_apex_type_raw(
    State(state): State<DaemonState>,
    Json(req): Json<ApexTypeRawRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_type_raw(req)).await {
        Ok(Ok(report)) => Json::<ApexTypeRawReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex type-raw worker join error", join_err),
    }
}

async fn handle_apex_verify_scores(
    State(state): State<DaemonState>,
    Json(req): Json<ApexVerifyScoresRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_apex_verify_scores(req)).await {
        Ok(Ok(report)) => Json::<ApexVerifyScoresReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex verify-scores worker join error", join_err),
    }
}

async fn handle_apex_cite(
    State(state): State<DaemonState>,
    Json(req): Json<ApexCiteRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.get_apex_citations(req)).await {
        Ok(Ok(resp)) => Json::<ApexCiteResponse>(resp).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex cite worker join error", join_err),
    }
}

async fn handle_apex_licenses(
    State(state): State<DaemonState>,
    Json(req): Json<ApexLicensesRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.get_apex_licenses(req)).await {
        Ok(Ok(resp)) => Json::<ApexLicensesResponse>(resp).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Apex licenses worker join error", join_err),
    }
}

async fn handle_interactions(
    State(state): State<DaemonState>,
    Json(payload): Json<InteractionsRequest>,
) -> Response {
    match state.core.analyze_ligand_interactions(
        &payload.id,
        payload.ligand_id.as_deref(),
        payload.centered_ligand_coords.as_deref(),
    ) {
        Ok(rows) => Json::<Vec<InteractionRow>>(rows).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_get_sequence(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.get_complex_sequence(&id, None, None)).await {
        Ok(Ok(report)) => Json::<ComplexSequenceReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Sequence extraction worker join error", join_err),
    }
}

async fn handle_post_sequence(
    State(state): State<DaemonState>,
    Json(payload): Json<SequenceRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.get_complex_sequence(
            &payload.id,
            payload.ligand_id.as_deref(),
            payload.centered_ligand_coords.as_deref(),
        )
    })
    .await
    {
        Ok(Ok(report)) => Json::<ComplexSequenceReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Sequence extraction worker join error", join_err),
    }
}

async fn handle_measure_geometry(
    State(state): State<DaemonState>,
    Json(req): Json<MeasureGeometryRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.measure_geometry(req)).await {
        Ok(Ok(result)) => Json::<MeasurementResult>(result).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Geometry measurement worker join error", join_err),
    }
}

async fn handle_get_diagram_2d(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.generate_interaction_diagram_2d(&id, None, None))
        .await
    {
        Ok(Ok(report)) => Json::<InteractionDiagram2dReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("2D diagram worker join error", join_err),
    }
}

async fn handle_post_diagram_2d(
    State(state): State<DaemonState>,
    Json(payload): Json<SequenceRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.generate_interaction_diagram_2d(
            &payload.id,
            payload.ligand_id.as_deref(),
            payload.centered_ligand_coords.as_deref(),
        )
    })
    .await
    {
        Ok(Ok(report)) => Json::<InteractionDiagram2dReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("2D diagram worker join error", join_err),
    }
}

async fn handle_surface_mesh(
    State(state): State<DaemonState>,
    Json(req): Json<MolecularSurfaceRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.compute_molecular_surface(&req, 1)).await {
        Ok(Ok((frame, _metrics))) => (
            StatusCode::OK,
            [(CONTENT_TYPE, "application/octet-stream")],
            Bytes::from(frame),
        )
            .into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Surface mesh worker join error", join_err),
    }
}

async fn handle_analyze_compare_poses(
    State(state): State<DaemonState>,
    Json(req): Json<PoseComparisonRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.compare_poses(req)).await {
        Ok(Ok(report)) => Json::<PoseComparisonReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Pose comparison worker join error", join_err),
    }
}

fn parse_md_align_query(raw_query: Option<&str>) -> MdAlignMode {
    match raw_query.and_then(|q| extract_query_param(q, "align")) {
        Some("backbone") | Some("Backbone") => MdAlignMode::Backbone,
        Some("none") | Some("None") => MdAlignMode::None,
        _ => MdAlignMode::Ca,
    }
}

fn parse_md_smooth_query(raw_query: Option<&str>) -> usize {
    raw_query
        .and_then(|q| extract_query_param(q, "smooth"))
        .and_then(|v| v.parse::<usize>().ok())
        .map(|w| w.min(15))
        .unwrap_or(0)
}

async fn handle_md_open(
    State(state): State<DaemonState>,
    Json(req): Json<MdOpenRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.open_md_session(req)).await {
        Ok(Ok(summary)) => Json::<MdSessionSummary>(summary).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD open worker join error", join_err),
    }
}

async fn handle_md_upload(
    State(state): State<DaemonState>,
    Json(req): Json<MdUploadRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.upload_md_session(req)).await {
        Ok(Ok(summary)) => Json::<MdSessionSummary>(summary).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD upload worker join error", join_err),
    }
}

async fn handle_md_list(State(state): State<DaemonState>) -> Json<Vec<MdSessionSummary>> {
    Json(state.core.list_md_sessions())
}

#[derive(Debug, Serialize)]
struct MdCloseResponse {
    closed: bool,
}

async fn handle_md_close(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    match state.core.close_md_session(&id) {
        Ok(closed) => Json(MdCloseResponse { closed }).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_md_topology(
    State(state): State<DaemonState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.get_md_topology_pdb(&id)).await {
        Ok(Ok(pdb)) => (
            StatusCode::OK,
            [(CONTENT_TYPE, "text/plain; charset=utf-8")],
            pdb,
        )
            .into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD topology worker join error", join_err),
    }
}

async fn handle_md_frame(
    State(state): State<DaemonState>,
    AxumPath((id, index)): AxumPath<(String, usize)>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let align_mode = parse_md_align_query(raw_q.as_deref());
    let smooth_window = parse_md_smooth_query(raw_q.as_deref());
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.read_md_frame_smoothed(&id, index, align_mode, smooth_window, 1)
    })
    .await
    {
        Ok(Ok(frame)) => (
            StatusCode::OK,
            [(CONTENT_TYPE, "application/octet-stream")],
            Bytes::from(frame),
        )
            .into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD frame worker join error", join_err),
    }
}

async fn handle_md_analyze(
    State(state): State<DaemonState>,
    Json(req): Json<MdAnalyzeRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.analyze_md_trajectory(req)).await {
        Ok(Ok(report)) => Json::<MdAnalysisReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD analyze worker join error", join_err),
    }
}

async fn handle_md_export(
    State(state): State<DaemonState>,
    AxumPath((id, kind_str)): AxumPath<(String, String)>,
) -> Response {
    let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
        "time_series" | "timeseries" => MdExportKind::TimeSeries,
        "rmsf" => MdExportKind::Rmsf,
        "contacts" | "hbonds" => MdExportKind::Contacts,
        other => {
            return core_error_response(CoreError::InvalidMdInput(format!(
                "unsupported MD export kind {other:?}; expected time_series, rmsf, or contacts"
            )));
        }
    };
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.export_md_csv(&id, kind)).await {
        Ok(Ok((filename, mime, bytes))) => {
            let disp = format!("attachment; filename=\"{filename}\"");
            (
                StatusCode::OK,
                [
                    (CONTENT_TYPE, mime.as_str()),
                    (CONTENT_DISPOSITION, disp.as_str()),
                ],
                Bytes::from(bytes),
            )
                .into_response()
        }
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD export worker join error", join_err),
    }
}

async fn handle_md_snapshot(
    State(state): State<DaemonState>,
    AxumPath((id, index)): AxumPath<(String, usize)>,
    RawQuery(raw_q): RawQuery,
) -> Response {
    let align_mode = parse_md_align_query(raw_q.as_deref());
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.snapshot_md_frame_to_complex(&id, index, align_mode)
    })
    .await
    {
        Ok(Ok(summary)) => Json::<ComplexSummary>(summary).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("MD snapshot worker join error", join_err),
    }
}

async fn handle_dock_run(
    State(state): State<DaemonState>,
    Json(spec): Json<DockingJobSpec>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_docking_job(spec)).await {
        Ok(Ok(result)) => Json::<DockingJobResult>(result).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Docking worker join error", join_err),
    }
}

async fn handle_batch_dock_run(
    State(state): State<DaemonState>,
    Json(spec): Json<BatchDockingSpec>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_batch_docking(spec, |_| {})).await {
        Ok(Ok(report)) => Json::<BatchDockingReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Batch docking worker join error", join_err),
    }
}

async fn handle_batch_dock_rescore(
    State(state): State<DaemonState>,
    Json(req): Json<BatchRescoreTopRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_batch_rescore_top(req, |_| {})).await {
        Ok(Ok(report)) => Json::<BatchDockingReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Batch rescore worker join error", join_err),
    }
}

async fn handle_batch_dock_cancel(
    State(state): State<DaemonState>,
    Json(payload): Json<BatchCancelRequest>,
) -> Json<BatchCancelResponse> {
    Json(BatchCancelResponse {
        cancelled: state.core.cancel_batch_docking(payload.batch_id.as_deref()),
    })
}

async fn handle_get_batch_report(
    State(state): State<DaemonState>,
    AxumPath(batch_id): AxumPath<String>,
) -> Response {
    match state.core.get_batch_report(&batch_id) {
        Ok(report) => Json::<BatchDockingReport>(report).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_export_batch(
    State(state): State<DaemonState>,
    AxumPath((batch_id, format_str)): AxumPath<(String, String)>,
) -> Response {
    let format = match format_str.trim().to_ascii_lowercase().as_str() {
        "csv" => BatchExportFormat::Csv,
        "affinity_csv" | "affinity-csv" => BatchExportFormat::AffinityCsv,
        "xlsx" => BatchExportFormat::Xlsx,
        other => {
            return core_error_response(CoreError::UnsupportedFormat(format!(
                "unsupported batch export format {other:?}; expected csv, affinity_csv, or xlsx"
            )));
        }
    };
    match state.core.export_batch_results(&batch_id, format) {
        Ok((filename, mime_type, bytes)) => {
            let safe_filename: String = filename
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                .collect();
            let disp = format!("attachment; filename=\"{safe_filename}\"");
            let mut resp = (StatusCode::OK, Bytes::from(bytes)).into_response();
            if let Ok(ct) = HeaderValue::from_str(&mime_type) {
                resp.headers_mut().insert(CONTENT_TYPE, ct);
            }
            if let Ok(cd) = HeaderValue::from_str(&disp) {
                resp.headers_mut().insert(CONTENT_DISPOSITION, cd);
            }
            resp
        }
        Err(err) => core_error_response(err),
    }
}

async fn handle_resolve_campaign(
    State(state): State<DaemonState>,
    Json(spec): Json<MultiProteinBatchSpec>,
) -> Response {
    match state.core.resolve_campaign(&spec) {
        Ok(plan) => Json::<ResolvedMatrixPlan>(plan).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_export_campaign_bundle(
    State(state): State<DaemonState>,
    Json(req): Json<kite_proto::CampaignBundleExportRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.export_multi_protein_bundle(&req)).await {
        Ok(Ok(report)) => Json(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(err) => core_error_response(CoreError::Io {
            path: "campaign_bundle".to_string(),
            source: std::io::Error::other(err.to_string()),
        }),
    }
}

async fn handle_write_campaign_bundle_artifact(
    State(state): State<DaemonState>,
    Json(req): Json<kite_proto::CampaignBundleArtifactWriteRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.write_bundle_visual_artifact(&req)).await {
        Ok(Ok(entry)) => Json(entry).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(err) => core_error_response(CoreError::Io {
            path: "campaign_bundle_artifact".to_string(),
            source: std::io::Error::other(err.to_string()),
        }),
    }
}

async fn handle_multi_protein_batch_run(
    State(state): State<DaemonState>,
    Json(spec): Json<MultiProteinBatchSpec>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.run_multi_protein_batch_docking(spec, |_| {}))
        .await
    {
        Ok(Ok(report)) => Json::<MultiProteinBatchReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => {
            internal_join_error("Multi-protein batch docking worker join error", join_err)
        }
    }
}

async fn handle_get_multi_protein_report(
    State(state): State<DaemonState>,
    AxumPath(matrix_id): AxumPath<String>,
) -> Response {
    match state.core.get_multi_protein_report(&matrix_id) {
        Ok(report) => Json::<MultiProteinBatchReport>(report).into_response(),
        Err(err) => core_error_response(err),
    }
}

async fn handle_export_multi_protein(
    State(state): State<DaemonState>,
    AxumPath((matrix_id, format_str)): AxumPath<(String, String)>,
) -> Response {
    let format = match format_str.trim().to_ascii_lowercase().as_str() {
        "csv" => BatchExportFormat::Csv,
        "xlsx" => BatchExportFormat::Xlsx,
        other => {
            return core_error_response(CoreError::UnsupportedFormat(format!(
                "unsupported multi-protein export format {other:?}; expected csv or xlsx"
            )));
        }
    };
    match state.core.export_multi_protein_results(&matrix_id, format) {
        Ok((filename, mime_type, bytes)) => {
            let safe_filename: String = filename
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                .collect();
            let disp = format!("attachment; filename=\"{safe_filename}\"");
            let mut resp = (StatusCode::OK, Bytes::from(bytes)).into_response();
            if let Ok(ct) = HeaderValue::from_str(&mime_type) {
                resp.headers_mut().insert(CONTENT_TYPE, ct);
            }
            if let Ok(cd) = HeaderValue::from_str(&disp) {
                resp.headers_mut().insert(CONTENT_DISPOSITION, cd);
            }
            resp
        }
        Err(err) => core_error_response(err),
    }
}

async fn handle_project_audit(State(state): State<DaemonState>) -> Json<ProjectAuditSnapshot> {
    Json(state.core.project_audit_snapshot())
}

async fn handle_project_save(
    State(state): State<DaemonState>,
    Json(req): Json<ProjectSaveRequest>,
) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.save_project(req)).await {
        Ok(Ok((bytes, summary))) => {
            let safe_stem = kite_studio_core::sanitize_artifact_stem(
                &summary.manifest.title,
                "kite_project",
                64,
            );
            let filename = format!("{safe_stem}.kiteproj");
            let disp = format!("attachment; filename=\"{filename}\"");
            let summary_json = serde_json::to_string(&summary).unwrap_or_else(|_| "{}".to_string());
            let mut resp = (StatusCode::OK, Bytes::from(bytes)).into_response();
            let headers = resp.headers_mut();
            headers.insert(
                CONTENT_TYPE,
                HeaderValue::from_static("application/vnd.kite-studio.project+zip"),
            );
            if let Ok(cd) = HeaderValue::from_str(&disp) {
                headers.insert(CONTENT_DISPOSITION, cd);
            }
            if let Ok(xf) = HeaderValue::from_str(&encode_uri_component_ascii(&filename)) {
                headers.insert("x-kite-filename", xf);
            }
            if let Ok(xs) = HeaderValue::from_str(&summary.archive_sha256) {
                headers.insert("x-kite-archive-sha256", xs);
            }
            if let Ok(xm) = HeaderValue::from_str(&encode_uri_component_ascii(&summary_json)) {
                headers.insert("x-kite-summary-json", xm);
            }
            resp
        }
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Project save worker join error", join_err),
    }
}

async fn handle_project_inspect(State(state): State<DaemonState>, body: Bytes) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || {
        core.inspect_project_with_policy(&body, None, &kite_studio_core::ExternalReferencePolicy::Deny)
    })
    .await
    {
        Ok(Ok(report)) => Json::<ProjectInspectReport>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Project inspect worker join error", join_err),
    }
}

async fn handle_project_load(State(state): State<DaemonState>, body: Bytes) -> Response {
    let core = Arc::clone(&state.core);
    match tokio::task::spawn_blocking(move || core.load_project(&body, None)).await {
        Ok(Ok(report)) => Json::<ProjectLoadResponse>(report).into_response(),
        Ok(Err(err)) => core_error_response(err),
        Err(join_err) => internal_join_error("Project load worker join error", join_err),
    }
}

async fn handle_bench_frame(
    State(state): State<DaemonState>,
    AxumPath(size): AxumPath<usize>,
) -> Response {
    if size > MAX_BENCH_BYTES {
        return (
            StatusCode::BAD_REQUEST,
            format!("Benchmark size {size} exceeds limit {MAX_BENCH_BYTES}"),
        )
            .into_response();
    }
    let frame = state.core.generate_bench_frame(size, 1);
    (
        StatusCode::OK,
        [(CONTENT_TYPE, "application/octet-stream")],
        Bytes::from(frame),
    )
        .into_response()
}

async fn handle_agent_ui_ws_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<DaemonState>,
) -> Response {
    ws.on_upgrade(move |socket| agent::handle_agent_ui_ws(socket, state))
}

async fn handle_ws_upgrade(ws: WebSocketUpgrade, State(state): State<DaemonState>) -> Response {
    ws.on_upgrade(move |socket| handle_ws_session(socket, state))
}

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum WsCommand {
    LoadComplex {
        id: String,
        #[serde(default = "default_request_id")]
        request_id: u64,
    },
    Bench {
        size: usize,
        #[serde(default = "default_request_id")]
        request_id: u64,
    },
    StreamPoses {
        id: String,
        #[serde(default = "default_run_id")]
        run_id: u32,
        #[serde(default = "default_pose_count")]
        count: u32,
        #[serde(default = "default_interval_ms")]
        interval_ms: u64,
    },
    BatchDock {
        spec: Box<BatchDockingSpec>,
    },
    MultiProteinBatchDock {
        spec: Box<MultiProteinBatchSpec>,
    },
    BatchCancel {
        #[serde(default)]
        batch_id: Option<String>,
    },
    Dock {
        spec: Box<DockingJobSpec>,
        #[serde(default = "default_request_id")]
        request_id: u64,
    },
}

#[derive(Debug, Serialize)]
struct WsErrorMessage {
    error: String,
}

fn default_request_id() -> u64 {
    1
}

fn default_run_id() -> u32 {
    1
}

fn default_pose_count() -> u32 {
    60
}

fn default_interval_ms() -> u64 {
    33
}

async fn send_ws_error(socket: &mut WebSocket, msg: impl Into<String>) -> bool {
    let payload = serde_json::to_string(&WsErrorMessage { error: msg.into() })
        .unwrap_or_else(|_| "{\"error\":\"serialization error\"}".to_string());
    socket.send(Message::Text(payload.into())).await.is_ok()
}

async fn handle_ws_session(mut socket: WebSocket, state: DaemonState) {
    while let Some(Ok(msg)) = socket.recv().await {
        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => break,
            Message::Ping(payload) => {
                if socket.send(Message::Pong(payload)).await.is_err() {
                    break;
                }
                continue;
            }
            Message::Pong(_) | Message::Binary(_) => continue,
        };

        let cmd: WsCommand = match serde_json::from_str(&text) {
            Ok(cmd) => cmd,
            Err(err) => {
                if !send_ws_error(&mut socket, format!("Invalid command JSON: {err}")).await {
                    break;
                }
                continue;
            }
        };

        match cmd {
            WsCommand::LoadComplex { id, request_id } => {
                match state.core.load_complex_frame(&id, request_id) {
                    Ok(frame) => {
                        if socket.send(Message::Binary(Bytes::from(frame))).await.is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        if !send_ws_error(&mut socket, err.to_string()).await {
                            break;
                        }
                    }
                }
            }
            WsCommand::Bench { size, request_id } => {
                if size > MAX_BENCH_BYTES {
                    if !send_ws_error(
                        &mut socket,
                        format!("Benchmark size {size} exceeds limit {MAX_BENCH_BYTES}"),
                    )
                    .await
                    {
                        break;
                    }
                    continue;
                }
                let frame = state.core.generate_bench_frame(size, request_id);
                if socket.send(Message::Binary(Bytes::from(frame))).await.is_err() {
                    break;
                }
            }
            WsCommand::StreamPoses {
                id,
                run_id,
                count,
                interval_ms,
            } => {
                if count > MAX_POSE_STREAM_COUNT {
                    if !send_ws_error(
                        &mut socket,
                        format!("Pose count {count} exceeds limit {MAX_POSE_STREAM_COUNT}"),
                    )
                    .await
                    {
                        break;
                    }
                    continue;
                }
                let frames = match state.core.generate_pose_frames(&id, run_id, count) {
                    Ok(frames) => frames,
                    Err(err) => {
                        if !send_ws_error(&mut socket, err.to_string()).await {
                            break;
                        }
                        continue;
                    }
                };

                let delay = Duration::from_millis(interval_ms.min(1000));
                let mut client_closed = false;
                for (idx, frame) in frames.into_iter().enumerate() {
                    if idx > 0 && !delay.is_zero() {
                        tokio::select! {
                            biased;
                            incoming = socket.recv() => {
                                match incoming {
                                    Some(Ok(Message::Close(_))) | None => {
                                        client_closed = true;
                                        break;
                                    }
                                    Some(Ok(Message::Ping(p))) => {
                                        if socket.send(Message::Pong(p)).await.is_err() {
                                            client_closed = true;
                                            break;
                                        }
                                    }
                                    Some(Err(_)) => {
                                        client_closed = true;
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                            _ = tokio::time::sleep(delay) => {}
                        }
                    }

                    if socket.send(Message::Binary(Bytes::from(frame))).await.is_err() {
                        client_closed = true;
                        break;
                    }
                }
                if client_closed {
                    break;
                }
            }
            WsCommand::BatchDock { spec } => {
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<BatchProgressEvent>();
                let core = Arc::clone(&state.core);
                let join = tokio::task::spawn_blocking(move || {
                    core.run_batch_docking(*spec, move |event| {
                        let _ = tx.send(event);
                    })
                });

                let mut client_closed = false;
                loop {
                    tokio::select! {
                        maybe_ev = rx.recv() => {
                            match maybe_ev {
                                Some(event) => {
                                    let msg = serde_json::json!({
                                        "type": "batch_progress",
                                        "event": event,
                                    });
                                    let payload = serde_json::to_string(&msg).unwrap_or_default();
                                    if socket.send(Message::Text(payload.into())).await.is_err() {
                                        client_closed = true;
                                        break;
                                    }
                                }
                                None => break,
                            }
                        }
                        incoming = socket.recv() => {
                            match incoming {
                                Some(Ok(Message::Close(_))) | None => {
                                    client_closed = true;
                                    break;
                                }
                                Some(Ok(Message::Ping(p))) => {
                                    if socket.send(Message::Pong(p)).await.is_err() {
                                        client_closed = true;
                                        break;
                                    }
                                }
                                Some(Ok(Message::Text(t))) => {
                                    if let Ok(WsCommand::BatchCancel { batch_id }) =
                                        serde_json::from_str::<WsCommand>(&t)
                                    {
                                        state.core.cancel_batch_docking(batch_id.as_deref());
                                    }
                                }
                                Some(Err(_)) => {
                                    client_closed = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }

                if client_closed {
                    break;
                }

                let final_json = match join.await {
                    Ok(Ok(report)) => serde_json::to_string(&serde_json::json!({
                        "type": "batch_complete",
                        "report": report,
                    }))
                    .ok(),
                    Ok(Err(err)) => serde_json::to_string(&ErrorResponseBody {
                        error: err.to_structured_error(),
                    })
                    .ok(),
                    Err(join_err) => serde_json::to_string(&ErrorResponseBody {
                        error: StructuredError {
                            code: KiteErrorCode::InternalError,
                            message: format!("Batch docking worker join error: {join_err}"),
                            field: None,
                            detail: None,
                        },
                    })
                    .ok(),
                };
                if let Some(payload) = final_json {
                    if socket.send(Message::Text(payload.into())).await.is_err() {
                        break;
                    }
                }
            }
            WsCommand::MultiProteinBatchDock { spec } => {
                let (tx, mut rx) =
                    tokio::sync::mpsc::unbounded_channel::<MultiProteinBatchProgressEvent>();
                let core = Arc::clone(&state.core);
                let join = tokio::task::spawn_blocking(move || {
                    core.run_multi_protein_batch_docking(*spec, move |event| {
                        let _ = tx.send(event);
                    })
                });

                let mut client_closed = false;
                loop {
                    tokio::select! {
                        maybe_ev = rx.recv() => {
                            match maybe_ev {
                                Some(event) => {
                                    let msg = serde_json::json!({
                                        "type": "multi_batch_progress",
                                        "event": event,
                                    });
                                    let payload = serde_json::to_string(&msg).unwrap_or_default();
                                    if socket.send(Message::Text(payload.into())).await.is_err() {
                                        client_closed = true;
                                        break;
                                    }
                                }
                                None => break,
                            }
                        }
                        incoming = socket.recv() => {
                            match incoming {
                                Some(Ok(Message::Close(_))) | None => {
                                    client_closed = true;
                                    break;
                                }
                                Some(Ok(Message::Ping(p))) => {
                                    if socket.send(Message::Pong(p)).await.is_err() {
                                        client_closed = true;
                                        break;
                                    }
                                }
                                Some(Ok(Message::Text(t))) => {
                                    if let Ok(WsCommand::BatchCancel { batch_id }) =
                                        serde_json::from_str::<WsCommand>(&t)
                                    {
                                        state.core.cancel_batch_docking(batch_id.as_deref());
                                    }
                                }
                                Some(Err(_)) => {
                                    client_closed = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }

                if client_closed {
                    break;
                }

                let final_json = match join.await {
                    Ok(Ok(report)) => serde_json::to_string(&serde_json::json!({
                        "type": "multi_batch_complete",
                        "report": report,
                    }))
                    .ok(),
                    Ok(Err(err)) => serde_json::to_string(&ErrorResponseBody {
                        error: err.to_structured_error(),
                    })
                    .ok(),
                    Err(join_err) => serde_json::to_string(&ErrorResponseBody {
                        error: StructuredError {
                            code: KiteErrorCode::InternalError,
                            message: format!(
                                "Multi-protein batch docking worker join error: {join_err}"
                            ),
                            field: None,
                            detail: None,
                        },
                    })
                    .ok(),
                };
                if let Some(payload) = final_json {
                    if socket.send(Message::Text(payload.into())).await.is_err() {
                        break;
                    }
                }
            }
            WsCommand::BatchCancel { batch_id } => {
                let cancelled = state.core.cancel_batch_docking(batch_id.as_deref());
                let payload = serde_json::to_string(&serde_json::json!({
                    "type": "batch_cancelled",
                    "cancelled": cancelled,
                }))
                .unwrap_or_default();
                if socket.send(Message::Text(payload.into())).await.is_err() {
                    break;
                }
            }
            WsCommand::Dock { spec, request_id } => {
                let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<DockingProgressEvent>();
                let core = Arc::clone(&state.core);
                let join = tokio::task::spawn_blocking(move || {
                    core.run_docking_job_with_progress(*spec, move |event| {
                        let _ = tx.send(event);
                    })
                });

                let mut client_closed = false;
                loop {
                    tokio::select! {
                        maybe_ev = rx.recv() => {
                            match maybe_ev {
                                Some(event) => {
                                    let msg = serde_json::json!({
                                        "type": "docking:progress",
                                        "request_id": request_id,
                                        "event": event,
                                    });
                                    let payload = serde_json::to_string(&msg).unwrap_or_default();
                                    if socket.send(Message::Text(payload.into())).await.is_err() {
                                        client_closed = true;
                                        break;
                                    }
                                }
                                None => break,
                            }
                        }
                        incoming = socket.recv() => {
                            match incoming {
                                Some(Ok(Message::Close(_))) | None => {
                                    client_closed = true;
                                    break;
                                }
                                Some(Ok(Message::Ping(p))) => {
                                    if socket.send(Message::Pong(p)).await.is_err() {
                                        client_closed = true;
                                        break;
                                    }
                                }
                                Some(Err(_)) => {
                                    client_closed = true;
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if client_closed {
                    break;
                }
                let final_json = match join.await {
                    Ok(Ok(result)) => serde_json::to_string(&serde_json::json!({
                        "type": "docking:complete",
                        "request_id": request_id,
                        "result": result,
                    }))
                    .ok(),
                    Ok(Err(err)) => serde_json::to_string(&serde_json::json!({
                        "type": "docking:error",
                        "request_id": request_id,
                        "error": err.to_structured_error(),
                    }))
                    .ok(),
                    Err(join_err) => serde_json::to_string(&serde_json::json!({
                        "type": "docking:error",
                        "request_id": request_id,
                        "error": StructuredError {
                            code: KiteErrorCode::InternalError,
                            message: format!("Docking worker join error: {join_err}"),
                            field: None,
                            detail: None,
                        },
                    }))
                    .ok(),
                };
                if let Some(payload) = final_json {
                    if socket.send(Message::Text(payload.into())).await.is_err() {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../../kite-studio-core/tests/common/mod.rs"]
mod mock_common;

#[cfg(test)]
mod tests {
    use super::*;
    use super::mock_common;
    use kite_proto::{decode_frame, FrameKind};
    use std::path::PathBuf;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    fn workspace_fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
    }

    async fn raw_http_get(
        addr: SocketAddr,
        path_and_query: &str,
        origin: Option<&str>,
    ) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr)
            .await
            .expect("should connect to daemon");
        let origin_line = origin
            .map(|o| format!("Origin: {o}\r\n"))
            .unwrap_or_default();
        let req = format!(
            "GET {path_and_query} HTTP/1.1\r\nHost: {addr}\r\n{origin_line}Connection: close\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .expect("write request");

        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.expect("read response");

        let split = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("valid HTTP response");
        let head = String::from_utf8_lossy(&buf[..split]).to_string();
        let body = buf[split + 4..].to_vec();

        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .expect("HTTP status code");

        (status, head, body)
    }

    #[test]
    fn origin_allowlist_checks_exact_local_and_tauri_origins() {
        assert!(is_allowed_origin("http://localhost"));
        assert!(is_allowed_origin("http://localhost:5173"));
        assert!(is_allowed_origin("http://127.0.0.1:1420"));
        assert!(is_allowed_origin("http://127.0.0.1"));
        assert!(is_allowed_origin("tauri://localhost"));
        assert!(is_allowed_origin("http://tauri.localhost"));

        assert!(!is_allowed_origin("https://evil.example"));
        assert!(!is_allowed_origin("http://localhost.evil.com"));
        assert!(!is_allowed_origin("http://127.0.0.1.evil.com:5173"));
        assert!(!is_allowed_origin("http://192.168.1.10:3000"));
        assert!(!is_allowed_origin("http://localhost:notaport"));
    }

    #[tokio::test]
    async fn enforces_token_and_origin_and_serves_binary_frames() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let daemon = bind_and_serve(core, 0)
            .await
            .expect("daemon should bind ephemeral localhost port");
        assert!(daemon.addr.ip().is_loopback());

        let addr = daemon.addr;
        let token = daemon.token.clone();

        // 1. Missing token -> 401
        let (status, _, _) = raw_http_get(addr, "/api/manifest", Some("http://localhost:5173")).await;
        assert_eq!(status, 401);

        // 2. Wrong token -> 401
        let (status, _, _) =
            raw_http_get(addr, "/api/manifest?token=wrong", Some("http://localhost:5173")).await;
        assert_eq!(status, 401);

        // 3. Valid token but disallowed Origin -> 403
        let (status, _, _) = raw_http_get(
            addr,
            &format!("/api/manifest?token={token}"),
            Some("https://evil.example"),
        )
        .await;
        assert_eq!(status, 403);

        // 4. Valid token + allowed Tauri Origin -> 200 JSON manifest
        let (status, head, body) = raw_http_get(
            addr,
            &format!("/api/manifest?token={token}"),
            Some("tauri://localhost"),
        )
        .await;
        assert_eq!(status, 200);
        assert!(head.contains("access-control-allow-origin: tauri://localhost"));
        let manifest: RuntimeManifest =
            serde_json::from_slice(&body).expect("manifest JSON should parse");
        assert_eq!(manifest.protocol_version, 1);
        assert!(manifest.zero_gpl);
        assert_eq!(manifest.fixtures_count, 3);

        // 5. Complexes list
        let (status, _, body) = raw_http_get(
            addr,
            &format!("/api/complexes?token={token}"),
            Some("http://tauri.localhost"),
        )
        .await;
        assert_eq!(status, 200);
        let complexes: Vec<ComplexSummary> =
            serde_json::from_slice(&body).expect("complexes JSON should parse");
        assert_eq!(complexes.len(), 3);

        // 6. Binary complex frame
        let (status, _, body) = raw_http_get(
            addr,
            &format!("/api/complex/2HYY?token={token}"),
            Some("http://127.0.0.1:5173"),
        )
        .await;
        assert_eq!(status, 200);
        let (header, _) = decode_frame(&body).expect("HTTP binary complex frame must decode");
        assert_eq!(header.kind, FrameKind::TopologyBytes);
        assert_eq!(header.element_count, 2073 + 37);

        // 7. Binary bench frame
        let (status, _, body) = raw_http_get(
            addr,
            &format!("/api/bench/65536?token={token}"),
            None,
        )
        .await;
        assert_eq!(status, 200);
        let (header, payload) = decode_frame(&body).expect("HTTP binary bench frame must decode");
        assert_eq!(header.kind, FrameKind::BenchBlob);
        assert_eq!(payload.len(), 65536);

        // 8. WebSocket endpoint rejects unauthorized token before upgrade
        let (status, _, _) = raw_http_get(addr, "/ws?token=bad", Some("http://localhost:5173")).await;
        assert_eq!(status, 401);

        // 6. GET /api/diagram-2d/2HYY
        let (status, _, body) = raw_http_request(
            addr,
            "GET",
            &format!("/api/diagram-2d/2HYY?token={token}"),
            Some("http://localhost:5173"),
            None,
        )
        .await;
        assert_eq!(status, 200);
        let diagram_2d: InteractionDiagram2dReport =
            serde_json::from_slice(&body).expect("2D diagram JSON");
        assert_eq!(diagram_2d.complex_id, "2HYY");
        assert_eq!(diagram_2d.ligand_res, "STI");
        assert_eq!(diagram_2d.ligand_atoms.len(), 37);
        assert!(!diagram_2d.residues.is_empty());

        daemon.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn websocket_streams_topology_bench_and_pose_frames() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let daemon = bind_and_serve(core, 0)
            .await
            .expect("daemon should bind ephemeral port");
        let addr = daemon.addr;
        let token = daemon.token.clone();

        let mut stream = TcpStream::connect(addr)
            .await
            .expect("connect for WS upgrade");

        let upgrade_req = format!(
            "GET /ws?token={token} HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Origin: http://localhost:5173\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(upgrade_req.as_bytes())
            .await
            .expect("send upgrade");

        // Read HTTP 101 response headers
        let mut resp_buf = Vec::new();
        let mut temp = [0u8; 1024];
        let header_end = loop {
            let n = stream.read(&mut temp).await.expect("read upgrade response");
            assert!(n > 0, "unexpected EOF waiting for WS 101");
            resp_buf.extend_from_slice(&temp[..n]);
            if let Some(pos) = resp_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head = String::from_utf8_lossy(&resp_buf[..header_end]);
        assert!(head.starts_with("HTTP/1.1 101"), "expected 101, got: {head}");

        let mut leftover = resp_buf[header_end..].to_vec();

        // Send masked client WS text frame helper (RFC 6455)
        async fn send_ws_text(stream: &mut TcpStream, text: &str) {
            let payload = text.as_bytes();
            let mask = [0x12u8, 0x34, 0x56, 0x78];
            let mut frame = Vec::new();
            frame.push(0x81); // FIN + Text
            if payload.len() < 126 {
                frame.push(0x80 | (payload.len() as u8));
            } else {
                frame.push(0x80 | 126);
                frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
            }
            frame.extend_from_slice(&mask);
            for (i, &b) in payload.iter().enumerate() {
                frame.push(b ^ mask[i % 4]);
            }
            stream.write_all(&frame).await.expect("write ws text");
        }

        // Read one server WS frame helper (RFC 6455)
        async fn read_ws_frame(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (u8, Vec<u8>) {
            async fn ensure_bytes(stream: &mut TcpStream, buf: &mut Vec<u8>, need: usize) {
                while buf.len() < need {
                    let mut tmp = [0u8; 8192];
                    let n = stream.read(&mut tmp).await.expect("read ws bytes");
                    assert!(n > 0, "unexpected WS EOF");
                    buf.extend_from_slice(&tmp[..n]);
                }
            }

            ensure_bytes(stream, buf, 2).await;
            let opcode = buf[0] & 0x0F;
            let len7 = buf[1] & 0x7F;
            let mut offset = 2usize;
            let payload_len = if len7 < 126 {
                len7 as usize
            } else if len7 == 126 {
                ensure_bytes(stream, buf, 4).await;
                offset = 4;
                u16::from_be_bytes([buf[2], buf[3]]) as usize
            } else {
                ensure_bytes(stream, buf, 10).await;
                offset = 10;
                u64::from_be_bytes(buf[2..10].try_into().unwrap()) as usize
            };

            ensure_bytes(stream, buf, offset + payload_len).await;
            let payload = buf[offset..offset + payload_len].to_vec();
            buf.drain(..offset + payload_len);
            (opcode, payload)
        }

        // 1. load_complex
        send_ws_text(
            &mut stream,
            r#"{"cmd":"load_complex","id":"3HTB","request_id":11}"#,
        )
        .await;
        let (op, bin) = read_ws_frame(&mut stream, &mut leftover).await;
        assert_eq!(op, 2); // Binary
        let (hdr, _) = decode_frame(&bin).expect("WS topology frame should decode");
        assert_eq!(hdr.kind, FrameKind::TopologyBytes);
        assert_eq!(hdr.request_id, 11);
        assert_eq!(hdr.element_count, 1310);

        // 2. bench
        send_ws_text(&mut stream, r#"{"cmd":"bench","size":4096,"request_id":22}"#).await;
        let (op, bin) = read_ws_frame(&mut stream, &mut leftover).await;
        assert_eq!(op, 2);
        let (hdr, payload) = decode_frame(&bin).expect("WS bench frame should decode");
        assert_eq!(hdr.kind, FrameKind::BenchBlob);
        assert_eq!(hdr.request_id, 22);
        assert_eq!(payload.len(), 4096);

        // 3. stream_poses (3 poses with interval_ms: 0 for fast test)
        send_ws_text(
            &mut stream,
            r#"{"cmd":"stream_poses","id":"2HYY","run_id":5,"count":3,"interval_ms":0}"#,
        )
        .await;
        for expected_pose in 1..=3 {
            let (op, bin) = read_ws_frame(&mut stream, &mut leftover).await;
            assert_eq!(op, 2);
            let (hdr, payload) = decode_frame(&bin).expect("WS pose frame should decode");
            assert_eq!(hdr.kind, FrameKind::PoseFrame);
            assert_eq!(hdr.element_count, 37);
            let pose = kite_proto::decode_pose_payload(payload).expect("pose payload");
            assert_eq!(pose.run_id, 5);
            assert_eq!(pose.pose_id, expected_pose);
        }

        drop(stream);
        // 6. GET /api/diagram-2d/2HYY
        let (status, _, body) = raw_http_request(
            addr,
            "GET",
            &format!("/api/diagram-2d/2HYY?token={token}"),
            Some("http://localhost:5173"),
            None,
        )
        .await;
        assert_eq!(status, 200);
        let diagram_2d: InteractionDiagram2dReport =
            serde_json::from_slice(&body).expect("2D diagram JSON");
        assert_eq!(diagram_2d.complex_id, "2HYY");
        assert_eq!(diagram_2d.ligand_res, "STI");
        assert_eq!(diagram_2d.ligand_atoms.len(), 37);
        assert!(!diagram_2d.residues.is_empty());

        daemon.shutdown().await.expect("clean shutdown");
    }

    async fn raw_http_request(
        addr: SocketAddr,
        method: &str,
        path_and_query: &str,
        origin: Option<&str>,
        json_body: Option<&str>,
    ) -> (u16, String, Vec<u8>) {
        let mut stream = TcpStream::connect(addr)
            .await
            .expect("should connect to daemon");
        let origin_line = origin
            .map(|o| format!("Origin: {o}\r\n"))
            .unwrap_or_default();
        let body_bytes = json_body.map(str::as_bytes).unwrap_or(&[]);
        let content_headers = if json_body.is_some() {
            format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body_bytes.len()
            )
        } else {
            String::new()
        };
        let req = format!(
            "{method} {path_and_query} HTTP/1.1\r\nHost: {addr}\r\n{origin_line}{content_headers}Connection: close\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .expect("write request headers");
        if !body_bytes.is_empty() {
            stream
                .write_all(body_bytes)
                .await
                .expect("write request body");
        }

        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.expect("read response");

        let split = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("valid HTTP response");
        let head = String::from_utf8_lossy(&buf[..split]).to_string();
        let body = buf[split + 4..].to_vec();

        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|code| code.parse::<u16>().ok())
            .expect("HTTP status code");

        (status, head, body)
    }

    #[tokio::test]
    async fn prep_grid_interactions_and_dock_endpoints_enforce_auth_and_round_trip() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let daemon = bind_and_serve(core, 0)
            .await
            .expect("daemon should bind ephemeral port");
        let addr = daemon.addr;
        let token = daemon.token.clone();

        // CORS OPTIONS preflight advertises POST
        let (status, head, _) = raw_http_request(
            addr,
            "OPTIONS",
            "/api/dock/run",
            Some("http://localhost:5173"),
            None,
        )
        .await;
        assert_eq!(status, 204);
        assert!(head.to_ascii_lowercase().contains("post"));

        // Unauthorized POST rejected with 401
        let (status, _, _) = raw_http_request(
            addr,
            "POST",
            "/api/grid-box/auto",
            Some("http://localhost:5173"),
            Some(r#"{"id":"2HYY","padding_angstrom":4.0}"#),
        )
        .await;
        assert_eq!(status, 401);

        // Evil origin POST rejected with 403
        let (status, _, _) = raw_http_request(
            addr,
            "POST",
            &format!("/api/grid-box/auto?token={token}"),
            Some("https://attacker.invalid"),
            Some(r#"{"id":"2HYY","padding_angstrom":4.0}"#),
        )
        .await;
        assert_eq!(status, 403);

        // 1. GET /api/prep/{id}
        for (id, expected_waters) in [("2HYY", 51usize), ("4DFR", 189usize), ("3HTB", 220usize)] {
            let (status, _, body) = raw_http_request(
                addr,
                "GET",
                &format!("/api/prep/{id}?token={token}"),
                Some("http://localhost:5173"),
                None,
            )
            .await;
            assert_eq!(status, 200);
            let prep: ReceptorPrepReport =
                serde_json::from_slice(&body).expect("prep report JSON");
            assert_eq!(prep.complex_id, id);
            assert_eq!(prep.water_count, expected_waters);
        }

        // 2. POST /api/grid-box/auto
        let (status, _, body) = raw_http_request(
            addr,
            "POST",
            &format!("/api/grid-box/auto?token={token}"),
            Some("http://localhost:5173"),
            Some(r#"{"id":"2HYY","padding_angstrom":4.0}"#),
        )
        .await;
        assert_eq!(status, 200);
        let grid_box: GridBox = serde_json::from_slice(&body).expect("grid box JSON");
        assert_eq!(grid_box.padding_angstrom, 4.0);
        assert!(grid_box.size.iter().all(|&s| s >= 12.0));

        // 3. POST /api/interactions (crystal pose)
        let (status, _, body) = raw_http_request(
            addr,
            "POST",
            &format!("/api/interactions?token={token}"),
            Some("http://localhost:5173"),
            Some(r#"{"id":"2HYY","centered_ligand_coords":null}"#),
        )
        .await;
        assert_eq!(status, 200);
        let interactions: Vec<InteractionRow> =
            serde_json::from_slice(&body).expect("interactions JSON");
        assert!(!interactions.is_empty());

        // 4. POST /api/dock/run
        let mock_bin = mock_common::get_or_compile_mock_kite();
        let mut spec = DockingJobSpec {
            complex_id: "2HYY".to_string(),
            grid_box,
            num_modes: 5,
            exhaustiveness: 8,
            seed: 42,
            ..Default::default()
        };
        spec.execution.kite_bin_path = Some(mock_bin.display().to_string());
        let spec_json = serde_json::to_string(&spec).expect("serialize spec");
        let (status, _, body) = raw_http_request(
            addr,
            "POST",
            &format!("/api/dock/run?token={token}"),
            Some("http://localhost:5173"),
            Some(&spec_json),
        )
        .await;
        assert_eq!(status, 200);
        let dock_res: DockingJobResult =
            serde_json::from_slice(&body).expect("docking result JSON");
        assert_eq!(dock_res.complex_id, "2HYY");
        assert_eq!(dock_res.engine_mode, "kite-apex:apex");
        assert_eq!(dock_res.poses.len(), 5);

        // 5. POST /api/interactions with Pose #2 coords_centered
        let pose2_req = serde_json::json!({
            "id": "2HYY",
            "centered_ligand_coords": dock_res.poses[1].coords_centered,
        })
        .to_string();
        let (status, _, body) = raw_http_request(
            addr,
            "POST",
            &format!("/api/interactions?token={token}"),
            Some("http://localhost:5173"),
            Some(&pose2_req),
        )
        .await;
        assert_eq!(status, 200);
        let pose2_interactions: Vec<InteractionRow> =
            serde_json::from_slice(&body).expect("pose 2 interactions JSON");
        let hb_count = pose2_interactions
            .iter()
            .filter(|r| r.kind == kite_proto::InteractionKind::HydrogenBond)
            .count();
        assert_eq!(hb_count, dock_res.poses[1].hbond_count);

        // 6. GET /api/diagram-2d/2HYY
        let (status, _, body) = raw_http_request(
            addr,
            "GET",
            &format!("/api/diagram-2d/2HYY?token={token}"),
            Some("http://localhost:5173"),
            None,
        )
        .await;
        assert_eq!(status, 200);
        let diagram_2d: InteractionDiagram2dReport =
            serde_json::from_slice(&body).expect("2D diagram JSON");
        assert_eq!(diagram_2d.complex_id, "2HYY");
        assert_eq!(diagram_2d.ligand_res, "STI");
        assert_eq!(diagram_2d.ligand_atoms.len(), 37);
        assert!(!diagram_2d.residues.is_empty());

        daemon.shutdown().await.expect("clean shutdown");
    }

    #[tokio::test]
    async fn static_assets_and_studio_handoff_round_trip() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let resolver: StaticAssetResolver = Arc::new(|path: &str| match path {
            "/" | "/index.html" => Some((
                b"<!doctype html><html><body>KITE Studio</body></html>".to_vec(),
                infer_mime_type("index.html", None),
            )),
            "/assets/app.js" => Some((
                b"console.log('kite');".to_vec(),
                infer_mime_type(path, Some("application/octet-stream")),
            )),
            "/weights/rt_hdr_alb_nrm.tza" => Some((
                vec![1u8, 2, 3, 4],
                infer_mime_type(path, None),
            )),
            _ => None,
        });

        let daemon = bind_and_serve_with_assets(core, 0, Some(resolver))
            .await
            .expect("daemon with static assets should bind");
        let addr = daemon.addr;
        let token = daemon.token.clone();

        // Static frontend GET routes succeed without token and preserve web MIME types
        let (status, head, body) = raw_http_get(addr, "/", None).await;
        assert_eq!(status, 200);
        assert!(head.to_ascii_lowercase().contains("content-type: text/html"));
        assert!(String::from_utf8_lossy(&body).contains("KITE Studio"));

        let (status, head, _) = raw_http_get(addr, "/assets/app.js", None).await;
        assert_eq!(status, 200);
        assert!(head.to_ascii_lowercase().contains("application/javascript"));

        let (status, head, body) =
            raw_http_get(addr, "/weights/rt_hdr_alb_nrm.tza", None).await;
        assert_eq!(status, 200);
        assert!(head.to_ascii_lowercase().contains("application/octet-stream"));
        assert_eq!(body, vec![1u8, 2, 3, 4]);

        // Traversal rejected even on static path
        let (status, _, _) = raw_http_get(addr, "/../../etc/passwd", None).await;
        assert_eq!(status, 400);

        // Protected API routes still require token + allowed Origin
        let (status, _, _) = raw_http_get(addr, "/api/manifest", Some("http://localhost")).await;
        assert_eq!(status, 401);
        let (status, _, _) = raw_http_get(addr, "/api/studio/handoff", None).await;
        assert_eq!(status, 401);
        let (status, _, _) = raw_http_get(
            addr,
            &format!("/?token={token}"),
            Some("https://evil.example"),
        )
        .await;
        assert_eq!(status, 403);

        // Handoff state round-trip via authenticated POST/GET
        let handoff_payload = serde_json::json!({
            "complexId": "2HYY",
            "presetId": "waxy-sss",
            "cameraSnapshot": { "position": [0, 0, 42], "target": [0, 0, 0], "up": [0, 1, 0], "fovDeg": 36 }
        });
        let (status, _, _) = raw_http_request(
            addr,
            "POST",
            &format!("/api/studio/handoff?token={token}"),
            Some(&daemon.base_url()),
            Some(&handoff_payload.to_string()),
        )
        .await;
        assert_eq!(status, 200);

        let (status, _, body) = raw_http_get(
            addr,
            &format!("/api/studio/handoff?token={token}"),
            Some(&daemon.base_url()),
        )
        .await;
        assert_eq!(status, 200);
        let roundtrip: serde_json::Value =
            serde_json::from_slice(&body).expect("handoff JSON should parse");
        assert_eq!(roundtrip["complexId"], "2HYY");
        assert_eq!(roundtrip["presetId"], "waxy-sss");

        let browser_url = daemon.browser_studio_url(Some("2HYY"), true);
        assert!(browser_url.contains("tab=studio"));
        assert!(browser_url.contains("handoff=1"));
        assert!(browser_url.contains("complex=2HYY"));
        assert!(browser_url.contains(&format!("token={token}")));

        // dir_asset_resolver rejects parent traversal cleanly
        let fixtures_resolver = dir_asset_resolver(workspace_fixtures_dir());
        assert!(fixtures_resolver("/2HYY.pdb").is_some());
        assert!(fixtures_resolver("/../Cargo.toml").is_none());

        daemon.shutdown().await.expect("clean shutdown");
    }
}
