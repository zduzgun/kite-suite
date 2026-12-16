use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use kite_proto::{
    ApprovalStatus, KiteErrorCode, PendingApprovalSummary, StructuredError, UiRelayClientMsg,
    UiRelayServerMsg, WorkbenchUiState,
};
use kite_studio_core::StudioCore;
use kite_studiod::bind_and_serve;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), stamp));
        let _ = fs::create_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: StructuredError,
}

async fn http_req(
    addr: SocketAddr,
    method: &str,
    path_and_query: &str,
    bearer: Option<&str>,
    body: Option<&str>,
) -> (u16, Value, usize) {
    let mut stream = TcpStream::connect(addr).await.expect("connect to daemon");
    let auth_hdr = bearer
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let body_bytes = body.unwrap_or("").as_bytes();
    let content_hdr = if body.is_some() {
        format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body_bytes.len()
        )
    } else {
        String::new()
    };
    let req = format!(
        "{method} {path_and_query} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Origin: http://localhost:5173\r\n\
         {auth_hdr}\
         {content_hdr}\
         Connection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await.expect("write req");
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.expect("write body");
    }
    stream.flush().await.expect("flush req");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read resp");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response terminator");
    let head = String::from_utf8_lossy(&raw[..split]);
    let resp_body = &raw[split + 4..];
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("HTTP status");
    let parsed = serde_json::from_slice::<Value>(resp_body)
        .unwrap_or_else(|_| Value::String(String::from_utf8_lossy(resp_body).to_string()));
    (status, parsed, resp_body.len())
}

async fn send_ws_text(stream: &mut TcpStream, text: &str) {
    let payload = text.as_bytes();
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut frame = Vec::new();
    frame.push(0x81);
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
    stream.flush().await.expect("flush ws text");
}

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

#[tokio::test]
async fn agent_bridge_enforces_auth_security_bounds_compact_replies_and_live_ws_relay() {
    let art_guard = TempDirGuard::new("kite_agent_bridge_test");
    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0).await.expect("bind daemon");
    let addr: SocketAddr = daemon.base_url().strip_prefix("http://").unwrap().parse().unwrap();

    // 1. Disabled by default: even valid regular daemon token must NOT authorize /api/agent/*
    let (st_dis, _, _) = http_req(addr, "GET", "/api/agent/ping", Some(&daemon.token), None).await;
    assert_eq!(st_dis, 401);

    // 2. Enable AI bridge
    let rec = daemon.enable_agent_bridge("headless-daemon", Some(art_guard.0.clone()), &[]);
    let agent_tok = rec.agent_token.clone();

    // Query token on /api/agent/ping must still be rejected (header-only auth)
    let (st_qs, _, _) = http_req(
        addr,
        "GET",
        &format!("/api/agent/ping?token={agent_tok}"),
        None,
        None,
    )
    .await;
    assert_eq!(st_qs, 401);

    // Valid Bearer agent_token succeeds
    let (st_ok, ping_json, _) = http_req(addr, "GET", "/api/agent/ping", Some(&agent_tok), None).await;
    assert_eq!(st_ok, 200);
    assert_eq!(ping_json["ok"], true);
    assert_eq!(ping_json["ui_connected"], false);

    // Verify canonical 24 tools advertised (including kite_rescore, kite_batch_rescore, kite_affinity, kite_compare_poses, kite_project_*)
    let (st_tools, tools_json, _) = http_req(addr, "GET", "/api/agent/tools", Some(&agent_tok), None).await;
    assert_eq!(st_tools, 200);
    let tools = tools_json["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 24, "expected 24-tool catalog, got {}", tools.len());
    for expected_tool in [
        "kite_rescore",
        "kite_batch_rescore",
        "kite_affinity",
        "kite_compare_poses",
        "kite_project_save",
        "kite_project_inspect",
        "kite_project_load",
    ] {
        assert!(
            tools.iter().any(|t| t["name"].as_str() == Some(expected_tool)),
            "missing tool {expected_tool}"
        );
    }

    // 3. Security checks: binary/output overrides (top-level & nested) and traversal paths must be rejected (403 ACCESS_DENIED)
    let (st_forbid_bin, err_bin, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_dock",
            "arguments": {
                "complex_id": "2HYY",
                "kite_bin_path": "C:/Windows/System32/cmd.exe"
            }
        }).to_string()),
    )
    .await;
    assert_eq!(st_forbid_bin, 403);
    let env_bin: ErrorEnvelope = serde_json::from_value(err_bin).expect("error envelope");
    assert_eq!(env_bin.error.code, KiteErrorCode::AccessDenied);

    let (st_forbid_nested, err_nested, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_dock",
            "arguments": {
                "complex_id": "2HYY",
                "runtime": { "env_overrides": { "PATH": "C:/bad" } }
            }
        }).to_string()),
    )
    .await;
    assert_eq!(st_forbid_nested, 403);
    let env_nested: ErrorEnvelope = serde_json::from_value(err_nested).expect("nested error");
    assert_eq!(env_nested.error.code, KiteErrorCode::AccessDenied);

    let (st_forbid_path, err_path, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_load_structure",
            "arguments": {
                "path": "../../fixtures/2HYY.pdb"
            }
        }).to_string()),
    )
    .await;
    assert_eq!(st_forbid_path, 403);
    let env_path: ErrorEnvelope = serde_json::from_value(err_path).expect("error envelope");
    assert_eq!(env_path.error.code, KiteErrorCode::AccessDenied);

    // 4. Headless scientific workflow with compact <= 4096 B replies
    let calls: Vec<(&str, Value)> = vec![
        ("kite_status", json!({})),
        ("kite_load_structure", json!({ "fixture_id": "2HYY" })),
        ("kite_inspect_prep", json!({ "complex_id": "2HYY" })),
        ("kite_set_box", json!({ "complex_id": "2HYY", "mode": "auto", "padding_angstrom": 4.0 })),
        ("kite_interactions", json!({ "complex_id": "2HYY", "limit": 10 })),
        ("kite_analyze", json!({ "action": "sequence", "complex_id": "2HYY", "limit": 20 })),
        ("kite_surface", json!({ "complex_id": "2HYY", "mode": "ses", "resolution": 0.6, "smooth_passes": 1 })),
    ];
    for (tool, args) in calls {
        let (st, val, raw_len) = http_req(
            addr,
            "POST",
            "/api/agent/call",
            Some(&agent_tok),
            Some(&json!({ "tool": tool, "arguments": args }).to_string()),
        )
        .await;
        assert_eq!(st, 200, "tool {tool} failed: {val}");
        assert!(raw_len <= 4096, "tool {tool} reply exceeded 4096 bytes ({raw_len})");
    }

    // Colliding artifact names write safely without overwriting
    let (st_exp1, exp1, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_export", "arguments": { "kind": "box_json", "complex_id": "2HYY", "name": "../custom" } }).to_string()),
    )
    .await;
    assert_eq!(st_exp1, 200);
    let (st_exp2, exp2, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_export", "arguments": { "kind": "box_json", "complex_id": "2HYY", "name": "../custom" } }).to_string()),
    )
    .await;
    assert_eq!(st_exp2, 200);
    let p1 = PathBuf::from(exp1["artifact"]["path"].as_str().unwrap());
    let p2 = PathBuf::from(exp2["artifact"]["path"].as_str().unwrap());
    assert!(p1.starts_with(fs::canonicalize(&art_guard.0).unwrap()));
    assert!(p2.starts_with(fs::canonicalize(&art_guard.0).unwrap()));
    assert_ne!(p1, p2, "colliding artifact filenames must increment cleanly");

    // Live-only call when no window connected -> 428 REQUIRES_LIVE_WINDOW
    let (st_no_ui, err_no_ui, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_render", "arguments": { "backend": "studio_webgpu" } }).to_string()),
    )
    .await;
    assert_eq!(st_no_ui, 428);
    let env_no_ui: ErrorEnvelope = serde_json::from_value(err_no_ui).expect("error envelope");
    assert_eq!(env_no_ui.error.code, KiteErrorCode::RequiresLiveWindow);

    // 5. Security check (SEC-03): /api/agent/ui-ws MUST reject agent_token and require daemon UI token
    let ws_upgrade_http = format!(
        "GET /api/agent/ui-ws HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Origin: http://localhost:5173\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    {
        let mut forged_ws = TcpStream::connect(addr).await.expect("connect ui-ws forged");
        forged_ws.write_all(ws_upgrade_http.as_bytes()).await.unwrap();
        let mut fbuf = Vec::new();
        let mut ftmp = [0u8; 1024];
        loop {
            let n = forged_ws.read(&mut fbuf).await.unwrap_or(0);
            if fbuf.windows(4).any(|w| w == b"\r\n\r\n") || n == 0 {
                break;
            }
            let _ = &ftmp;
        }
        let forged_hello = UiRelayClientMsg::Hello {
            token: agent_tok.clone(),
            window_id: "main".to_string(),
            state: WorkbenchUiState::default(),
        };
        send_ws_text(&mut forged_ws, &serde_json::to_string(&forged_hello).unwrap()).await;
        let mut closed_ok = false;
        if let Ok(Ok(n)) = tokio::time::timeout(Duration::from_secs(2), forged_ws.read(&mut ftmp)).await {
            if n == 0 || (ftmp[0] & 0x0F) == 0x08 {
                closed_ok = true;
            }
        }
        assert!(closed_ok, "ui-ws must close socket when Hello uses agent_token");
    }

    // Connect mock live UI over /api/agent/ui-ws using daemon UI token
    let mut ws_stream = TcpStream::connect(addr).await.expect("connect ui-ws");
    ws_stream.write_all(ws_upgrade_http.as_bytes()).await.unwrap();
    let mut ws_buf = Vec::new();
    let mut tmp = [0u8; 1024];
    let hdr_end = loop {
        let n = ws_stream.read(&mut tmp).await.unwrap();
        assert!(n > 0);
        ws_buf.extend_from_slice(&tmp[..n]);
        if let Some(p) = ws_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p + 4;
        }
    };
    let head_str = String::from_utf8_lossy(&ws_buf[..hdr_end]);
    assert!(head_str.starts_with("HTTP/1.1 101"), "unexpected ws upgrade: {head_str}");
    let mut leftover = ws_buf[hdr_end..].to_vec();

    let hello = UiRelayClientMsg::Hello {
        token: daemon.token.clone(),
        window_id: "main".to_string(),
        state: WorkbenchUiState {
            window_id: "main".to_string(),
            ui_revision: 3,
            active_tab: "docking".to_string(),
            active_complex: Some("2HYY".to_string()),
            ..Default::default()
        },
    };
    send_ws_text(&mut ws_stream, &serde_json::to_string(&hello).unwrap()).await;
    let (op, welcome_bytes) = read_ws_frame(&mut ws_stream, &mut leftover).await;
    assert_eq!(op, 1);
    let welcome: UiRelayServerMsg = serde_json::from_slice(&welcome_bytes).expect("welcome JSON");
    assert!(matches!(welcome, UiRelayServerMsg::Welcome { ui_revision: 3, .. }));

    let (st_ui, ui_state_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_ui_state", "arguments": {} }).to_string()),
    )
    .await;
    assert_eq!(st_ui, 200);
    assert_eq!(ui_state_json["ui_connected"], true);
    assert_eq!(ui_state_json["ui_revision"], 3);

    // Spawn mock live UI responder for apply_view & render_figure
    let ws_task = tokio::spawn(async move {
        let mut rev = 3u64;
        for _ in 0..3 {
            let Ok((_, frame_bytes)) =
                tokio::time::timeout(Duration::from_secs(5), read_ws_frame(&mut ws_stream, &mut leftover)).await
            else {
                break;
            };
            let Ok(UiRelayServerMsg::Command { request_id, action, payload }) =
                serde_json::from_slice::<UiRelayServerMsg>(&frame_bytes)
            else {
                continue;
            };
            let ack = match action.as_str() {
                "apply_view" => {
                    if let Some(exp) = payload.get("expected_revision").and_then(|v| v.as_u64()) {
                        if exp != rev {
                            UiRelayClientMsg::Ack {
                                request_id,
                                ok: false,
                                ui_revision: rev,
                                data: None,
                                error: Some(StructuredError {
                                    code: KiteErrorCode::RevisionConflict,
                                    message: "stale revision".to_string(),
                                    field: Some("expected_revision".to_string()),
                                    detail: None,
                                }),
                                state: None,
                            }
                        } else {
                            rev += 1;
                            let target_tab = payload
                                .get("tab")
                                .and_then(|v| v.as_str())
                                .unwrap_or("analyze")
                                .to_string();
                            UiRelayClientMsg::Ack {
                                request_id,
                                ok: true,
                                ui_revision: rev,
                                data: Some(json!({ "active_tab": target_tab })),
                                error: None,
                                state: Some(Box::new(WorkbenchUiState {
                                    window_id: "main".to_string(),
                                    ui_revision: rev,
                                    active_tab: target_tab,
                                    active_complex: Some("2HYY".to_string()),
                                    ..Default::default()
                                })),
                            }
                        }
                    } else {
                        rev += 1;
                        UiRelayClientMsg::Ack {
                            request_id,
                            ok: true,
                            ui_revision: rev,
                            data: Some(json!({ "ok": true })),
                            error: None,
                            state: None,
                        }
                    }
                }
                "render_figure" => UiRelayClientMsg::Ack {
                    request_id,
                    ok: true,
                    ui_revision: rev,
                    data: Some(json!({
                        // Minimal 1x1 transparent PNG
                        "png_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                        "width": 1440,
                        "height": 1080,
                    })),
                    error: None,
                    state: None,
                },
                _ => UiRelayClientMsg::Ack {
                    request_id,
                    ok: true,
                    ui_revision: rev,
                    data: Some(json!({})),
                    error: None,
                    state: None,
                },
            };
            send_ws_text(&mut ws_stream, &serde_json::to_string(&ack).unwrap()).await;
        }
    });

    // Stale expected_revision -> 409 REVISION_CONFLICT
    let (st_conflict, conflict_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_view", "arguments": { "expected_revision": 999, "tab": "analyze" } }).to_string()),
    )
    .await;
    assert_eq!(st_conflict, 409);
    let env_conf: ErrorEnvelope = serde_json::from_value(conflict_json).expect("conflict error");
    assert_eq!(env_conf.error.code, KiteErrorCode::RevisionConflict);

    // Matching expected_revision -> 200 OK + Ack.state updates broker snapshot atomically
    let (st_view_ok, view_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_view", "arguments": { "expected_revision": 3, "tab": "analyze" } }).to_string()),
    )
    .await;
    assert_eq!(st_view_ok, 200);
    assert_eq!(view_json["ui_revision"], 4);

    let (st_ui_after, ui_after_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_ui_state", "arguments": {} }).to_string()),
    )
    .await;
    assert_eq!(st_ui_after, 200);
    assert_eq!(ui_after_json["active_tab"], "analyze");
    assert_eq!(ui_after_json["ui_revision"], 4);

    // Live render writes PNG artifact under artifact_dir
    let (st_ren, ren_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_render", "arguments": { "backend": "studio_webgpu", "name": "live_shot" } }).to_string()),
    )
    .await;
    assert_eq!(st_ren, 200);
    let png_path = PathBuf::from(ren_json["artifact"]["path"].as_str().unwrap());
    let png_bytes = fs::read(&png_path).expect("read rendered png");
    assert!(png_bytes.starts_with(b"\x89PNG"));

    // Comparative Pose & IFP Explorer works via MCP tool
    let (st_cmp, cmp_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_compare_poses",
            "arguments": {
                "complex_id": "2HYY",
                "candidates": [{ "is_crystal": true }]
            }
        }).to_string()),
    )
    .await;
    assert_eq!(st_cmp, 200);
    assert_eq!(cmp_json["cutoff_schema"], "kite-ifp-v2");
    assert_eq!(cmp_json["candidates"][0]["is_crystal"], true);

    // .kiteproj save -> inspect -> load end-to-end via MCP tools
    let (st_psave, psave_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_save",
            "arguments": {
                "title": "Agent Bridge .kiteproj Roundtrip",
                "notes": "Saved from integration test",
                "md_policy": "auto_threshold",
                "name": "agent_bundle"
            }
        }).to_string()),
    )
    .await;
    assert_eq!(st_psave, 200);
    let proj_path = psave_json["artifact"]["path"].as_str().expect("artifact path");
    assert!(proj_path.ends_with(".kiteproj"));

    let (st_pinspect, pinspect_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_inspect",
            "arguments": { "path": proj_path }
        }).to_string()),
    )
    .await;
    assert_eq!(st_pinspect, 200);
    assert_eq!(pinspect_json["integrity"]["verified"], true);

    // Tampered .kiteproj archive must be rejected before mutating state
    let mut tampered_bytes = fs::read(proj_path).expect("read proj bundle");
    let mid = tampered_bytes.len() / 2;
    tampered_bytes[mid] ^= 0x5A;
    let tampered_b64 = kite_studio_core::encode_base64_standard(&tampered_bytes);
    let (st_ptamper, tamper_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_load",
            "arguments": { "content_base64": tampered_b64 }
        }).to_string()),
    )
    .await;
    assert!(
        matches!(st_ptamper, 400 | 422),
        "expected 400 or 422 for tampered bundle, got {st_ptamper}: {tamper_json}"
    );
    let tamper_code = tamper_json["error"]["code"].as_str().unwrap_or("");
    assert!(
        tamper_code == "PROJECT_INTEGRITY_FAILED" || tamper_code == "INVALID_PROJECT_ARCHIVE",
        "unexpected error code for tampered bundle: {tamper_json}"
    );

    let (st_pload, pload_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_load",
            "arguments": { "path": proj_path }
        }).to_string()),
    )
    .await;
    assert_eq!(st_pload, 200);
    assert_eq!(pload_json["loaded"], true);
    assert_eq!(pload_json["integrity"]["verified"], true);

    let _ = ws_task.await;
    daemon.shutdown().await.expect("shutdown daemon");
}

async fn connect_ui_ws_with_token(
    addr: SocketAddr,
    token: &str,
    window_id: &str,
    rev: u64,
    active_tab: &str,
) -> (TcpStream, Vec<u8>) {
    let mut ws = TcpStream::connect(addr).await.expect("connect ui-ws");
    let upgrade_req = format!(
        "GET /api/agent/ui-ws HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Origin: http://localhost:5173\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(upgrade_req.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    let mut tmp = [0u8; 1024];
    let hdr_end = loop {
        let n = ws.read(&mut tmp).await.unwrap();
        assert!(n > 0);
        buf.extend_from_slice(&tmp[..n]);
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..hdr_end]);
    assert!(head.starts_with("HTTP/1.1 101"), "unexpected ws upgrade: {head}");
    let mut leftover = buf[hdr_end..].to_vec();
    let hello = UiRelayClientMsg::Hello {
        token: token.to_string(),
        window_id: window_id.to_string(),
        state: WorkbenchUiState {
            window_id: window_id.to_string(),
            ui_revision: rev,
            active_tab: active_tab.to_string(),
            active_complex: Some("2HYY".to_string()),
            ..Default::default()
        },
    };
    send_ws_text(&mut ws, &serde_json::to_string(&hello).unwrap()).await;
    let (op, welcome_bytes) = read_ws_frame(&mut ws, &mut leftover).await;
    assert_eq!(op, 1);
    let welcome: UiRelayServerMsg = serde_json::from_slice(&welcome_bytes).expect("welcome JSON");
    assert!(matches!(welcome, UiRelayServerMsg::Welcome { .. }));
    (ws, leftover)
}

#[tokio::test]
async fn interactive_policy_enforces_single_use_bound_approvals_and_ui_epoch() {
    let art_guard = TempDirGuard::new("kite_live_policy_test");
    let extra_root = TempDirGuard::new("kite_session_extra_root");
    let sdf_path = art_guard.0.join("sample_pose.sdf");
    fs::write(
        &sdf_path,
        "pose1\n  KITE    3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n",
    )
    .expect("write sample sdf");

    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0).await.expect("bind daemon");
    let addr: SocketAddr = daemon.base_url().strip_prefix("http://").unwrap().parse().unwrap();

    // Enable live-desktop mode (InteractiveRequired policy + extra session root)
    let rec = daemon.enable_agent_bridge(
        "live-desktop",
        Some(art_guard.0.clone()),
        std::slice::from_ref(&extra_root.0),
    );
    let agent_tok = rec.agent_token.clone();
    assert!(daemon
        .agent_broker
        .allowed_roots()
        .contains(&fs::canonicalize(&extra_root.0).unwrap()));

    // Immediate tools succeed cleanly without approval
    let (st_save, save_json, len_save) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_project_save", "arguments": { "title": "Policy Gate Demo" } }).to_string()),
    )
    .await;
    assert_eq!(st_save, 200);
    assert!(len_save <= 4096);
    let proj_path = save_json["artifact"]["path"].as_str().unwrap().to_string();

    let (st_insp, _, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_project_inspect", "arguments": { "path": &proj_path } }).to_string()),
    )
    .await;
    assert_eq!(st_insp, 200);

    // Policy-gated tools MUST return 409 APPROVAL_REQUIRED in live-desktop mode
    for (tool, args) in [
        ("kite_dock", json!({ "complex_id": "2HYY", "batch": true })),
        ("kite_dock", json!({ "complex_id": "2HYY", "profile": "apex+" })),
        ("kite_rescore", json!({ "complex_id": "2HYY", "run_id": 1 })),
        ("kite_batch_rescore", json!({ "batch_id": "batch_1" })),
        ("kite_affinity", json!({ "action": "score_batch", "complex_id": "2HYY", "poses_paths": [sdf_path.to_string_lossy()] })),
        ("kite_affinity", json!({ "action": "apex_support", "complex_id": "2HYY" })),
        ("kite_affinity", json!({ "action": "run_docker", "complex_id": "2HYY", "driver": "vina" })),
    ] {
        let (st, body, wire_len) = http_req(
            addr,
            "POST",
            "/api/agent/call",
            Some(&agent_tok),
            Some(&json!({ "tool": tool, "arguments": args }).to_string()),
        )
        .await;
        assert_eq!(st, 409, "expected 409 for {tool}: {body}");
        assert!(wire_len <= 4096);
        let env: ErrorEnvelope = serde_json::from_value(body).expect("error envelope");
        assert_eq!(env.error.code, KiteErrorCode::ApprovalRequired);
    }

    // Request kite_project_load -> extract approval_id
    let (st_req, req_body, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_project_load", "arguments": { "path": &proj_path } }).to_string()),
    )
    .await;
    assert_eq!(st_req, 409);
    let env_req: ErrorEnvelope = serde_json::from_value(req_body).unwrap();
    assert_eq!(env_req.error.code, KiteErrorCode::ApprovalRequired);
    let summary: PendingApprovalSummary =
        serde_json::from_str(env_req.error.detail.as_deref().unwrap()).unwrap();
    let appr_id = summary.approval_id.clone();

    // Retry with _approval_id BEFORE trusted UI resolves -> still 409 APPROVAL_REQUIRED
    let (st_early, _, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_load",
            "arguments": { "path": &proj_path, "_approval_id": &appr_id }
        }).to_string()),
    )
    .await;
    assert_eq!(st_early, 409);

    // Trusted desktop UI approves
    let resolved = daemon
        .agent_broker
        .resolve_approval_from_ui(&appr_id, true)
        .expect("resolve approval");
    assert_eq!(resolved.status, ApprovalStatus::Approved);

    // Argument tampering with same _approval_id MUST fail with 403 POLICY_DENIED and leave approval unconsumed
    let second_proj = art_guard.0.join("other.kiteproj");
    fs::copy(&proj_path, &second_proj).unwrap();
    let (st_tamper, tamper_body, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_load",
            "arguments": { "path": second_proj.to_string_lossy(), "_approval_id": &appr_id }
        }).to_string()),
    )
    .await;
    assert_eq!(st_tamper, 403, "expected 403 POLICY_DENIED: {tamper_body}");
    let env_tamper: ErrorEnvelope = serde_json::from_value(tamper_body).unwrap();
    assert_eq!(env_tamper.error.code, KiteErrorCode::PolicyDenied);

    // Exact approved arguments succeed (200 OK)
    let (st_load, load_body, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_load",
            "arguments": { "path": &proj_path, "_approval_id": &appr_id }
        }).to_string()),
    )
    .await;
    assert_eq!(st_load, 200, "approved load failed: {load_body}");
    assert_eq!(load_body["loaded"], true);

    // Replay of same single-use _approval_id MUST be rejected with 403 APPROVAL_DENIED
    let (st_replay, replay_body, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_project_load",
            "arguments": { "path": &proj_path, "_approval_id": &appr_id }
        }).to_string()),
    )
    .await;
    assert_eq!(st_replay, 403);
    let env_replay: ErrorEnvelope = serde_json::from_value(replay_body).unwrap();
    assert_eq!(env_replay.error.code, KiteErrorCode::ApprovalDenied);

    // Denial path check
    let pending_all = daemon.agent_broker.list_pending_approvals();
    let dock_appr = pending_all
        .iter()
        .find(|p| p.tool == "kite_dock" && p.category == "gpu_affinity")
        .expect("pending apex+ dock approval")
        .approval_id
        .clone();
    daemon
        .agent_broker
        .resolve_approval_from_ui(&dock_appr, false)
        .expect("deny approval");
    let (st_denied, denied_body, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({
            "tool": "kite_dock",
            "arguments": { "complex_id": "2HYY", "profile": "apex+", "_approval_id": &dock_appr }
        }).to_string()),
    )
    .await;
    assert_eq!(st_denied, 403);
    let env_denied: ErrorEnvelope = serde_json::from_value(denied_body).unwrap();
    assert_eq!(env_denied.error.code, KiteErrorCode::ApprovalDenied);

    // UiRelayBroker connection_epoch guard: closing WS #1 after WS #2 replaces it must NOT clear WS #2
    let (ws1, _) = connect_ui_ws_with_token(addr, &daemon.token, "main", 10, "docking").await;
    let (_ws2, _) = connect_ui_ws_with_token(addr, &daemon.token, "main", 11, "studio").await;
    drop(ws1);
    tokio::time::sleep(Duration::from_millis(80)).await;
    let (st_epoch, epoch_json, _) = http_req(
        addr,
        "POST",
        "/api/agent/call",
        Some(&agent_tok),
        Some(&json!({ "tool": "kite_ui_state", "arguments": {} }).to_string()),
    )
    .await;
    assert_eq!(st_epoch, 200);
    assert_eq!(epoch_json["ui_connected"], true);
    assert_eq!(epoch_json["ui_revision"], 11);
    assert_eq!(epoch_json["active_tab"], "studio");

    // Disable bridge -> revokes token, resets session extra_roots, cancels pending approvals
    daemon.disable_agent_bridge();
    assert!(!daemon
        .agent_broker
        .allowed_roots()
        .contains(&fs::canonicalize(&extra_root.0).unwrap()));
    assert!(daemon.agent_broker.list_pending_approvals().is_empty());
    let (st_after_dis, _, _) =
        http_req(addr, "GET", "/api/agent/ping", Some(&agent_tok), None).await;
    assert_eq!(st_after_dis, 401);

    daemon.shutdown().await.expect("shutdown daemon");
}
