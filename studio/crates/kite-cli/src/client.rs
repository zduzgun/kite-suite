//! Loopback HTTP/1.1 client, session discovery, and auto-spawned `daemon-headless` manager.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime};

use kite_proto::AgentSessionRecord;
use kite_studio_core::{agent_state_dir, sha256::sha256_hex};
use kite_studiod::agent::{
    headless_session_file_path, live_session_file_path, validate_allowed_read_path,
    MAX_AGENT_TEXT_FILE_BYTES,
};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionPreference {
    Auto,
    Live,
    Headless,
}

impl SessionPreference {
    pub fn from_str_opt(raw: Option<&str>) -> Result<Self, String> {
        match raw.unwrap_or("auto").trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "live" | "desktop" | "browser" => Ok(Self::Live),
            "headless" | "daemon" => Ok(Self::Headless),
            other => Err(format!(
                "invalid session mode '{other}' (expected auto, live, or headless)"
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ClientOptions {
    pub session_pref: SessionPreference,
    pub allow_roots: Vec<PathBuf>,
    pub fixtures_dir: Option<PathBuf>,
    pub artifact_dir: Option<PathBuf>,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            session_pref: SessionPreference::Auto,
            allow_roots: default_cli_roots(),
            fixtures_dir: None,
            artifact_dir: None,
        }
    }
}

pub fn default_cli_roots() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        if let Ok(c) = fs::canonicalize(cwd) {
            out.push(c);
        }
    }
    if let Ok(raw) = env::var("KITE_STUDIO_ALLOW_ROOTS") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for part in raw.split(sep) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                if let Ok(c) = fs::canonicalize(trimmed) {
                    if !out.contains(&c) {
                        out.push(c);
                    }
                }
            }
        }
    }
    out
}

pub fn resolve_fixtures_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        if dir.is_dir() {
            return dir.to_path_buf();
        }
    }
    if let Ok(raw) = env::var("KITE_FIXTURES_DIR") {
        let p = PathBuf::from(raw.trim());
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for rel in ["fixtures", "data/fixtures"] {
            let cand = cwd.join(rel);
            if cand.is_dir() {
                return cand;
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent().map(|p| p.to_path_buf());
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            for rel in ["data/fixtures", "fixtures", "resources/fixtures"] {
                let cand = dir.join(rel);
                if cand.is_dir() {
                    return cand;
                }
            }
            cur = dir.parent().map(|p| p.to_path_buf());
        }
    }
    let fallback = agent_state_dir().join("empty-fixtures");
    let _ = fs::create_dir_all(&fallback);
    fallback
}

#[derive(Debug, Clone)]
pub struct AgentConnection {
    pub record: AgentSessionRecord,
    pub host_port: String,
}

impl AgentConnection {
    pub fn from_record(record: AgentSessionRecord) -> Result<Self, String> {
        let host_port = parse_loopback_host_port(&record.base_url)?;
        Ok(Self { record, host_port })
    }

    pub async fn ping(&self) -> Result<Value, String> {
        let (status, body) = self
            .http_request("GET", "/api/agent/ping", None, Duration::from_secs(2))
            .await?;
        if status != 200 {
            return Err(format!("ping failed with HTTP {status}: {body}"));
        }
        serde_json::from_str(&body).map_err(|e| format!("invalid ping JSON: {e}"))
    }

    pub async fn call_tool(&self, tool: &str, arguments: Value) -> Result<(u16, Value), String> {
        let payload = serde_json::to_string(&json!({
            "tool": tool,
            "arguments": arguments,
        }))
        .map_err(|e| format!("serialize call body: {e}"))?;
        let (status, body) = self
            .http_request(
                "POST",
                "/api/agent/call",
                Some(payload.as_bytes()),
                Duration::from_secs(35),
            )
            .await?;
        let parsed: Value = serde_json::from_str(&body)
            .unwrap_or_else(|_| json!({ "raw": body }));
        Ok((status, parsed))
    }

    async fn http_request(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
        timeout: Duration,
    ) -> Result<(u16, String), String> {
        let stream = tokio::time::timeout(timeout, TcpStream::connect(&self.host_port))
            .await
            .map_err(|_| format!("timed out connecting to {}", self.host_port))?
            .map_err(|e| format!("failed connecting to {}: {e}", self.host_port))?;

        let mut req = format!(
            "{method} {path} HTTP/1.1\r\n\
             Host: {}\r\n\
             Authorization: Bearer {}\r\n\
             Connection: close\r\n",
            self.host_port, self.record.agent_token
        );
        if let Some(bytes) = body {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                bytes.len()
            ));
        } else {
            req.push_str("\r\n");
        }

        let (read_half, mut write_half) = stream.into_split();
        tokio::time::timeout(timeout, async {
            write_half.write_all(req.as_bytes()).await?;
            if let Some(bytes) = body {
                write_half.write_all(bytes).await?;
            }
            write_half.flush().await
        })
        .await
        .map_err(|_| "timed out writing HTTP request".to_string())?
        .map_err(|e| format!("HTTP write failed: {e}"))?;

        tokio::time::timeout(timeout, read_http_response(read_half))
            .await
            .map_err(|_| "timed out reading HTTP response".to_string())?
    }
}

fn parse_loopback_host_port(base_url: &str) -> Result<String, String> {
    let rest = base_url
        .trim()
        .strip_prefix("http://")
        .ok_or_else(|| format!("unsupported non-loopback base_url '{}'", base_url))?;
    let host_port = rest.split('/').next().unwrap_or("").trim();
    if !(host_port.starts_with("127.0.0.1:") || host_port.starts_with("localhost:")) {
        return Err(format!("refusing non-loopback host '{host_port}'"));
    }
    Ok(host_port.to_string())
}

async fn read_http_response(
    read_half: tokio::net::tcp::OwnedReadHalf,
) -> Result<(u16, String), String> {
    let mut reader = BufReader::new(read_half);
    let mut status_line = String::new();
    let n = reader
        .read_line(&mut status_line)
        .await
        .map_err(|e| format!("read HTTP status line: {e}"))?;
    if n == 0 {
        return Err("daemon closed HTTP connection without status line".to_string());
    }
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("malformed HTTP status line '{status_line}'"))?;

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let read_len = reader
            .read_line(&mut line)
            .await
            .map_err(|e| format!("read HTTP header: {e}"))?;
        if read_len == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            let lower = name.trim().to_ascii_lowercase();
            let vtrim = val.trim();
            if lower == "content-length" {
                content_length = vtrim.parse::<usize>().ok();
            } else if lower == "transfer-encoding" && vtrim.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }

    let body_bytes = if chunked {
        let mut out = Vec::new();
        loop {
            let mut size_line = String::new();
            let sz_n = reader
                .read_line(&mut size_line)
                .await
                .map_err(|e| format!("read chunk size: {e}"))?;
            if sz_n == 0 {
                break;
            }
            let hex_part = size_line.split(';').next().unwrap_or("").trim();
            let chunk_size = usize::from_str_radix(hex_part, 16)
                .map_err(|e| format!("invalid HTTP chunk size '{hex_part}': {e}"))?;
            if chunk_size == 0 {
                break;
            }
            let mut buf = vec![0u8; chunk_size];
            reader
                .read_exact(&mut buf)
                .await
                .map_err(|e| format!("read chunk body: {e}"))?;
            out.extend_from_slice(&buf);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf).await;
        }
        out
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .await
            .map_err(|e| format!("read HTTP body: {e}"))?;
        buf
    } else {
        let mut buf = Vec::new();
        reader
            .read_to_end(&mut buf)
            .await
            .map_err(|e| format!("read HTTP body EOF: {e}"))?;
        buf
    };

    Ok((status, String::from_utf8_lossy(&body_bytes).to_string()))
}

pub fn read_session_file(path: &Path) -> Option<AgentSessionRecord> {
    let bytes = fs::read(path).ok()?;
    serde_json::from_slice::<AgentSessionRecord>(&bytes).ok()
}

pub async fn probe_session_file(path: &Path) -> Option<AgentConnection> {
    let rec = read_session_file(path)?;
    let conn = AgentConnection::from_record(rec).ok()?;
    if conn.ping().await.is_ok() {
        Some(conn)
    } else {
        None
    }
}

pub async fn connect_or_spawn(opts: &ClientOptions) -> Result<AgentConnection, String> {
    if let (Ok(url), Ok(token)) = (env::var("KITE_STUDIO_URL"), env::var("KITE_STUDIO_TOKEN")) {
        let url_trim = url.trim().to_string();
        let tok_trim = token.trim().to_string();
        if !url_trim.is_empty() && !tok_trim.is_empty() {
            let conn = AgentConnection::from_record(AgentSessionRecord {
                pid: 0,
                started_at_ms: 0,
                mode: "env".to_string(),
                base_url: url_trim,
                agent_token: tok_trim,
                artifact_dir: String::new(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            })?;
            conn.ping().await?;
            return Ok(conn);
        }
    }

    let live_path = live_session_file_path();
    let headless_path = headless_session_file_path();

    match opts.session_pref {
        SessionPreference::Live => {
            probe_session_file(&live_path).await.ok_or_else(|| {
                "No active live KITE Studio window with AI Bridge enabled. Toggle 'AI Bridge: OFF' in the KITE Studio topbar or pass --session auto.".to_string()
            })
        }
        SessionPreference::Headless => {
            if let Some(conn) = probe_session_file(&headless_path).await {
                return Ok(conn);
            }
            spawn_headless_with_lock(opts).await
        }
        SessionPreference::Auto => {
            if let Some(conn) = probe_session_file(&live_path).await {
                return Ok(conn);
            }
            if let Some(conn) = probe_session_file(&headless_path).await {
                return Ok(conn);
            }
            spawn_headless_with_lock(opts).await
        }
    }
}

async fn spawn_headless_with_lock(opts: &ClientOptions) -> Result<AgentConnection, String> {
    let state_dir = agent_state_dir();
    fs::create_dir_all(&state_dir)
        .map_err(|e| format!("failed to create agent state dir: {e}"))?;
    let lock_path = state_dir.join("headless.lock");
    let headless_path = headless_session_file_path();

    let mut acquired = false;
    for _ in 0..80 {
        match OpenOptions::new().write(true).create_new(true).open(&lock_path) {
            Ok(mut f) => {
                let _ = writeln!(f, "{}", std::process::id());
                acquired = true;
                break;
            }
            Err(_) => {
                if let Some(conn) = probe_session_file(&headless_path).await {
                    return Ok(conn);
                }
                if let Ok(meta) = fs::metadata(&lock_path) {
                    if let Ok(modified) = meta.modified() {
                        if SystemTime::now()
                            .duration_since(modified)
                            .unwrap_or_default()
                            > Duration::from_secs(15)
                        {
                            let _ = fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
    if !acquired {
        if let Some(conn) = probe_session_file(&headless_path).await {
            return Ok(conn);
        }
        return Err("timed out acquiring headless.lock".to_string());
    }

    let res = spawn_headless_locked(opts, &headless_path).await;
    let _ = fs::remove_file(&lock_path);
    res
}

async fn spawn_headless_locked(
    opts: &ClientOptions,
    headless_path: &Path,
) -> Result<AgentConnection, String> {
    if let Some(conn) = probe_session_file(headless_path).await {
        return Ok(conn);
    }

    let exe = env::current_exe().map_err(|e| format!("cannot locate kite-cli binary: {e}"))?;
    let fixtures = resolve_fixtures_dir(opts.fixtures_dir.as_deref());
    let mut cmd = Command::new(exe);
    cmd.arg("daemon-headless").arg("--fixtures").arg(&fixtures);
    for root in &opts.allow_roots {
        cmd.arg("--allow-root").arg(root);
    }
    if let Some(art) = &opts.artifact_dir {
        cmd.arg("--artifact-dir").arg(art);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
    }

    let _child = cmd
        .spawn()
        .map_err(|e| format!("failed spawning kite-cli daemon-headless: {e}"))?;

    for _ in 0..80 {
        if let Some(conn) = probe_session_file(headless_path).await {
            return Ok(conn);
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    Err("daemon-headless did not become ready within 8s".to_string())
}

/// Validates and uploads local structure/ligand text files when explicitly requested (`--upload`)
/// or when a live desktop window refuses a path that sits within CLI-permitted `--allow-root` / cwd.
pub async fn call_with_optional_upload(
    conn: &AgentConnection,
    tool: &str,
    args: Value,
    allow_roots: &[PathBuf],
    force_upload: bool,
) -> Result<(u16, Value), String> {
    if !force_upload {
        let (status, reply) = conn.call_tool(tool, args.clone()).await?;
        let err_code = reply
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(|c| c.as_str());
        let is_access_denied = err_code.is_some_and(|c| c.eq_ignore_ascii_case("ACCESS_DENIED"))
            || (status == 403 && err_code.is_none());
        if !is_access_denied {
            return Ok((status, reply));
        }
        if let Some(uploaded_args) = try_convert_paths_to_uploads(tool, &args, allow_roots)? {
            return conn.call_tool(tool, uploaded_args).await;
        }
        return Ok((status, reply));
    }

    if let Some(uploaded_args) = try_convert_paths_to_uploads(tool, &args, allow_roots)? {
        conn.call_tool(tool, uploaded_args).await
    } else {
        conn.call_tool(tool, args).await
    }
}

fn try_convert_paths_to_uploads(
    tool: &str,
    args: &Value,
    allow_roots: &[PathBuf],
) -> Result<Option<Value>, String> {
    match tool {
        "kite_load_structure" => {
            let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
                return Ok(None);
            };
            let canon = validate_allowed_read_path(
                raw_path,
                &["pdb", "cif", "mmcif"],
                MAX_AGENT_TEXT_FILE_BYTES,
                allow_roots,
            )
            .map_err(|e| e.message)?;
            let bytes = fs::read(&canon).map_err(|e| format!("read receptor failed: {e}"))?;
            let content = String::from_utf8(bytes)
                .map_err(|_| "Structure file must be UTF-8 text.".to_string())?;
            let sha = sha256_hex(content.as_bytes());
            let filename = canon
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("receptor.pdb")
                .to_string();
            let mut next = args.clone();
            if let Some(obj) = next.as_object_mut() {
                obj.remove("path");
                obj.insert("filename".to_string(), Value::String(filename));
                obj.insert("content".to_string(), Value::String(content));
                obj.insert("sha256".to_string(), Value::String(sha));
            }
            Ok(Some(next))
        }
        "kite_add_ligands" => {
            let Some(paths) = args.get("paths").and_then(|v| v.as_array()) else {
                return Ok(None);
            };
            let mut files = Vec::new();
            for p in paths {
                let Some(raw_path) = p.as_str() else { continue };
                let canon = validate_allowed_read_path(
                    raw_path,
                    &["sdf", "mol2"],
                    MAX_AGENT_TEXT_FILE_BYTES,
                    allow_roots,
                )
                .map_err(|e| e.message)?;
                let bytes = fs::read(&canon).map_err(|e| format!("read ligand failed: {e}"))?;
                let content = String::from_utf8(bytes)
                    .map_err(|_| "Ligand file must be UTF-8 text.".to_string())?;
                let sha = sha256_hex(content.as_bytes());
                let filename = canon
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ligands.sdf")
                    .to_string();
                files.push(json!({
                    "filename": filename,
                    "content": content,
                    "sha256": sha,
                }));
            }
            if files.is_empty() {
                return Ok(None);
            }
            let mut next = args.clone();
            if let Some(obj) = next.as_object_mut() {
                obj.remove("paths");
                obj.insert("files".to_string(), Value::Array(files));
            }
            Ok(Some(next))
        }
        "kite_project_inspect" | "kite_project_load" => {
            let Some(raw_path) = args.get("path").and_then(|v| v.as_str()) else {
                return Ok(None);
            };
            let canon = validate_allowed_read_path(
                raw_path,
                &["kiteproj"],
                MAX_AGENT_TEXT_FILE_BYTES,
                allow_roots,
            )
            .map_err(|e| e.message)?;
            let bytes = fs::read(&canon).map_err(|e| format!("read .kiteproj failed: {e}"))?;
            let b64 = kite_studio_core::encode_base64_standard(&bytes);
            let mut next = args.clone();
            if let Some(obj) = next.as_object_mut() {
                obj.remove("path");
                obj.insert("content_base64".to_string(), Value::String(b64));
            }
            Ok(Some(next))
        }
        _ => Ok(None),
    }
}
