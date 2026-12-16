//! Zero-dependency-bloat HTTP/HTTPS JSON client with strict anti-SSRF validation and redirect prohibition.
//!
//! - Uses Tokio TCP + strict HTTP/1.1 framing for loopback (`127.0.0.1` / `localhost` / `[::1]`) endpoints.
//! - Uses native Windows WinHTTP (`winhttp.dll` FFI, `WINHTTP_DISABLE_REDIRECTS`) on Windows for `https://`.
//! - Uses `curl --config -` (`--max-redirs 0 --proto =https`, headers passed via stdin) on Unix for `https://`.

use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv6Addr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use kite_proto::{KiteErrorCode, StructuredError};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::Notify;

/// Hard cap on LLM API JSON response payloads (4 MiB).
pub const MAX_HTTP_RESPONSE_BYTES: usize = 4 * 1024 * 1024;

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedEndpointUrl {
    pub scheme: String,
    pub host: String,
    pub host_header: String,
    pub port: u16,
    pub path_and_query: String,
    pub origin_key: String,
    pub is_loopback: bool,
}

impl ParsedEndpointUrl {
    /// Joins an API subpath (e.g. `"/chat/completions"`) onto the validated base URL path.
    pub fn join_path(&self, suffix: &str) -> Result<Self, StructuredError> {
        let base_path = self
            .path_and_query
            .split('?')
            .next()
            .unwrap_or("/")
            .trim_end_matches('/');
        let clean_suffix = if suffix.starts_with('/') {
            suffix.to_string()
        } else {
            format!("/{suffix}")
        };
        let next_pq = if base_path.is_empty() || base_path == "/" {
            clean_suffix
        } else {
            format!("{base_path}{clean_suffix}")
        };
        if next_pq.contains('\r') || next_pq.contains('\n') || next_pq.contains('\0') {
            return Err(access_err("url", "Invalid control characters in URL path."));
        }
        Ok(Self {
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            host_header: self.host_header.clone(),
            port: self.port,
            path_and_query: next_pq,
            origin_key: self.origin_key.clone(),
            is_loopback: self.is_loopback,
        })
    }

    /// Replaces the path/query from the validated origin root (e.g. `"/api/tags"`).
    pub fn with_root_path(&self, raw_path: &str) -> Result<Self, StructuredError> {
        let clean = if raw_path.starts_with('/') {
            raw_path.to_string()
        } else {
            format!("/{raw_path}")
        };
        if clean.contains('\r') || clean.contains('\n') || clean.contains('\0') {
            return Err(access_err("url", "Invalid control characters in URL path."));
        }
        Ok(Self {
            scheme: self.scheme.clone(),
            host: self.host.clone(),
            host_header: self.host_header.clone(),
            port: self.port,
            path_and_query: clean,
            origin_key: self.origin_key.clone(),
            is_loopback: self.is_loopback,
        })
    }
}

#[derive(Debug, Clone)]
pub struct HttpJsonResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

fn access_err(field: &str, message: impl Into<String>) -> StructuredError {
    StructuredError {
        code: KiteErrorCode::AccessDenied,
        message: message.into(),
        field: Some(field.to_string()),
        detail: None,
    }
}

fn config_err(field: &str, message: impl Into<String>) -> StructuredError {
    StructuredError {
        code: KiteErrorCode::InvalidDockingConfig,
        message: message.into(),
        field: Some(field.to_string()),
        detail: None,
    }
}

fn io_err(message: impl Into<String>) -> StructuredError {
    StructuredError {
        code: KiteErrorCode::IoError,
        message: message.into(),
        field: Some("http".to_string()),
        detail: None,
    }
}

fn is_blocked_remote_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_unspecified()
                || v4.is_link_local() // 169.254.0.0/16 cloud metadata
                || v4.is_multicast()
                || v4.is_broadcast()
                || v4.is_documentation()
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                if mapped.is_loopback() {
                    return false;
                }
                return is_blocked_remote_ip(IpAddr::V4(mapped));
            }
            v6.is_unspecified()
                || v6.is_multicast()
                || ((v6.segments()[0] & 0xffc0) == 0xfe80) // fe80::/10 link-local
        }
    }
}

fn is_loopback_host(host_lower: &str) -> bool {
    if host_lower == "localhost" {
        return true;
    }
    match host_lower.parse::<IpAddr>() {
        Ok(IpAddr::V4(v4)) => v4.is_loopback(),
        Ok(IpAddr::V6(v6)) => {
            v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
        Err(_) => false,
    }
}

/// Validates a provider endpoint URL against strict anti-SSRF & TLS transport policies.
///
/// - Remote hosts MUST use `https://`.
/// - `http://` is permitted ONLY on loopback hosts (`127.0.0.1`, `localhost`, `[::1]`).
/// - Loopback ports matching `forbidden_ports` (e.g. KITE's active daemon port) are rejected.
/// - Unspecified (`0.0.0.0`/`::`), link-local/metadata (`169.254.0.0/16`, `fe80::/10`),
///   multicast, userinfo (`@`), and fragment (`#`) URLs are rejected.
pub fn parse_and_validate_url(
    raw: &str,
    allow_query: bool,
    forbidden_ports: &[u16],
) -> Result<ParsedEndpointUrl, StructuredError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(config_err("base_url", "Endpoint URL must not be empty."));
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(access_err(
            "base_url",
            "Endpoint URL must not contain whitespace or control characters.",
        ));
    }
    if trimmed.contains('#') {
        return Err(access_err(
            "base_url",
            "Endpoint URL fragments ('#') are not permitted.",
        ));
    }

    let (scheme_raw, rest) = trimmed
        .split_once("://")
        .ok_or_else(|| config_err("base_url", "Endpoint URL must start with https:// or http://."))?;
    let scheme = scheme_raw.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "https" => 443u16,
        "http" => 80u16,
        other => {
            return Err(access_err(
                "base_url",
                format!("Unsupported URL scheme '{other}'. Only https:// or loopback http:// is allowed."),
            ))
        }
    };

    let split_idx = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..split_idx];
    let tail = &rest[split_idx..];

    if authority.is_empty() || authority.contains('@') {
        return Err(access_err(
            "base_url",
            "Endpoint URL must contain a valid host without embedded credentials.",
        ));
    }

    let path_and_query = if tail.is_empty() {
        "/".to_string()
    } else if tail.starts_with('?') {
        format!("/{tail}")
    } else {
        tail.to_string()
    };

    if !allow_query && path_and_query.contains('?') {
        return Err(access_err(
            "base_url",
            "Provider base URL must not contain query parameters.",
        ));
    }

    let (host_raw, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let (inside, after_close) = after_open
            .split_once(']')
            .ok_or_else(|| config_err("base_url", "Malformed bracketed IPv6 host."))?;
        if inside.parse::<Ipv6Addr>().is_err() {
            return Err(config_err("base_url", "Invalid IPv6 address in endpoint URL."));
        }
        let port = if after_close.is_empty() {
            default_port
        } else if let Some(p_str) = after_close.strip_prefix(':') {
            parse_nonzero_port(p_str)?
        } else {
            return Err(config_err("base_url", "Malformed port after IPv6 host."));
        };
        (inside, port)
    } else if let Some((h, p_str)) = authority.split_once(':') {
        if p_str.contains(':') {
            return Err(config_err(
                "base_url",
                "IPv6 hosts in endpoint URL must be enclosed in square brackets [...].",
            ));
        }
        (h, parse_nonzero_port(p_str)?)
    } else {
        (authority, default_port)
    };

    let host_clean = host_raw.trim_end_matches('.').to_ascii_lowercase();
    if host_clean.is_empty()
        || !host_clean
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == ':')
    {
        return Err(access_err(
            "base_url",
            "Endpoint URL contains an invalid host name.",
        ));
    }

    let is_loopback = is_loopback_host(&host_clean);
    if is_loopback {
        if forbidden_ports.contains(&port) {
            return Err(access_err(
                "base_url",
                format!(
                    "Refused loopback target on port {port}: matches an active KITE Studio internal daemon port."
                ),
            ));
        }
    } else {
        if scheme != "https" {
            return Err(access_err(
                "base_url",
                "Remote AI endpoints must use https:// (http:// is restricted to localhost/127.0.0.1).",
            ));
        }
        if let Ok(ip) = host_clean.parse::<IpAddr>() {
            if is_blocked_remote_ip(ip) {
                return Err(access_err(
                    "base_url",
                    "Endpoint IP address falls inside a restricted link-local, unspecified, or multicast range.",
                ));
            }
        }
    }

    let host_bracketed = if host_clean.contains(':') {
        format!("[{host_clean}]")
    } else {
        host_clean.clone()
    };
    let origin_key = format!("{scheme}://{host_bracketed}:{port}");
    let host_header = if port == default_port {
        host_bracketed
    } else {
        format!("{host_bracketed}:{port}")
    };

    Ok(ParsedEndpointUrl {
        scheme,
        host: host_clean,
        host_header,
        port,
        path_and_query,
        origin_key,
        is_loopback,
    })
}

fn parse_nonzero_port(raw: &str) -> Result<u16, StructuredError> {
    let port: u16 = raw
        .parse()
        .map_err(|_| config_err("base_url", "Invalid TCP port in endpoint URL."))?;
    if port == 0 {
        return Err(config_err("base_url", "TCP port must be between 1 and 65535."));
    }
    Ok(port)
}

fn validate_headers(headers: &[(String, String)]) -> Result<(), StructuredError> {
    for (k, v) in headers {
        let kt = k.trim();
        if kt.is_empty()
            || kt.contains(':')
            || kt.chars().any(|c| c.is_control() || c.is_whitespace())
            || v.chars().any(|c| matches!(c, '\r' | '\n' | '\0'))
        {
            return Err(access_err(
                "headers",
                "Invalid HTTP header name or value containing control characters.",
            ));
        }
    }
    Ok(())
}

/// Issues a JSON `GET` request with redirect-following strictly disabled and cooperative cancellation.
pub async fn get_json(
    url: &ParsedEndpointUrl,
    headers: &[(String, String)],
    timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> Result<HttpJsonResponse, StructuredError> {
    request_json("GET", url, headers, None, timeout, cancelled, cancel_notify).await
}

/// Issues a JSON `POST` request with redirect-following strictly disabled and cooperative cancellation.
pub async fn post_json(
    url: &ParsedEndpointUrl,
    headers: &[(String, String)],
    body_json: &str,
    timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> Result<HttpJsonResponse, StructuredError> {
    request_json(
        "POST",
        url,
        headers,
        Some(body_json),
        timeout,
        cancelled,
        cancel_notify,
    )
    .await
}

async fn request_json(
    verb: &str,
    url: &ParsedEndpointUrl,
    headers: &[(String, String)],
    body_json: Option<&str>,
    timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> Result<HttpJsonResponse, StructuredError> {
    if cancelled.load(Ordering::Relaxed) {
        return Err(StructuredError {
            code: KiteErrorCode::BatchCancelled,
            message: "Co-Pilot request cancelled before sending.".to_string(),
            field: None,
            detail: None,
        });
    }
    validate_headers(headers)?;

    if url.scheme == "http" {
        if !url.is_loopback {
            return Err(access_err(
                "base_url",
                "Refused cleartext HTTP request to non-loopback host.",
            ));
        }
        return request_loopback_http(verb, url, headers, body_json, timeout, cancelled, cancel_notify)
            .await;
    }

    if url.scheme != "https" {
        return Err(access_err(
            "base_url",
            "Only https:// or loopback http:// requests are supported.",
        ));
    }

    #[cfg(windows)]
    {
        request_https_winhttp(verb, url, headers, body_json, timeout, cancelled, cancel_notify).await
    }

    #[cfg(all(not(windows), unix))]
    {
        request_https_curl(verb, url, headers, body_json, timeout, cancelled, cancel_notify).await
    }
}

async fn request_loopback_http(
    verb: &str,
    url: &ParsedEndpointUrl,
    headers: &[(String, String)],
    body_json: Option<&str>,
    timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> Result<HttpJsonResponse, StructuredError> {
    let verb_owned = verb.to_string();
    let url_clone = url.clone();
    let headers_vec = headers.to_vec();
    let body_bytes = body_json.map(|s| s.as_bytes().to_vec());

    let io_fut = async move {
        let mut stream = TcpStream::connect((url_clone.host.as_str(), url_clone.port))
            .await
            .map_err(|e| io_err(format!("Failed connecting to {}: {e}", url_clone.origin_key)))?;

        let extra_cap = body_bytes.as_ref().map_or(0, Vec::len);
        let mut req = String::with_capacity(512 + extra_cap);
        if let Some(ref bytes) = body_bytes {
            req.push_str(&format!(
                "{verb_owned} {} HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nAccept: application/json\r\nAccept-Encoding: identity\r\nContent-Length: {}\r\nConnection: close\r\n",
                url_clone.path_and_query,
                url_clone.host_header,
                bytes.len()
            ));
        } else {
            req.push_str(&format!(
                "{verb_owned} {} HTTP/1.1\r\nHost: {}\r\nAccept: application/json\r\nAccept-Encoding: identity\r\nConnection: close\r\n",
                url_clone.path_and_query,
                url_clone.host_header
            ));
        }
        for (k, v) in &headers_vec {
            let kt = k.trim();
            if kt.eq_ignore_ascii_case("host")
                || kt.eq_ignore_ascii_case("content-length")
                || kt.eq_ignore_ascii_case("content-type")
                || kt.eq_ignore_ascii_case("connection")
                || kt.eq_ignore_ascii_case("accept")
            {
                continue;
            }
            req.push_str(kt);
            req.push_str(": ");
            req.push_str(v);
            req.push_str("\r\n");
        }
        req.push_str("\r\n");

        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| io_err(format!("Failed writing HTTP request headers: {e}")))?;
        if let Some(ref bytes) = body_bytes {
            stream
                .write_all(bytes)
                .await
                .map_err(|e| io_err(format!("Failed writing HTTP request body: {e}")))?;
        }
        stream
            .flush()
            .await
            .map_err(|e| io_err(format!("Failed flushing HTTP request: {e}")))?;

        read_http1_response(&mut stream).await
    };

    tokio::select! {
        biased;
        _ = cancel_notify.notified() => {
            Err(StructuredError {
                code: KiteErrorCode::BatchCancelled,
                message: "Co-Pilot HTTP request cancelled.".to_string(),
                field: None,
                detail: None,
            })
        }
        res = tokio::time::timeout(timeout, io_fut) => {
            if cancelled.load(Ordering::Relaxed) {
                return Err(StructuredError {
                    code: KiteErrorCode::BatchCancelled,
                    message: "Co-Pilot HTTP request cancelled.".to_string(),
                    field: None,
                    detail: None,
                });
            }
            match res {
                Ok(inner) => inner,
                Err(_) => Err(io_err("Timed out waiting for local AI endpoint HTTP response.")),
            }
        }
    }
}

async fn read_http1_response(stream: &mut TcpStream) -> Result<HttpJsonResponse, StructuredError> {
    let mut reader = BufReader::new(stream);
    let mut header_lines = Vec::new();
    let mut header_bytes = 0usize;

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .await
            .map_err(|e| io_err(format!("Failed reading HTTP response header: {e}")))?;
        if n == 0 {
            return Err(io_err("Connection closed before HTTP response headers completed."));
        }
        header_bytes += n;
        if header_bytes > MAX_HTTP_HEADER_BYTES {
            return Err(io_err("HTTP response headers exceeded 64 KiB safety limit."));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        header_lines.push(trimmed.to_string());
    }

    let status_line = header_lines
        .first()
        .ok_or_else(|| io_err("Missing HTTP status line."))?;
    let mut parts = status_line.split_whitespace();
    let _proto = parts.next();
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io_err("Invalid HTTP response status code."))?;

    let mut hdr_map = BTreeMap::new();
    for line in header_lines.iter().skip(1) {
        if let Some((k, v)) = line.split_once(':') {
            hdr_map.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = hdr_map
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let body = if is_chunked {
        read_chunked_body(&mut reader).await?
    } else if let Some(len_str) = hdr_map.get("content-length") {
        let len: usize = len_str
            .parse()
            .map_err(|_| io_err("Invalid Content-Length header in HTTP response."))?;
        if len > MAX_HTTP_RESPONSE_BYTES {
            return Err(io_err(format!(
                "AI endpoint response ({len} bytes) exceeds 4 MiB safety limit."
            )));
        }
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .await
            .map_err(|e| io_err(format!("Failed reading HTTP response body: {e}")))?;
        buf
    } else {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 8192];
        loop {
            let n = reader
                .read(&mut tmp)
                .await
                .map_err(|e| io_err(format!("Failed reading HTTP response stream: {e}")))?;
            if n == 0 {
                break;
            }
            if buf.len() + n > MAX_HTTP_RESPONSE_BYTES {
                return Err(io_err("AI endpoint response exceeded 4 MiB safety limit."));
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        buf
    };

    Ok(HttpJsonResponse { status, body })
}

async fn read_chunked_body<R: AsyncBufReadExt + Unpin>(
    reader: &mut R,
) -> Result<Vec<u8>, StructuredError> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let n = reader
            .read_line(&mut size_line)
            .await
            .map_err(|e| io_err(format!("Failed reading HTTP chunk header: {e}")))?;
        if n == 0 {
            return Err(io_err("Unexpected EOF inside chunked HTTP response."));
        }
        let hex_part = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|_| io_err("Invalid chunk length in HTTP response."))?;
        if chunk_len == 0 {
            // Drain trailer lines up to blank CRLF
            loop {
                let mut tr = String::new();
                let tn = reader.read_line(&mut tr).await.unwrap_or(0);
                if tn == 0 || tr.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_HTTP_RESPONSE_BYTES {
            return Err(io_err("Chunked AI endpoint response exceeded 4 MiB safety limit."));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..])
            .await
            .map_err(|e| io_err(format!("Failed reading HTTP chunk payload: {e}")))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .await
            .map_err(|e| io_err(format!("Malformed chunk terminator: {e}")))?;
    }
    Ok(out)
}

#[cfg(windows)]
async fn request_https_winhttp(
    verb: &str,
    url: &ParsedEndpointUrl,
    headers: &[(String, String)],
    body_json: Option<&str>,
    timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> Result<HttpJsonResponse, StructuredError> {
    let verb_owned = verb.to_string();
    let host = url.host.clone();
    let port = url.port;
    let path_and_query = url.path_and_query.clone();
    let headers_owned = headers.to_vec();
    let payload = body_json.map(|s| s.as_bytes().to_vec());
    let timeout_ms = timeout.as_millis().clamp(1_000, 300_000) as i32;
    let cancel_flag = cancelled.load(Ordering::Relaxed);
    if cancel_flag {
        return Err(StructuredError {
            code: KiteErrorCode::BatchCancelled,
            message: "Co-Pilot HTTPS request cancelled.".to_string(),
            field: None,
            detail: None,
        });
    }

    // SAFETY: WinHTTP blocks cleanly inside spawn_blocking; we race completion with cancel_notify.
    let mut handle = tokio::task::spawn_blocking(move || {
        winhttp_request_blocking(
            &verb_owned,
            &host,
            port,
            &path_and_query,
            &headers_owned,
            payload.as_deref(),
            timeout_ms,
        )
    });

    tokio::select! {
        biased;
        _ = cancel_notify.notified() => {
            handle.abort();
            Err(StructuredError {
                code: KiteErrorCode::BatchCancelled,
                message: "Co-Pilot HTTPS request cancelled.".to_string(),
                field: None,
                detail: None,
            })
        }
        joined = &mut handle => {
            if cancelled.load(Ordering::Relaxed) {
                return Err(StructuredError {
                    code: KiteErrorCode::BatchCancelled,
                    message: "Co-Pilot HTTPS request cancelled.".to_string(),
                    field: None,
                    detail: None,
                });
            }
            joined.map_err(|e| io_err(format!("HTTPS worker join failure: {e}")))?
        }
    }
}

#[cfg(windows)]
fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

#[cfg(windows)]
fn winhttp_request_blocking(
    verb: &str,
    host: &str,
    port: u16,
    path_and_query: &str,
    headers: &[(String, String)],
    payload: Option<&[u8]>,
    timeout_ms: i32,
) -> Result<HttpJsonResponse, StructuredError> {
    use core::ffi::c_void;

    type HInternet = *mut c_void;

    const WINHTTP_ACCESS_TYPE_DEFAULT_PROXY: u32 = 0;
    const WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY: u32 = 4;
    const WINHTTP_FLAG_SECURE: u32 = 0x0080_0000;
    const WINHTTP_OPTION_DISABLE_FEATURE: u32 = 63;
    const WINHTTP_DISABLE_REDIRECTS: u32 = 0x0000_0002;
    const WINHTTP_QUERY_STATUS_CODE: u32 = 19;
    const WINHTTP_QUERY_FLAG_NUMBER: u32 = 0x2000_0000;
    const WINHTTP_ADDREQ_FLAG_ADD: u32 = 0x2000_0000;
    const WINHTTP_ADDREQ_FLAG_REPLACE: u32 = 0x8000_0000;

    #[link(name = "winhttp")]
    unsafe extern "system" {
        fn WinHttpOpen(
            psz_agent_w: *const u16,
            dw_access_type: u32,
            psz_proxy_w: *const u16,
            psz_proxy_bypass_w: *const u16,
            dw_flags: u32,
        ) -> HInternet;
        fn WinHttpSetTimeouts(
            h_internet: HInternet,
            n_resolve_timeout: i32,
            n_connect_timeout: i32,
            n_send_timeout: i32,
            n_receive_timeout: i32,
        ) -> i32;
        fn WinHttpConnect(
            h_session: HInternet,
            pswz_server_name: *const u16,
            n_server_port: u16,
            dw_reserved: u32,
        ) -> HInternet;
        fn WinHttpOpenRequest(
            h_connect: HInternet,
            pwsz_verb: *const u16,
            pwsz_object_name: *const u16,
            pwsz_version: *const u16,
            pwsz_referrer: *const u16,
            ppwsz_accept_types: *const *const u16,
            dw_flags: u32,
        ) -> HInternet;
        fn WinHttpSetOption(
            h_internet: HInternet,
            dw_option: u32,
            lp_buffer: *const c_void,
            dw_buffer_length: u32,
        ) -> i32;
        fn WinHttpAddRequestHeaders(
            h_request: HInternet,
            lpsz_headers: *const u16,
            dw_headers_length: u32,
            dw_modifiers: u32,
        ) -> i32;
        fn WinHttpSendRequest(
            h_request: HInternet,
            lpsz_headers: *const u16,
            dw_headers_length: u32,
            lp_optional: *const c_void,
            dw_optional_length: u32,
            dw_total_length: u32,
            dw_context: usize,
        ) -> i32;
        fn WinHttpReceiveResponse(h_request: HInternet, lp_reserved: *mut c_void) -> i32;
        fn WinHttpQueryHeaders(
            h_request: HInternet,
            dw_info_level: u32,
            pwsz_name: *const u16,
            lp_buffer: *mut c_void,
            lpdw_buffer_length: *mut u32,
            lpdw_index: *mut u32,
        ) -> i32;
        fn WinHttpQueryDataAvailable(
            h_request: HInternet,
            lpdw_number_of_bytes_available: *mut u32,
        ) -> i32;
        fn WinHttpReadData(
            h_request: HInternet,
            lp_buffer: *mut c_void,
            dw_number_of_bytes_to_read: u32,
            lpdw_number_of_bytes_read: *mut u32,
        ) -> i32;
        fn WinHttpCloseHandle(h_internet: HInternet) -> i32;
    }

    struct WinHttpHandle(HInternet);
    impl Drop for WinHttpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned HINTERNET returned by WinHttpOpen / WinHttpConnect / WinHttpOpenRequest.
                unsafe {
                    WinHttpCloseHandle(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    let agent_w = to_wide_null("KITE-Studio-CoPilot/0.1");
    // SAFETY: Valid NUL-terminated UTF-16 user agent; proxy mode fallback to DEFAULT_PROXY.
    let session_raw = unsafe {
        let h = WinHttpOpen(
            agent_w.as_ptr(),
            WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
            std::ptr::null(),
            std::ptr::null(),
            0,
        );
        if h.is_null() {
            WinHttpOpen(
                agent_w.as_ptr(),
                WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        } else {
            h
        }
    };
    if session_raw.is_null() {
        return Err(io_err(format!(
            "WinHttpOpen failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    let session = WinHttpHandle(session_raw);

    // SAFETY: Valid session handle with bounded resolve/connect/send/receive timeouts.
    unsafe {
        let _ = WinHttpSetTimeouts(
            session.0,
            15_000,
            15_000,
            timeout_ms,
            timeout_ms,
        );
    }

    let host_w = to_wide_null(host);
    // SAFETY: Valid WinHTTP session handle and NUL-terminated UTF-16 host.
    let conn_raw = unsafe { WinHttpConnect(session.0, host_w.as_ptr(), port, 0) };
    if conn_raw.is_null() {
        return Err(io_err(format!(
            "WinHttpConnect failed for {host}:{port}: {}",
            std::io::Error::last_os_error()
        )));
    }
    let conn = WinHttpHandle(conn_raw);

    let verb_w = to_wide_null(verb);
    let path_w = to_wide_null(path_and_query);
    let accept_json_w = to_wide_null("application/json");
    let accept_types = [accept_json_w.as_ptr(), std::ptr::null()];
    // SAFETY: Valid connect handle and NUL-terminated verb/object/accept strings with TLS flag.
    let req_raw = unsafe {
        WinHttpOpenRequest(
            conn.0,
            verb_w.as_ptr(),
            path_w.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            accept_types.as_ptr(),
            WINHTTP_FLAG_SECURE,
        )
    };
    if req_raw.is_null() {
        return Err(io_err(format!(
            "WinHttpOpenRequest failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    let req = WinHttpHandle(req_raw);

    // Disable automatic HTTP redirect following so credentials are never forwarded cross-origin.
    let disable_redirects = WINHTTP_DISABLE_REDIRECTS;
    // SAFETY: Passing u32 flag pointer + byte size (4) for WINHTTP_OPTION_DISABLE_FEATURE.
    let opt_ok = unsafe {
        WinHttpSetOption(
            req.0,
            WINHTTP_OPTION_DISABLE_FEATURE,
            (&raw const disable_redirects).cast::<c_void>(),
            std::mem::size_of::<u32>() as u32,
        )
    };
    if opt_ok == 0 {
        return Err(access_err(
            "http",
            format!(
                "Failed disabling HTTPS redirect following in WinHTTP: {}",
                std::io::Error::last_os_error()
            ),
        ));
    }

    let mut hdr_block = if payload.is_some() {
        String::from("Content-Type: application/json\r\nAccept: application/json\r\n")
    } else {
        String::from("Accept: application/json\r\n")
    };
    for (k, v) in headers {
        let kt = k.trim();
        if kt.eq_ignore_ascii_case("content-type")
            || kt.eq_ignore_ascii_case("content-length")
            || kt.eq_ignore_ascii_case("accept")
        {
            continue;
        }
        hdr_block.push_str(kt);
        hdr_block.push_str(": ");
        hdr_block.push_str(v);
        hdr_block.push_str("\r\n");
    }
    let hdr_w = to_wide_null(&hdr_block);
    // SAFETY: Valid request handle and NUL-terminated UTF-16 CRLF-delimited header string.
    let add_ok = unsafe {
        WinHttpAddRequestHeaders(
            req.0,
            hdr_w.as_ptr(),
            (hdr_w.len().saturating_sub(1)) as u32,
            WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE,
        )
    };
    if add_ok == 0 {
        return Err(io_err(format!(
            "WinHttpAddRequestHeaders failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    let (opt_ptr, payload_len) = match payload {
        Some(bytes) if !bytes.is_empty() => {
            let len = u32::try_from(bytes.len())
                .map_err(|_| io_err("HTTPS JSON payload exceeds maximum WinHTTP size."))?;
            (bytes.as_ptr().cast::<c_void>(), len)
        }
        _ => (std::ptr::null(), 0u32),
    };
    // SAFETY: Payload slice outlives synchronous WinHttpSendRequest invocation.
    let send_ok = unsafe {
        WinHttpSendRequest(
            req.0,
            std::ptr::null(),
            0,
            opt_ptr,
            payload_len,
            payload_len,
            0,
        )
    };
    if send_ok == 0 {
        return Err(io_err(format!(
            "WinHttpSendRequest failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    // SAFETY: Synchronous wait for response headers after WinHttpSendRequest succeeded.
    let recv_ok = unsafe { WinHttpReceiveResponse(req.0, std::ptr::null_mut()) };
    if recv_ok == 0 {
        return Err(io_err(format!(
            "WinHttpReceiveResponse failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    let mut status_code: u32 = 0;
    let mut status_len: u32 = std::mem::size_of::<u32>() as u32;
    // SAFETY: Query numeric status code into u32 with exact buffer length.
    let q_ok = unsafe {
        WinHttpQueryHeaders(
            req.0,
            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            std::ptr::null(),
            (&raw mut status_code).cast::<c_void>(),
            &raw mut status_len,
            std::ptr::null_mut(),
        )
    };
    if q_ok == 0 {
        return Err(io_err(format!(
            "WinHttpQueryHeaders failed: {}",
            std::io::Error::last_os_error()
        )));
    }

    let mut body = Vec::new();
    loop {
        let mut avail: u32 = 0;
        // SAFETY: Valid request handle polling available bytes.
        if unsafe { WinHttpQueryDataAvailable(req.0, &raw mut avail) } == 0 {
            return Err(io_err(format!(
                "WinHttpQueryDataAvailable failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        if avail == 0 {
            break;
        }
        let chunk_sz = avail.min(65_536) as usize;
        if body.len().saturating_add(chunk_sz) > MAX_HTTP_RESPONSE_BYTES {
            return Err(io_err("HTTPS response payload exceeded 4 MiB safety limit."));
        }
        let start = body.len();
        body.resize(start + chunk_sz, 0);
        let mut read_bytes: u32 = 0;
        // SAFETY: Allocated writable slice of at least chunk_sz bytes.
        let r_ok = unsafe {
            WinHttpReadData(
                req.0,
                body[start..].as_mut_ptr().cast::<c_void>(),
                chunk_sz as u32,
                &raw mut read_bytes,
            )
        };
        if r_ok == 0 {
            return Err(io_err(format!(
                "WinHttpReadData failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        body.truncate(start + read_bytes as usize);
        if read_bytes == 0 {
            break;
        }
    }

    Ok(HttpJsonResponse {
        status: status_code.min(u16::MAX as u32) as u16,
        body,
    })
}

#[cfg(all(not(windows), unix))]
fn escape_curl_config_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\r' | '\n' | '\0' => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(all(not(windows), unix))]
async fn request_https_curl(
    verb: &str,
    url: &ParsedEndpointUrl,
    headers: &[(String, String)],
    body_json: Option<&str>,
    timeout: Duration,
    cancelled: &AtomicBool,
    cancel_notify: &Notify,
) -> Result<HttpJsonResponse, StructuredError> {
    use std::fs::OpenOptions;
    use std::io::Write as _;
    use std::os::unix::fs::OpenOptionsExt;
    use std::process::{Command, Stdio};

    struct TempBodyFile(std::path::PathBuf);
    impl Drop for TempBodyFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    let verb_owned = verb.to_string();
    let full_url = format!("{}{}", url.origin_key, url.path_and_query);
    let headers_owned = headers.to_vec();
    let payload = body_json.map(|s| s.as_bytes().to_vec());
    let secs = timeout.as_secs().clamp(5, 300);

    let mut handle = tokio::task::spawn_blocking(move || -> Result<HttpJsonResponse, StructuredError> {
        let mut _tmp_guard: Option<TempBodyFile> = None;
        let mut cfg = String::new();
        cfg.push_str(&format!("url = \"{}\"\n", escape_curl_config_value(&full_url)));
        cfg.push_str(&format!(
            "request = \"{}\"\n",
            escape_curl_config_value(&verb_owned)
        ));
        if payload.is_some() {
            cfg.push_str("header = \"Content-Type: application/json\"\n");
        }
        cfg.push_str("header = \"Accept: application/json\"\n");
        for (k, v) in &headers_owned {
            let kt = k.trim();
            if kt.eq_ignore_ascii_case("content-type")
                || kt.eq_ignore_ascii_case("content-length")
                || kt.eq_ignore_ascii_case("accept")
            {
                continue;
            }
            cfg.push_str(&format!(
                "header = \"{}: {}\"\n",
                escape_curl_config_value(kt),
                escape_curl_config_value(v)
            ));
        }
        if let Some(ref bytes) = payload {
            let tmp_path = std::env::temp_dir().join(format!(
                "kite_copilot_req_{}_{}.json",
                std::process::id(),
                crate::agent::generate_csprng_token_hex()
            ));
            let guard = TempBodyFile(tmp_path);
            {
                let mut file = OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&guard.0)
                    .map_err(|e| io_err(format!("Failed preparing HTTPS body temp file: {e}")))?;
                file.write_all(bytes)
                    .map_err(|e| io_err(format!("Failed writing HTTPS body temp file: {e}")))?;
            }
            cfg.push_str(&format!(
                "data-binary = \"@{}\"\n",
                escape_curl_config_value(&guard.0.to_string_lossy())
            ));
            _tmp_guard = Some(guard);
        }
        cfg.push_str("write-out = \"\\n__KITE_HTTP_STATUS__:%{http_code}\"\n");

        let mut child = Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--max-redirs",
                "0",
                "--proto",
                "=https",
                "--connect-timeout",
                "15",
                "--max-time",
                &secs.to_string(),
                "--config",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| io_err(format!("Failed invoking curl for HTTPS: {e}")))?;

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(cfg.as_bytes());
        }
        let out = child
            .wait_with_output()
            .map_err(|e| io_err(format!("curl HTTPS execution failed: {e}")))?;

        let raw_stdout = String::from_utf8_lossy(&out.stdout);
        let marker = "\n__KITE_HTTP_STATUS__:";
        let Some((body_str, code_str)) = raw_stdout.rsplit_once(marker) else {
            let stderr_msg = String::from_utf8_lossy(&out.stderr);
            return Err(io_err(format!(
                "HTTPS request via curl failed: {}",
                stderr_msg.trim()
            )));
        };
        let status: u16 = code_str.trim().parse().unwrap_or(0);
        if status == 0 {
            let stderr_msg = String::from_utf8_lossy(&out.stderr);
            return Err(io_err(format!(
                "HTTPS connection failed: {}",
                stderr_msg.trim()
            )));
        }
        let body = body_str.as_bytes().to_vec();
        if body.len() > MAX_HTTP_RESPONSE_BYTES {
            return Err(io_err("HTTPS response exceeded 4 MiB safety limit."));
        }
        Ok(HttpJsonResponse { status, body })
    });

    tokio::select! {
        biased;
        _ = cancel_notify.notified() => {
            handle.abort();
            Err(StructuredError {
                code: KiteErrorCode::BatchCancelled,
                message: "Co-Pilot HTTPS request cancelled.".to_string(),
                field: None,
                detail: None,
            })
        }
        joined = &mut handle => {
            if cancelled.load(Ordering::Relaxed) {
                return Err(StructuredError {
                    code: KiteErrorCode::BatchCancelled,
                    message: "Co-Pilot HTTPS request cancelled.".to_string(),
                    field: None,
                    detail: None,
                });
            }
            joined.map_err(|e| io_err(format!("HTTPS worker join failure: {e}")))?
        }
    }
}
