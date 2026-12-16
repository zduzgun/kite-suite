use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use kite_studio_core::sha256::sha256_hex;

pub(crate) const ALLOWED_OPEN_EXTS: &[&str] =
    &["kiteproj", "pdb", "ent", "cif", "mmcif", "sdf", "mol2"];
pub(crate) const MAX_FORWARDED_FILES: usize = 32;
const MAX_ACTIVE_HANDSHAKES: usize = 4;
const SERVER_HANDSHAKE_DEADLINE_MS: u64 = 1500;
const CLIENT_ATTEMPT_DEADLINE_MS: u64 = 1200;
const CLIENT_RETRY_WINDOW_MS: u64 = 3000;
const MAX_HELLO_LINE_BYTES: usize = 512;
const MAX_PAYLOAD_LINE_BYTES: usize = 32_768;
const MAX_ACK_LINE_BYTES: usize = 256;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct DesktopInstanceRecord {
    pub(crate) pid: u32,
    pub(crate) port: u16,
    #[serde(default)]
    pub(crate) instance_id: String,
    pub(crate) token: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct SingleInstanceHello {
    pub(crate) instance_id: String,
    pub(crate) server_proof: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct SingleInstanceForwardPayload {
    pub(crate) instance_id: String,
    pub(crate) client_proof: String,
    pub(crate) files: Vec<String>,
}

pub(crate) enum AcquireOutcome {
    Primary(SingleInstanceGuard),
    Secondary,
    Disabled,
}

#[derive(Debug, Clone)]
pub(crate) enum OpenRequestEvent {
    FocusOnly,
    OpenFiles(Vec<PathBuf>),
}

pub(crate) fn percent_decode_header(input: &str) -> String {
    let bytes = input.as_bytes();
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
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn strip_windows_verbatim_path(path: PathBuf) -> PathBuf {
    let raw = path.display().to_string();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path
    }
}

pub(crate) fn parse_cli_file_arg(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim().trim_matches('"').trim();
    if trimmed.is_empty() || trimmed.starts_with('-') {
        return None;
    }
    if trimmed
        .get(..7)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("file://"))
    {
        let mut rest = &trimmed[7..];
        if let Some(after_host) = rest
            .strip_prefix("localhost/")
            .or_else(|| rest.strip_prefix("LOCALHOST/"))
        {
            rest = after_host;
        }
        let mut decoded = percent_decode_header(rest);
        if !rest.starts_with('/') && decoded.as_bytes().get(1) != Some(&b':') {
            decoded = format!("/{decoded}");
        }
        #[cfg(windows)]
        if decoded.starts_with('/')
            && decoded
                .as_bytes()
                .get(1)
                .is_some_and(|b| b.is_ascii_alphabetic())
            && decoded.as_bytes().get(2) == Some(&b':')
        {
            decoded.remove(0);
        }
        if decoded.trim().is_empty() {
            return None;
        }
        return Some(PathBuf::from(decoded));
    }
    Some(PathBuf::from(trimmed))
}

pub(crate) fn is_allowed_open_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| {
            ALLOWED_OPEN_EXTS
                .iter()
                .any(|allowed| ext.eq_ignore_ascii_case(allowed))
        })
}

pub(crate) fn collect_startup_file_paths<I, S>(args: I) -> Vec<PathBuf>
where
    I: IntoIterator<Item = S>,
    S: AsRef<std::ffi::OsStr>,
{
    args.into_iter()
        .filter_map(|a| parse_cli_file_arg(&a.as_ref().to_string_lossy()))
        .filter(|p| p.is_file() && is_allowed_open_extension(p))
        .take(MAX_FORWARDED_FILES)
        .collect()
}

pub(crate) fn resolve_cli_startup_paths<I, S>(args: I) -> Vec<PathBuf>
where
    I: IntoIterator<Item = S>,
    S: AsRef<std::ffi::OsStr>,
{
    collect_startup_file_paths(args)
        .into_iter()
        .map(|p| {
            std::fs::canonicalize(&p)
                .map(strip_windows_verbatim_path)
                .unwrap_or_else(|_| strip_windows_verbatim_path(p))
        })
        .collect()
}

#[cfg(windows)]
fn current_windows_desktop_name() -> Option<String> {
    use core::ffi::c_void;

    const UOI_NAME: i32 = 2;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> u32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetThreadDesktop(dw_thread_id: u32) -> *mut c_void;
        fn GetUserObjectInformationW(
            h_obj: *mut c_void,
            n_index: i32,
            pv_info: *mut c_void,
            n_length: u32,
            lpn_length_needed: *mut u32,
        ) -> i32;
    }

    // SAFETY: Standard Win32 desktop query on current thread; buf holds UTF-16 name up to 256 u16s.
    unsafe {
        let h_desk = GetThreadDesktop(GetCurrentThreadId());
        if h_desk.is_null() {
            return None;
        }
        let mut buf = [0u16; 256];
        let mut needed: u32 = 0;
        let ok = GetUserObjectInformationW(
            h_desk,
            UOI_NAME,
            buf.as_mut_ptr().cast::<c_void>(),
            std::mem::size_of_val(&buf) as u32,
            &raw mut needed,
        );
        if ok == 0 || needed < 2 {
            return None;
        }
        let u16_len = (needed as usize / 2).min(buf.len());
        let name = String::from_utf16_lossy(&buf[..u16_len])
            .trim_end_matches('\0')
            .to_string();
        if name.trim().is_empty() {
            None
        } else {
            Some(name)
        }
    }
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn scope_hash_for_desktop_name(name: Option<&str>) -> Option<String> {
    let trimmed = name?.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("Default") {
        return None;
    }
    let hex = fnv1a_64_hex(&trimmed.to_ascii_lowercase());
    Some(hex[..12.min(hex.len())].to_string())
}

pub(crate) fn non_default_desktop_scope_hash() -> Option<String> {
    #[cfg(windows)]
    {
        scope_hash_for_desktop_name(current_windows_desktop_name().as_deref())
    }
    #[cfg(not(windows))]
    {
        None
    }
}

pub(crate) fn desktop_instance_file_path() -> PathBuf {
    let dir = kite_studio_core::agent_state_dir();
    match non_default_desktop_scope_hash() {
        Some(dh) => dir.join(format!("desktop-instance-{dh}.json")),
        None => dir.join("desktop-instance.json"),
    }
}

fn fnv1a_64_hex(raw: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in raw.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}

fn tokens_equal_constant_time(a: &str, b: &str) -> bool {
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

fn compute_server_proof(instance_id: &str, token: &str) -> String {
    sha256_hex(format!("server:{instance_id}:{token}").as_bytes())
}

fn compute_client_proof(instance_id: &str, token: &str) -> String {
    sha256_hex(format!("client:{instance_id}:{token}").as_bytes())
}

pub(crate) fn write_desktop_instance_file(
    path: &Path,
    record: &DesktopInstanceRecord,
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create desktop instance dir failed: {e}"))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let json_bytes = serde_json::to_vec_pretty(record)
        .map_err(|e| format!("serialize desktop instance record failed: {e}"))?;
    {
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("open temp desktop instance file failed: {e}"))?;
        f.write_all(&json_bytes)
            .map_err(|e| format!("write temp desktop instance file failed: {e}"))?;
        let _ = f.flush();
    }
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(path);
        std::fs::rename(&tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename desktop instance file failed: {e}")
        })?;
    }
    Ok(())
}

pub(crate) fn remove_desktop_instance_file_if_owned(path: &Path) {
    let Ok(bytes) = std::fs::read(path) else {
        return;
    };
    let Ok(rec) = serde_json::from_slice::<DesktopInstanceRecord>(&bytes) else {
        return;
    };
    if rec.pid == std::process::id() {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(windows)]
mod platform_lock {
    use std::ffi::c_void;

    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const WAIT_ABANDONED: u32 = 0x0000_0080;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            lp_mutex_attributes: *mut c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
        fn ReleaseMutex(h_mutex: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(crate) struct SingleInstanceGuard {
        handle: *mut c_void,
    }

    // SAFETY: The Win32 mutex handle is owned exclusively by AppState and only released/closed on Drop.
    unsafe impl Send for SingleInstanceGuard {}
    unsafe impl Sync for SingleInstanceGuard {}

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: Valid Win32 mutex handle owned by this guard.
                unsafe {
                    let _ = ReleaseMutex(self.handle);
                    let _ = CloseHandle(self.handle);
                }
                self.handle = std::ptr::null_mut();
            }
        }
    }

    pub(crate) fn acquire_mutex(key_hash: &str) -> Result<Option<SingleInstanceGuard>, String> {
        let name = format!("Local\\KiteStudioDesktopSingleInstance_{key_hash}");
        let mut wide: Vec<u16> = name.encode_utf16().collect();
        wide.push(0);
        // SAFETY: Passing NUL-terminated UTF-16 mutex name with no security attributes.
        let handle = unsafe { CreateMutexW(std::ptr::null_mut(), 0, wide.as_ptr()) };
        if handle.is_null() {
            return Err("CreateMutexW returned null handle".to_string());
        }
        // SAFETY: Valid mutex handle tested with 0ms wait.
        let wait_res = unsafe { WaitForSingleObject(handle, 0) };
        if wait_res == WAIT_OBJECT_0 || wait_res == WAIT_ABANDONED {
            Ok(Some(SingleInstanceGuard { handle }))
        } else {
            // SAFETY: Did not acquire ownership; close handle before acting as secondary.
            unsafe {
                let _ = CloseHandle(handle);
            }
            Ok(None)
        }
    }
}

#[cfg(unix)]
mod platform_lock {
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;

    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;

    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    pub(crate) struct SingleInstanceGuard {
        _file: File,
    }

    pub(crate) fn acquire_mutex(key_hash: &str) -> Result<Option<SingleInstanceGuard>, String> {
        let dir = kite_studio_core::agent_state_dir();
        std::fs::create_dir_all(&dir).map_err(|e| format!("create lock dir failed: {e}"))?;
        let lock_path = dir.join(format!("desktop-instance-{key_hash}.lock"));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)
            .map_err(|e| format!("open lock file failed: {e}"))?;
        // SAFETY: Valid open file descriptor locked non-blockingly via BSD flock.
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            Ok(Some(SingleInstanceGuard { _file: file }))
        } else {
            Ok(None)
        }
    }
}

pub(crate) use platform_lock::SingleInstanceGuard;

pub(crate) fn acquire_single_instance_lock() -> AcquireOutcome {
    if std::env::var_os("KITE_WEEK1_REPORT_PATH").is_some() {
        return AcquireOutcome::Disabled;
    }
    let mut state_key = kite_studio_core::agent_state_dir()
        .to_string_lossy()
        .to_string();
    if let Some(dh) = non_default_desktop_scope_hash() {
        state_key.push_str("|hdesk:");
        state_key.push_str(&dh);
    }
    let hash = fnv1a_64_hex(&state_key);
    match platform_lock::acquire_mutex(&hash) {
        Ok(Some(guard)) => AcquireOutcome::Primary(guard),
        Ok(None) => AcquireOutcome::Secondary,
        Err(_) => AcquireOutcome::Disabled,
    }
}

#[cfg(windows)]
fn allow_remote_foreground_window(target_pid: u32) {
    #[link(name = "user32")]
    extern "system" {
        fn AllowSetForegroundWindow(dw_process_id: u32) -> i32;
    }
    // SAFETY: Passing a process ID to Win32 AllowSetForegroundWindow has no memory-safety preconditions.
    unsafe {
        let _ = AllowSetForegroundWindow(target_pid);
    }
}

fn read_bounded_line_until(
    stream: &mut TcpStream,
    max_bytes: usize,
    deadline: Instant,
) -> Result<String, String> {
    let mut buf = Vec::with_capacity(max_bytes.min(1024));
    let mut chunk = [0u8; 512];
    loop {
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            return Err("IPC handshake deadline exceeded".to_string());
        };
        if rem.is_zero() {
            return Err("IPC handshake deadline exceeded".to_string());
        }
        let _ = stream.set_read_timeout(Some(rem));
        let max_read = (max_bytes - buf.len()).min(chunk.len());
        if max_read == 0 {
            return Err("IPC message exceeded byte limit".to_string());
        }
        match stream.read(&mut chunk[..max_read]) {
            Ok(0) => return Err("unexpected EOF while reading IPC line".to_string()),
            Ok(n) => {
                if let Some(pos) = chunk[..n].iter().position(|&b| b == b'\n') {
                    buf.extend_from_slice(&chunk[..pos]);
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
                if buf.len() >= max_bytes {
                    return Err("IPC message exceeded byte limit".to_string());
                }
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(e) => return Err(format!("IPC read error: {e}")),
        }
    }
    String::from_utf8(buf).map_err(|_| "IPC payload was not valid UTF-8".to_string())
}

fn write_all_until(stream: &mut TcpStream, bytes: &[u8], deadline: Instant) -> Result<(), String> {
    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
        return Err("IPC write deadline exceeded".to_string());
    };
    if rem.is_zero() {
        return Err("IPC write deadline exceeded".to_string());
    }
    let _ = stream.set_write_timeout(Some(rem));
    stream
        .write_all(bytes)
        .and_then(|_| stream.flush())
        .map_err(|e| format!("IPC write failed: {e}"))
}

pub(crate) fn forward_once_to_record(record_path: &Path, files: &[PathBuf]) -> Result<(), String> {
    let bytes = std::fs::read(record_path).map_err(|e| format!("read instance record: {e}"))?;
    let record: DesktopInstanceRecord =
        serde_json::from_slice(&bytes).map_err(|e| format!("parse instance record: {e}"))?;
    if record.pid == 0
        || record.pid == std::process::id()
        || record.port == 0
        || record.instance_id.trim().is_empty()
    {
        return Err("invalid or inactive instance record".to_string());
    }

    let addr = SocketAddr::from(([127, 0, 0, 1], record.port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(350))
        .map_err(|e| format!("connect primary failed: {e}"))?;
    let deadline = Instant::now() + Duration::from_millis(CLIENT_ATTEMPT_DEADLINE_MS);

    let hello_line = read_bounded_line_until(&mut stream, MAX_HELLO_LINE_BYTES, deadline)?;
    let hello: SingleInstanceHello =
        serde_json::from_str(hello_line.trim_end()).map_err(|e| format!("bad hello: {e}"))?;
    let expected_server = compute_server_proof(&record.instance_id, &record.token);
    if !tokens_equal_constant_time(&hello.instance_id, &record.instance_id)
        || !tokens_equal_constant_time(&hello.server_proof, &expected_server)
    {
        return Err("primary instance server proof verification failed".to_string());
    }

    #[cfg(windows)]
    allow_remote_foreground_window(record.pid);

    let payload = SingleInstanceForwardPayload {
        instance_id: record.instance_id.clone(),
        client_proof: compute_client_proof(&record.instance_id, &record.token),
        files: files
            .iter()
            .filter(|p| is_allowed_open_extension(p))
            .take(MAX_FORWARDED_FILES)
            .map(|p| strip_windows_verbatim_path(p.clone()).display().to_string())
            .collect(),
    };
    let mut line =
        serde_json::to_string(&payload).map_err(|e| format!("serialize forward payload: {e}"))?;
    line.push('\n');
    write_all_until(&mut stream, line.as_bytes(), deadline)?;

    let ack = read_bounded_line_until(&mut stream, MAX_ACK_LINE_BYTES, deadline)?;
    if ack.trim() == "OK" {
        Ok(())
    } else {
        Err(format!("unexpected ACK '{ack}'"))
    }
}

pub(crate) fn forward_to_running_instance_with_retry(files: &[PathBuf]) -> bool {
    let record_path = desktop_instance_file_path();
    let deadline = Instant::now() + Duration::from_millis(CLIENT_RETRY_WINDOW_MS);
    loop {
        if forward_once_to_record(&record_path, files).is_ok() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(60));
    }
}

struct ActiveHandshakeGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveHandshakeGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

fn handle_client_stream(
    mut stream: TcpStream,
    instance_id: &str,
    token: &str,
    tx: &mpsc::SyncSender<OpenRequestEvent>,
) {
    let deadline = Instant::now() + Duration::from_millis(SERVER_HANDSHAKE_DEADLINE_MS);
    let hello = SingleInstanceHello {
        instance_id: instance_id.to_string(),
        server_proof: compute_server_proof(instance_id, token),
    };
    let Ok(mut hello_line) = serde_json::to_string(&hello) else {
        return;
    };
    hello_line.push('\n');
    if write_all_until(&mut stream, hello_line.as_bytes(), deadline).is_err() {
        return;
    }

    let Ok(req_line) = read_bounded_line_until(&mut stream, MAX_PAYLOAD_LINE_BYTES, deadline) else {
        return;
    };
    let Ok(req) = serde_json::from_str::<SingleInstanceForwardPayload>(req_line.trim_end()) else {
        return;
    };
    let expected_client = compute_client_proof(instance_id, token);
    if !tokens_equal_constant_time(&req.instance_id, instance_id)
        || !tokens_equal_constant_time(&req.client_proof, &expected_client)
    {
        return;
    }
    if req.files.len() > MAX_FORWARDED_FILES {
        return;
    }
    let valid_paths = collect_startup_file_paths(req.files.iter());
    if write_all_until(&mut stream, b"OK\n", deadline).is_err() {
        return;
    }
    drop(stream);

    if valid_paths.is_empty() {
        let _ = tx.try_send(OpenRequestEvent::FocusOnly);
    } else {
        let _ = tx.send(OpenRequestEvent::OpenFiles(valid_paths));
    }
}

pub(crate) fn spawn_single_instance_server<F>(
    record_path: PathBuf,
    pid: u32,
    on_event: F,
) -> Result<DesktopInstanceRecord, String>
where
    F: Fn(OpenRequestEvent) + Send + Sync + 'static,
{
    let listener =
        TcpListener::bind(("127.0.0.1", 0)).map_err(|e| format!("bind single-instance: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("single-instance local_addr: {e}"))?;
    let instance_id = kite_studiod::agent::generate_csprng_token_hex()[..24].to_string();
    let token = kite_studiod::agent::generate_csprng_token_hex();
    let record = DesktopInstanceRecord {
        pid,
        port: local_addr.port(),
        instance_id: instance_id.clone(),
        token: token.clone(),
    };
    write_desktop_instance_file(&record_path, &record)?;

    let (tx, rx) = mpsc::sync_channel::<OpenRequestEvent>(16);
    let handler = Arc::new(on_event);
    std::thread::Builder::new()
        .name("kite-single-instance-worker".to_string())
        .spawn(move || {
            while let Ok(evt) = rx.recv() {
                handler(evt);
            }
        })
        .map_err(|e| format!("spawn single-instance worker: {e}"))?;

    let active_handshakes = Arc::new(AtomicUsize::new(0));
    std::thread::Builder::new()
        .name("kite-single-instance-accept".to_string())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut cur = active_handshakes.load(Ordering::SeqCst);
                let acquired = loop {
                    if cur >= MAX_ACTIVE_HANDSHAKES {
                        break false;
                    }
                    match active_handshakes.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::SeqCst,
                        Ordering::SeqCst,
                    ) {
                        Ok(_) => break true,
                        Err(actual) => cur = actual,
                    }
                };
                if !acquired {
                    drop(stream);
                    continue;
                }
                let counter_clone = Arc::clone(&active_handshakes);
                let tx_clone = tx.clone();
                let iid = instance_id.clone();
                let tok = token.clone();
                std::thread::spawn(move || {
                    let _guard = ActiveHandshakeGuard {
                        counter: counter_clone,
                    };
                    handle_client_stream(stream, &iid, &tok, &tx_clone);
                });
            }
        })
        .map_err(|e| format!("spawn single-instance accept: {e}"))?;

    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn parses_cli_file_args_utf8_and_unicode_safely() {
        assert_eq!(parse_cli_file_arg(""), None);
        assert_eq!(parse_cli_file_arg("   "), None);
        assert_eq!(parse_cli_file_arg("--devtools"), None);
        assert_eq!(parse_cli_file_arg("-v"), None);
        // Byte index 7 falls mid-codepoint on short Turkish uppercase text -> must NOT panic
        assert_eq!(
            parse_cli_file_arg("ĞÜŞİÖÇ.kiteproj"),
            Some(PathBuf::from("ĞÜŞİÖÇ.kiteproj"))
        );
        assert_eq!(
            parse_cli_file_arg("\"C:\\Users\\Demo\\6w3k_updated.cif\""),
            Some(PathBuf::from("C:\\Users\\Demo\\6w3k_updated.cif"))
        );
        #[cfg(windows)]
        assert_eq!(
            parse_cli_file_arg("file:///C:/Kullan%C4%B1c%C4%B1lar/%C3%96rnek/6w3k.cif"),
            Some(PathBuf::from("C:/Kullanıcılar/Örnek/6w3k.cif"))
        );
    }

    #[test]
    fn collects_only_existing_allowed_startup_files_bounded() {
        let dir = std::env::temp_dir().join(format!("kite_si_collect_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ok_file = dir.join("ok_input.cif");
        let disallowed_file = dir.join("not_allowed.exe");
        std::fs::write(&ok_file, "data_test\n").unwrap();
        std::fs::write(&disallowed_file, "MZ").unwrap();

        let args = vec![
            "--self-test".to_string(),
            disallowed_file.display().to_string(),
            ok_file.display().to_string(),
        ];
        let found = collect_startup_file_paths(args);
        assert_eq!(found, vec![ok_file.clone()]);

        // Bound to MAX_FORWARDED_FILES even if more are passed
        let many: Vec<PathBuf> = (0..40).map(|_| ok_file.clone()).collect();
        assert_eq!(collect_startup_file_paths(many).len(), MAX_FORWARDED_FILES);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mutual_auth_forward_survives_slow_client_and_rejects_bad_token() {
        let dir = std::env::temp_dir().join(format!("kite_si_ipc_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let rec_path = dir.join("desktop-instance.json");
        let cif_a = dir.join("first.cif");
        let cif_b = dir.join("second.kiteproj");
        std::fs::write(&cif_a, "data_a\n").unwrap();
        std::fs::write(&cif_b, "PKtest\n").unwrap();

        let received = Arc::new(Mutex::new(Vec::<Vec<PathBuf>>::new()));
        let rec_sink = Arc::clone(&received);
        let rec = spawn_single_instance_server(rec_path.clone(), 999_999, move |evt| {
            if let OpenRequestEvent::OpenFiles(paths) = evt {
                rec_sink.lock().unwrap().push(paths);
            }
        })
        .expect("spawn test single-instance server");

        // 1. Slow/stalled client connects and never writes payload
        let addr = SocketAddr::from(([127, 0, 0, 1], rec.port));
        let _stalled = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).unwrap();

        // 2. Wrong token record fails server_proof BEFORE client reveals file list
        let bad_rec_path = dir.join("bad-instance.json");
        write_desktop_instance_file(
            &bad_rec_path,
            &DesktopInstanceRecord {
                pid: rec.pid,
                port: rec.port,
                instance_id: rec.instance_id.clone(),
                token: "wrong_token".to_string(),
            },
        )
        .unwrap();
        let bad_err = forward_once_to_record(&bad_rec_path, std::slice::from_ref(&cif_a)).unwrap_err();
        assert!(bad_err.contains("server proof"), "unexpected error: {bad_err}");

        // 3. Valid forwarding succeeds immediately even with the slow client still open
        forward_once_to_record(&rec_path, &[cif_a.clone(), cif_b.clone()]).expect("valid forward");

        // Wait briefly for worker delivery
        for _ in 0..30 {
            if !received.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let captured = received.lock().unwrap().clone();
        assert_eq!(captured, vec![vec![cif_a, cif_b]]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn desktop_scope_hash_ignores_default_and_isolates_non_default() {
        assert_eq!(scope_hash_for_desktop_name(None), None);
        assert_eq!(scope_hash_for_desktop_name(Some("")), None);
        assert_eq!(scope_hash_for_desktop_name(Some("Default")), None);
        assert_eq!(scope_hash_for_desktop_name(Some("default")), None);

        let a = scope_hash_for_desktop_name(Some("exebox-ABC123")).expect("non-default hash");
        let b = scope_hash_for_desktop_name(Some("EXEBOX-abc123")).expect("case-insensitive hash");
        let c = scope_hash_for_desktop_name(Some("exebox-XYZ999")).expect("distinct hash");
        assert_eq!(a.len(), 12);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }
}
