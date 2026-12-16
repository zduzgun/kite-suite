//! Isolated read-only local CLI provider (`claude -p` / `codex exec`) with recursion & Job guards (`SEC-05`).

use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::{Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use kite_proto::{
    CopilotChatMessage, CopilotModelListReport, CopilotModelOption, CopilotProviderKind,
    CopilotProviderTestReport, CopilotRole, CopilotStreamEvent, DiscoveredCliBinary,
    KiteErrorCode, LocalCliFlavor, LocalCliProviderSettings, StructuredError,
};
use serde_json::Value;

use super::super::prompt::{build_local_cli_prompt, build_system_prompt, parse_local_cli_envelope, LocalCliAction};
use super::{execute_copilot_tool, sanitize_preview, CopilotTurnRuntime};

const LOCAL_CLI_TIMEOUT: Duration = Duration::from_secs(90);
const LOCAL_CLI_TEST_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_LOCAL_CLI_ITERATIONS: usize = 6;
const MAX_CLI_STDOUT_BYTES: usize = 512 * 1024;
const MAX_CLI_STDERR_BYTES: usize = 64 * 1024;

pub const COPILOT_DEPTH_ENV: &str = "KITE_COPILOT_DEPTH";

/// Minimal environment variables forwarded to the isolated CLI subprocess (`KITE_*` strictly excluded).
const SAFE_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "HOME",
    "TMP",
    "TEMP",
    "TMPDIR",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_DATA_HOME",
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "OPENAI_API_KEY",
    "CODEX_HOME",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
];

/// Checks `KITE_COPILOT_DEPTH` to forbid nested Co-Pilot -> CLI -> Co-Pilot recursion loops.
pub fn enforce_recursion_guard() -> Result<(), StructuredError> {
    let depth = env::var(COPILOT_DEPTH_ENV)
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    if depth >= 1 {
        return Err(StructuredError {
            code: KiteErrorCode::PolicyDenied,
            message: format!(
                "Nested local CLI invocation refused ({COPILOT_DEPTH_ENV}={depth}); recursion depth limit reached."
            ),
            field: Some("local_cli".to_string()),
            detail: None,
        });
    }
    Ok(())
}

/// Discovers local `claude` and `codex` CLIs from standard installation directories and `PATH`.
pub fn discover_local_clis() -> Vec<DiscoveredCliBinary> {
    vec![
        discover_one_cli(LocalCliFlavor::Claude),
        discover_one_cli(LocalCliFlavor::Codex),
    ]
}

fn discover_one_cli(flavor: LocalCliFlavor) -> DiscoveredCliBinary {
    let resolved = find_cli_binary(flavor);
    DiscoveredCliBinary {
        flavor,
        available: resolved.is_some(),
        resolved_path: resolved.map(|p| p.display().to_string()),
        version_hint: match flavor {
            LocalCliFlavor::Claude => Some("claude -p (text/tools-disabled)".to_string()),
            LocalCliFlavor::Codex => Some("codex exec --sandbox read-only".to_string()),
        },
    }
}

fn find_cli_binary(flavor: LocalCliFlavor) -> Option<PathBuf> {
    let names: &[&str] = match (flavor, cfg!(windows)) {
        (LocalCliFlavor::Claude, true) => &["claude.exe", "claude.cmd", "claude.bat", "claude"],
        (LocalCliFlavor::Claude, false) => &["claude"],
        (LocalCliFlavor::Codex, true) => &["codex.exe", "codex.cmd", "codex.bat", "codex"],
        (LocalCliFlavor::Codex, false) => &["codex"],
    };

    let mut dirs = standard_cli_dirs();
    if let Some(path_os) = env::var_os("PATH") {
        for dir in env::split_paths(&path_os) {
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
    }

    for dir in dirs {
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }

    #[cfg(windows)]
    if flavor == LocalCliFlavor::Codex {
        if let Some(appx_exe) = find_windows_appx_codex_exe() {
            return Some(appx_exe);
        }
    }
    None
}

#[cfg(windows)]
fn find_windows_appx_codex_exe() -> Option<PathBuf> {
    use core::ffi::c_void;

    type HKey = *mut c_void;
    const HKEY_CURRENT_USER: HKey = (-2_147_483_647_i32 as isize) as HKey;
    const KEY_READ: u32 = 0x0002_0019;
    const ERROR_SUCCESS: i32 = 0;
    const REG_SZ: u32 = 1;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegOpenKeyExW(
            h_key: HKey,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut HKey,
        ) -> i32;
        fn RegEnumKeyExW(
            h_key: HKey,
            dw_index: u32,
            lp_name: *mut u16,
            lpcch_name: *mut u32,
            lp_reserved: *mut u32,
            lp_class: *mut u16,
            lpcch_class: *mut u32,
            lpft_last_write_time: *mut c_void,
        ) -> i32;
        fn RegQueryValueExW(
            h_key: HKey,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegCloseKey(h_key: HKey) -> i32;
    }

    struct RegKeyGuard(HKey);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned registry key handle opened via RegOpenKeyExW.
                unsafe {
                    let _ = RegCloseKey(self.0);
                }
                self.0 = std::ptr::null_mut();
            }
        }
    }

    let subkey: Vec<u16> = "Software\\Classes\\Local Settings\\Software\\Microsoft\\Windows\\CurrentVersion\\AppModel\\Repository\\Packages"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut pkgs_key_raw: HKey = std::ptr::null_mut();
    // SAFETY: NUL-terminated UTF-16 registry path under HKEY_CURRENT_USER.
    if unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            subkey.as_ptr(),
            0,
            KEY_READ,
            &raw mut pkgs_key_raw,
        )
    } != ERROR_SUCCESS
        || pkgs_key_raw.is_null()
    {
        return None;
    }
    let pkgs_key = RegKeyGuard(pkgs_key_raw);

    let val_name: Vec<u16> = "PackageRootFolder"
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut matches: Vec<(String, PathBuf)> = Vec::new();
    let mut idx: u32 = 0;

    loop {
        let mut name_buf = [0u16; 256];
        let mut name_len = name_buf.len() as u32;
        // SAFETY: Stack UTF-16 buffer for enumerated AppModel subkey name.
        let rc = unsafe {
            RegEnumKeyExW(
                pkgs_key.0,
                idx,
                name_buf.as_mut_ptr(),
                &raw mut name_len,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != ERROR_SUCCESS {
            break;
        }
        idx += 1;
        let child_name = String::from_utf16_lossy(&name_buf[..name_len as usize]);
        if !child_name.starts_with("OpenAI.Codex_") {
            continue;
        }
        let child_w: Vec<u16> = child_name
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut child_key_raw: HKey = std::ptr::null_mut();
        // SAFETY: Valid subkey name relative to open Packages key.
        if unsafe {
            RegOpenKeyExW(
                pkgs_key.0,
                child_w.as_ptr(),
                0,
                KEY_READ,
                &raw mut child_key_raw,
            )
        } != ERROR_SUCCESS
            || child_key_raw.is_null()
        {
            continue;
        }
        let child_key = RegKeyGuard(child_key_raw);
        let mut reg_type: u32 = 0;
        let mut data_buf = vec![0u16; 512];
        let mut byte_len = (data_buf.len() * 2) as u32;
        // SAFETY: Aligned UTF-16 buffer cast safely for REG_SZ registry string query.
        let qrc = unsafe {
            RegQueryValueExW(
                child_key.0,
                val_name.as_ptr(),
                std::ptr::null_mut(),
                &raw mut reg_type,
                data_buf.as_mut_ptr().cast::<u8>(),
                &raw mut byte_len,
            )
        };
        if qrc == ERROR_SUCCESS && reg_type == REG_SZ && byte_len >= 2 {
            let wide_len = (byte_len as usize / 2).min(data_buf.len());
            let root_str = String::from_utf16_lossy(&data_buf[..wide_len])
                .trim_end_matches('\0')
                .to_string();
            let exe = PathBuf::from(root_str)
                .join("app")
                .join("resources")
                .join("codex.exe");
            if exe.is_file() {
                matches.push((child_name, exe));
            }
        }
    }

    matches.sort_by(|a, b| b.0.cmp(&a.0));
    matches.into_iter().next().map(|(_, p)| p)
}

fn standard_cli_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    #[cfg(windows)]
    {
        if let Some(up) = env::var_os("USERPROFILE").map(PathBuf::from) {
            dirs.push(up.join(".local").join("bin"));
            dirs.push(up.join(".npm-global"));
        }
        if let Some(appdata) = env::var_os("APPDATA").map(PathBuf::from) {
            dirs.push(appdata.join("npm"));
        }
        if let Some(local) = env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            dirs.push(local.join("Microsoft").join("WinGet").join("Links"));
            dirs.push(local.join("Programs"));
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
            dirs.push(home.join(".local").join("bin"));
            dirs.push(home.join(".npm-global").join("bin"));
        }
        dirs.push(PathBuf::from("/usr/local/bin"));
        dirs.push(PathBuf::from("/opt/homebrew/bin"));
    }
    dirs
}

fn validate_optional_model(raw: Option<&str>) -> Result<Option<String>, StructuredError> {
    let Some(m) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    if m.len() > 96
        || !m
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':' | '/'))
    {
        return Err(StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: "Local CLI model override contains disallowed characters.".to_string(),
            field: Some("model".to_string()),
            detail: None,
        });
    }
    Ok(Some(m.to_string()))
}

fn prepare_isolated_scratch_dir() -> Result<PathBuf, StructuredError> {
    let dir = env::temp_dir().join("kite-copilot-cli-scratch");
    fs::create_dir_all(&dir).map_err(|e| StructuredError {
        code: KiteErrorCode::IoError,
        message: format!("Failed creating isolated Local CLI scratch directory: {e}"),
        field: None,
        detail: None,
    })?;
    Ok(dir)
}

#[cfg(windows)]
mod cli_job {
    use core::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x2000;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub(super) struct CliProcessGuard {
        handle: usize,
    }

    impl CliProcessGuard {
        pub(super) fn attach(child: &Child) -> Self {
            // SAFETY: Standard Win32 Job Object creation ensuring tree teardown on cancel or drop.
            unsafe {
                let handle = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                if !handle.is_null() {
                    let mut info: JobObjectExtendedLimitInformation = std::mem::zeroed();
                    info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                    if SetInformationJobObject(
                        handle,
                        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                        (&raw const info).cast::<c_void>(),
                        std::mem::size_of::<JobObjectExtendedLimitInformation>() as u32,
                    ) != 0
                    {
                        let _ =
                            AssignProcessToJobObject(handle, child.as_raw_handle().cast::<c_void>());
                        return Self {
                            handle: handle as usize,
                        };
                    }
                    CloseHandle(handle);
                }
            }
            Self { handle: 0 }
        }
    }

    impl Drop for CliProcessGuard {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: Owned Win32 Job handle created by CreateJobObjectW.
                unsafe {
                    CloseHandle(self.handle as *mut c_void);
                }
                self.handle = 0;
            }
        }
    }
}

#[cfg(not(windows))]
mod cli_job {
    use std::process::Child;

    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub(super) struct CliProcessGuard {
        pid: i32,
    }

    impl CliProcessGuard {
        pub(super) fn attach(child: &Child) -> Self {
            Self {
                pid: child.id() as i32,
            }
        }
    }

    impl Drop for CliProcessGuard {
        fn drop(&mut self) {
            if self.pid > 0 {
                // SAFETY: Child was spawned in its own process group (`process_group(0)`), so -pid kills its group.
                unsafe {
                    let _ = kill(-self.pid, 9);
                }
            }
        }
    }
}

#[cfg(windows)]
fn resolve_windows_cmd_shim_js(flavor: LocalCliFlavor, bin_path: &Path) -> Option<(PathBuf, PathBuf)> {
    let dir = bin_path.parent()?;
    let rel_js = match flavor {
        LocalCliFlavor::Claude => Path::new("node_modules/@anthropic-ai/claude-code/cli.js"),
        LocalCliFlavor::Codex => Path::new("node_modules/@openai/codex/bin/codex.js"),
    };
    let js_path = dir.join(rel_js);
    if !js_path.is_file() {
        return None;
    }
    let sibling_node = dir.join("node.exe");
    if sibling_node.is_file() {
        return Some((sibling_node, js_path));
    }
    if let Some(path_os) = env::var_os("PATH") {
        for pdir in env::split_paths(&path_os) {
            let cand = pdir.join("node.exe");
            if cand.is_file() {
                return Some((cand, js_path));
            }
        }
    }
    None
}

fn build_cli_command(
    flavor: LocalCliFlavor,
    bin_path: &Path,
    model: Option<&str>,
    scratch_dir: &Path,
) -> Command {
    let fixed_args: Vec<String> = match flavor {
        LocalCliFlavor::Claude => {
            let mut v = vec![
                "-p".to_string(),
                "--tools".to_string(),
                "".to_string(),
                "--no-session-persistence".to_string(),
                "--output-format".to_string(),
                "text".to_string(),
            ];
            if let Some(m) = model {
                v.push("--model".to_string());
                v.push(m.to_string());
            }
            v
        }
        LocalCliFlavor::Codex => {
            let mut v = vec![
                "exec".to_string(),
                "--sandbox".to_string(),
                "read-only".to_string(),
                "--ephemeral".to_string(),
                "--skip-git-repo-check".to_string(),
            ];
            if let Some(m) = model {
                v.push("-m".to_string());
                v.push(m.to_string());
            }
            v.push("-".to_string());
            v
        }
    };

    #[cfg(windows)]
    let mut cmd = {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;

        let is_batch = bin_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat"));
        let mut c = if is_batch {
            if let Some((node_exe, cli_js)) = resolve_windows_cmd_shim_js(flavor, bin_path) {
                let mut nc = Command::new(node_exe);
                nc.arg(cli_js);
                nc.args(&fixed_args);
                nc
            } else {
                let mut cc = Command::new("cmd.exe");
                let mut all = vec![
                    "/d".to_string(),
                    "/c".to_string(),
                    bin_path.to_string_lossy().to_string(),
                ];
                all.extend(fixed_args);
                cc.args(&all);
                cc
            }
        } else {
            let mut ec = Command::new(bin_path);
            ec.args(&fixed_args);
            ec
        };
        c.creation_flags(CREATE_NO_WINDOW);
        c
    };

    #[cfg(not(windows))]
    let mut cmd = {
        use std::os::unix::process::CommandExt;
        let mut c = Command::new(bin_path);
        c.args(&fixed_args);
        c.process_group(0);
        c
    };

    cmd.current_dir(scratch_dir);
    cmd.env_clear();
    for key in SAFE_ENV_ALLOWLIST {
        if let Some(val) = env::var_os(key) {
            cmd.env(key, val);
        }
    }
    cmd.env(COPILOT_DEPTH_ENV, "1");
    cmd.env("NO_COLOR", "1");
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd
}

async fn invoke_local_cli_once(
    flavor: LocalCliFlavor,
    bin_path: &Path,
    model: Option<&str>,
    prompt: &str,
    timeout: Duration,
    cancelled: &AtomicBool,
) -> Result<String, StructuredError> {
    enforce_recursion_guard()?;
    let scratch = prepare_isolated_scratch_dir()?;
    let mut cmd = build_cli_command(flavor, bin_path, model, &scratch);
    let prompt_bytes = prompt.as_bytes().to_vec();

    // Cancel flag shared between async turn cancel and blocking supervisor thread.
    let local_cancel = std::sync::Arc::new(AtomicBool::new(cancelled.load(Ordering::Relaxed)));
    let cancel_probe = std::sync::Arc::clone(&local_cancel);
    let cancel_check = || cancelled.load(Ordering::Relaxed);

    let mut handle = tokio::task::spawn_blocking(move || -> Result<String, StructuredError> {
        let mut child = cmd.spawn().map_err(|e| StructuredError {
            code: KiteErrorCode::UnavailableKiteBinary,
            message: format!("Failed starting local CLI ({:?}): {e}", flavor),
            field: None,
            detail: None,
        })?;
        let _job_guard = cli_job::CliProcessGuard::attach(&child);

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&prompt_bytes);
        }

        let out_pipe = child.stdout.take();
        let err_pipe = child.stderr.take();
        let out_t = std::thread::spawn(move || read_capped_stream(out_pipe, MAX_CLI_STDOUT_BYTES));
        let err_t = std::thread::spawn(move || read_capped_stream(err_pipe, MAX_CLI_STDERR_BYTES));

        let deadline = Instant::now() + timeout;
        let status = loop {
            if cancel_probe.load(Ordering::Relaxed) {
                reap_child(&mut child);
                drop(_job_guard);
                return Err(StructuredError {
                    code: KiteErrorCode::BatchCancelled,
                    message: "Local CLI invocation cancelled.".to_string(),
                    field: None,
                    detail: None,
                });
            }
            if Instant::now() >= deadline {
                reap_child(&mut child);
                drop(_job_guard);
                return Err(StructuredError {
                    code: KiteErrorCode::ExternalBinaryFailed,
                    message: format!("Local CLI timed out after {}s.", timeout.as_secs()),
                    field: None,
                    detail: None,
                });
            }
            match child.try_wait() {
                Ok(Some(st)) => break st,
                Ok(None) => std::thread::sleep(Duration::from_millis(80)),
                Err(e) => {
                    reap_child(&mut child);
                    return Err(StructuredError {
                        code: KiteErrorCode::ExternalBinaryFailed,
                        message: format!("Failed waiting on local CLI process: {e}"),
                        field: None,
                        detail: None,
                    });
                }
            }
        };

        let stdout_bytes = out_t.join().unwrap_or_default();
        let stderr_bytes = err_t.join().unwrap_or_default();
        if !status.success() {
            let err_txt = sanitize_preview(&String::from_utf8_lossy(&stderr_bytes), 320);
            return Err(StructuredError {
                code: KiteErrorCode::ExternalBinaryFailed,
                message: if err_txt.is_empty() {
                    format!("Local CLI exited with status {status}.")
                } else {
                    format!("Local CLI failed ({status}): {err_txt}")
                },
                field: None,
                detail: None,
            });
        }
        Ok(String::from_utf8_lossy(&stdout_bytes).trim().to_string())
    });

    let poll_cancel = tokio::time::sleep(Duration::from_millis(80));
    tokio::pin!(poll_cancel);
    loop {
        if cancel_check() {
            local_cancel.store(true, Ordering::Relaxed);
        }
        tokio::select! {
            res = &mut handle => {
                return res.map_err(|e| StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("Local CLI task join error: {e}"),
                    field: None,
                    detail: None,
                })?;
            }
            _ = &mut poll_cancel => {
                if cancel_check() {
                    local_cancel.store(true, Ordering::Relaxed);
                }
                poll_cancel.as_mut().reset(tokio::time::Instant::now() + Duration::from_millis(80));
            }
        }
    }
}

fn reap_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn read_capped_stream<R: Read>(mut pipe: Option<R>, max_bytes: usize) -> Vec<u8> {
    let Some(ref mut reader) = pipe else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < max_bytes {
                    let take = n.min(max_bytes - out.len());
                    out.extend_from_slice(&buf[..take]);
                }
            }
            Err(_) => break,
        }
    }
    out
}

pub async fn run_turn(
    settings: &LocalCliProviderSettings,
    history: &[CopilotChatMessage],
    user_prompt: &str,
    runtime: &CopilotTurnRuntime<'_>,
) -> Result<String, StructuredError> {
    enforce_recursion_guard()?;
    let model = validate_optional_model(settings.model.as_deref())?;
    let bin_path = find_cli_binary(settings.flavor).ok_or_else(|| StructuredError {
        code: KiteErrorCode::UnavailableKiteBinary,
        message: format!(
            "Local CLI binary for {:?} was not found on PATH or standard user install folders.",
            settings.flavor
        ),
        field: Some("local_cli".to_string()),
        detail: None,
    })?;

    let history_lines = history
        .iter()
        .rev()
        .take(10)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|m| {
            let who = match m.role {
                CopilotRole::User => "User",
                CopilotRole::Assistant => "Assistant",
            };
            format!("{who}: {}", sanitize_preview(&m.content, 400))
        })
        .collect::<Vec<_>>()
        .join("\n");

    let mut tool_trace = String::new();
    let system_prompt = build_system_prompt(runtime.broker, runtime.granted_paths);

    for iter in 0..MAX_LOCAL_CLI_ITERATIONS {
        if runtime.is_cancelled() {
            return Err(StructuredError {
                code: KiteErrorCode::BatchCancelled,
                message: "Co-Pilot turn cancelled.".to_string(),
                field: None,
                detail: None,
            });
        }

        let prompt = build_local_cli_prompt(
            &system_prompt,
            &history_lines,
            if tool_trace.is_empty() {
                "(none yet)"
            } else {
                &tool_trace
            },
            user_prompt,
        );

        let raw = invoke_local_cli_once(
            settings.flavor,
            &bin_path,
            model.as_deref(),
            &prompt,
            LOCAL_CLI_TIMEOUT,
            runtime.cancelled,
        )
        .await?;

        match parse_local_cli_envelope(&raw) {
            LocalCliAction::CallTools(calls) => {
                for (idx, call) in calls.into_iter().enumerate() {
                    let call_id = format!("cli_{iter}_{idx}");
                    let (tool_out, _is_err) =
                        execute_copilot_tool(runtime, &call_id, &call.tool, call.arguments).await?;
                    let res_json =
                        serde_json::to_string(&tool_out).unwrap_or_else(|_| "{}".to_string());
                    tool_trace.push_str(&format!("- {} => {}\n", call.tool, res_json));
                }
            }
            LocalCliAction::FinalReply(reply) => {
                let text = if reply.trim().is_empty() {
                    "(Empty response from local CLI.)".to_string()
                } else {
                    reply
                };
                runtime.emit_event(CopilotStreamEvent::AssistantMessage {
                    turn_id: runtime.turn_id.to_string(),
                    text: text.clone(),
                });
                return Ok(text);
            }
        }
    }

    Ok("(Local CLI stopped after maximum tool rounds.)".to_string())
}

pub async fn test_connection(
    settings: &LocalCliProviderSettings,
) -> Result<CopilotProviderTestReport, StructuredError> {
    enforce_recursion_guard()?;
    let model = validate_optional_model(settings.model.as_deref())?;
    let bin_path = find_cli_binary(settings.flavor).ok_or_else(|| StructuredError {
        code: KiteErrorCode::UnavailableKiteBinary,
        message: format!(
            "Local CLI binary for {:?} was not found on PATH or standard install folders.",
            settings.flavor
        ),
        field: Some("local_cli".to_string()),
        detail: None,
    })?;

    let started = Instant::now();
    let cancel = AtomicBool::new(false);
    let reply = invoke_local_cli_once(
        settings.flavor,
        &bin_path,
        model.as_deref(),
        "Reply with STRICT JSON ONLY: {\"action\":\"final\",\"reply\":\"OK\"}",
        LOCAL_CLI_TEST_TIMEOUT,
        &cancel,
    )
    .await?;
    let latency_ms = started.elapsed().as_millis() as u64;
    let parsed_reply = match parse_local_cli_envelope(&reply) {
        LocalCliAction::FinalReply(r) => r,
        LocalCliAction::CallTools(_) => reply,
    };

    Ok(CopilotProviderTestReport {
        ok: true,
        provider: CopilotProviderKind::LocalCli,
        model: model.unwrap_or_else(|| format!("{:?} default", settings.flavor)),
        latency_ms,
        message: format!(
            "CLI {} responded ({})",
            bin_path.display(),
            sanitize_preview(parsed_reply.trim(), 60)
        ),
    })
}

fn user_home_dir() -> Option<PathBuf> {
    env::var_os("USERPROFILE")
        .or_else(|| env::var_os("HOME"))
        .map(PathBuf::from)
}

fn read_claude_default_model() -> Option<String> {
    let settings_path = user_home_dir()?.join(".claude").join("settings.json");
    let meta = fs::metadata(&settings_path).ok()?;
    if meta.len() > 256 * 1024 {
        return None;
    }
    let raw = fs::read(&settings_path).ok()?;
    let val: Value = serde_json::from_slice(&raw).ok()?;
    val.get("model")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn read_codex_default_model(codex_home: &Path) -> Option<String> {
    let cfg_path = codex_home.join("config.toml");
    let meta = fs::metadata(&cfg_path).ok()?;
    if meta.len() > 256 * 1024 {
        return None;
    }
    let text = fs::read_to_string(&cfg_path).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            break;
        }
        if let Some(after) = trimmed.strip_prefix("model") {
            let rest = after.trim_start();
            if let Some(val_part) = rest.strip_prefix('=') {
                let raw_val = val_part.split('#').next().unwrap_or("").trim();
                let cleaned = raw_val.trim_matches(['"', '\'']).trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

pub fn list_models(flavor: LocalCliFlavor) -> Result<CopilotModelListReport, StructuredError> {
    match flavor {
        LocalCliFlavor::Claude => {
            let cfg_model = read_claude_default_model();
            let default_label = match cfg_model {
                Some(ref m) => format!("CLI Default ({m})"),
                None => "CLI Default (Recommended)".to_string(),
            };
            let models = vec![
                CopilotModelOption {
                    id: String::new(),
                    label: default_label,
                    created_hint: None,
                },
                CopilotModelOption {
                    id: "sonnet".to_string(),
                    label: "sonnet (Latest Claude Sonnet)".to_string(),
                    created_hint: None,
                },
                CopilotModelOption {
                    id: "opus".to_string(),
                    label: "opus (Latest Claude Opus)".to_string(),
                    created_hint: None,
                },
                CopilotModelOption {
                    id: "haiku".to_string(),
                    label: "haiku (Latest Claude Haiku)".to_string(),
                    created_hint: None,
                },
                CopilotModelOption {
                    id: "fable".to_string(),
                    label: "fable (Claude Fable)".to_string(),
                    created_hint: None,
                },
            ];
            Ok(CopilotModelListReport {
                provider: CopilotProviderKind::LocalCli,
                models,
                recommended_model: Some(String::new()),
                source: "Claude Code CLI".to_string(),
            })
        }
        LocalCliFlavor::Codex => {
            let codex_home = env::var_os("CODEX_HOME")
                .map(PathBuf::from)
                .or_else(|| user_home_dir().map(|h| h.join(".codex")));
            let cfg_model = codex_home.as_deref().and_then(read_codex_default_model);
            let default_label = match cfg_model {
                Some(ref m) => format!("CLI Default ({m})"),
                None => "CLI Default (config.toml)".to_string(),
            };
            let mut models = vec![CopilotModelOption {
                id: String::new(),
                label: default_label,
                created_hint: None,
            }];

            let mut loaded_from_cache = false;
            if let Some(ref home_dir) = codex_home {
                let cache_path = home_dir.join("models_cache.json");
                if let Ok(meta) = fs::metadata(&cache_path) {
                    if meta.len() <= 4 * 1024 * 1024 {
                        if let Ok(bytes) = fs::read(&cache_path) {
                            if let Ok(val) = serde_json::from_slice::<Value>(&bytes) {
                                if let Some(arr) = val.get("models").and_then(|v| v.as_array()) {
                                    let mut ranked: Vec<(u64, usize, CopilotModelOption)> =
                                        Vec::new();
                                    let mut seen = HashSet::new();
                                    for (idx, item) in arr.iter().enumerate() {
                                        let visibility = item
                                            .get("visibility")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or("list");
                                        if visibility == "hide" {
                                            continue;
                                        }
                                        let Some(slug) = item
                                            .get("slug")
                                            .and_then(|v| v.as_str())
                                            .map(str::trim)
                                            .filter(|s| !s.is_empty())
                                            .map(str::to_string)
                                        else {
                                            continue;
                                        };
                                        if !seen.insert(slug.clone()) {
                                            continue;
                                        }
                                        let display_name = item
                                            .get("display_name")
                                            .and_then(|v| v.as_str())
                                            .map(str::trim)
                                            .filter(|s| !s.is_empty());
                                        let label = match display_name {
                                            Some(dn) if dn != slug => format!("{dn} ({slug})"),
                                            _ => slug.clone(),
                                        };
                                        let prio = item
                                            .get("priority")
                                            .and_then(|v| v.as_u64())
                                            .unwrap_or(u64::MAX);
                                        ranked.push((
                                            prio,
                                            idx,
                                            CopilotModelOption {
                                                id: slug,
                                                label,
                                                created_hint: None,
                                            },
                                        ));
                                    }
                                    ranked.sort_by(|a, b| {
                                        a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                                    });
                                    for (_, _, opt) in ranked.into_iter().take(30) {
                                        models.push(opt);
                                    }
                                    loaded_from_cache = models.len() > 1;
                                }
                            }
                        }
                    }
                }
            }

            if !loaded_from_cache {
                models.push(CopilotModelOption {
                    id: "gpt-5.4".to_string(),
                    label: "GPT-5.4 (gpt-5.4)".to_string(),
                    created_hint: None,
                });
                models.push(CopilotModelOption {
                    id: "o3".to_string(),
                    label: "o3".to_string(),
                    created_hint: None,
                });
            }

            Ok(CopilotModelListReport {
                provider: CopilotProviderKind::LocalCli,
                models,
                recommended_model: Some(String::new()),
                source: if loaded_from_cache {
                    "Codex CLI models_cache".to_string()
                } else {
                    "Codex CLI".to_string()
                },
            })
        }
    }
}
