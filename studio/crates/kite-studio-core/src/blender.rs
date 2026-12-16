//! External Blender (`Cycles` / `EEVEE`) discovery, staging, Python bridge generation, and runner.
//!
//! Arm's-Length Declarative Protocol Contract (R1-R7):
//! - R1: No executable Python/OSL/pickle/driver code crosses the process boundary.
//! - R2: No raw `bpy` / `ShaderNode*` / RNA paths cross IPC; LookRecipe carries `{id, params}`.
//! - R3: No generic `bpy` RPC or shared-memory linking; communication uses OS pipes and files only.
//! - R4: Dynamic code evaluation (`exec`, `eval`, `compile`, `importlib`, `--python-expr`) is forbidden.
//! - R5: Closed manifest schema; output paths stay inside job directories; executable/script paths come only from local config or env.
//! - R6: The `Apache-2.0 OR MIT` bridge script stays byte-identical across all editions.
//! - R7: Generated `.blend` files contain pure scene/shader/camera data without embedded scripts, drivers, or handlers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use kite_proto::{
    BlenderBinaryCandidate, BlenderBridgeScriptInfo, BlenderCapabilities, BlenderLaunchMode,
    BlenderOutputFormat, BlenderRenderEngine, BlenderRenderProgress, BlenderRenderResult,
    BlenderSceneManifest, StagedBlenderScene,
};
use serde::Serialize;

use crate::{CoreError, StudioCore};

const MAX_STAGE_BYTES: usize = 256 * 1024 * 1024;
const MAX_STAGED_DIRS: usize = 12;
const MAX_CACHED_OUTPUTS: usize = 32;
const MAX_LIVE_OUTPUTS: usize = 6;
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const HELLO_PROBE_TIMEOUT: Duration = Duration::from_secs(12);
const WORKER_STARTUP_TIMEOUT: Duration = Duration::from_secs(35);
const STDERR_DIAG_LIMIT: usize = 16 * 1024;

#[derive(Debug, Clone)]
struct CachedRenderOutput {
    stage_id: String,
    filename: String,
    mime_type: String,
    bytes: Vec<u8>,
}

struct PersistentBlenderWorker {
    stage_id: String,
    blender_path: String,
    blender_version: Option<String>,
    scene_dir: PathBuf,
    glb_path: PathBuf,
    base_blend_cached: bool,
    child: Child,
    _job: Option<crate::runtime::process::JobObjectGuard>,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    _stderr_handle: Option<std::thread::JoinHandle<String>>,
}

impl Drop for PersistentBlenderWorker {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, r#"{{"op":"quit"}}"#);
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct LiveWorkerSlot(Mutex<Option<PersistentBlenderWorker>>);

impl std::fmt::Debug for LiveWorkerSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let active = self.0.lock().ok().is_some_and(|g| g.is_some());
        f.debug_struct("LiveWorkerSlot")
            .field("active", &active)
            .finish()
    }
}

#[derive(Debug, Default)]
pub struct BlenderBridgeState {
    stage_seq: AtomicU64,
    render_seq: AtomicU64,
    live_req_seq: AtomicU64,
    staged_dirs: RwLock<BTreeMap<String, PathBuf>>,
    render_outputs: RwLock<BTreeMap<String, CachedRenderOutput>>,
    live_outputs: RwLock<BTreeMap<String, CachedRenderOutput>>,
    cancel_requested: AtomicBool,
    active_child_pid: Mutex<Option<u32>>,
    probe_cache: Mutex<BTreeMap<PathBuf, (u128, Option<String>)>>,
    hello_cache: Mutex<BTreeMap<PathBuf, (u128, Option<serde_json::Value>)>>,
    live_worker: LiveWorkerSlot,
}

impl BlenderBridgeState {
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug, Serialize)]
struct BridgeRuntimeManifest<'a> {
    #[serde(flatten)]
    scene: &'a BlenderSceneManifest,
    glb_path: String,
    base_blend_path: String,
    use_cached_base_blend: bool,
    blend_path: String,
    output_png_path: String,
    output_exr_path: String,
}

#[derive(Debug, serde::Deserialize)]
struct BridgeMetaLine {
    engine_used: String,
    #[serde(default)]
    blender_version: Option<String>,
    #[serde(default)]
    base_blend_cached: bool,
}

pub const BLENDER_INTRO_CURRENT_VERSION: u32 = 1;
pub const BLENDER_BRIDGE_PY: &str = include_str!("../scripts/kite_blender_bridge.py");

/// Default local user preferences JSON path (`preferences.json`) outside cloud-synced repos.
pub fn default_user_prefs_path() -> PathBuf {
    if let Ok(ovr) = std::env::var("KITE_USER_PREFS_PATH") {
        let trimmed = ovr.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(windows)]
    {
        for key in ["LOCALAPPDATA", "APPDATA"] {
            if let Ok(base) = std::env::var(key) {
                let trimmed = base.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed)
                        .join("KITE-Studio")
                        .join("preferences.json");
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("Library")
                    .join("Application Support")
                    .join("KITE-Studio")
                    .join("preferences.json");
            }
        }
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join("kite-studio")
                    .join("preferences.json");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed)
                    .join(".config")
                    .join("kite-studio")
                    .join("preferences.json");
            }
        }
    }
    std::env::temp_dir().join("kite-studio-preferences.json")
}

fn resolve_bridge_script_with_override(
    env_override: Option<&str>,
    bundled: Option<&Path>,
    fallback_dir: Option<&Path>,
) -> Result<(PathBuf, String), CoreError> {
    if let Some(raw) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        let cand = PathBuf::from(raw);
        let is_py = cand
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("py"));
        if !cand.is_file() || !is_py {
            return Err(CoreError::InvalidDockingConfig {
                field: "KITE_BLENDER_BRIDGE_PATH".to_string(),
                reason: format!(
                    "KITE_BLENDER_BRIDGE_PATH must point to an existing .py file, got {:?}",
                    raw
                ),
            });
        }
        let resolved = fs::canonicalize(&cand).unwrap_or(cand);
        return Ok((resolved, "env:KITE_BLENDER_BRIDGE_PATH".to_string()));
    }

    if let Some(res_path) = bundled.filter(|p| p.is_file()) {
        let resolved = fs::canonicalize(res_path).unwrap_or_else(|_| res_path.to_path_buf());
        return Ok((resolved, "bundled_resource".to_string()));
    }

    let dir = fallback_dir
        .map(PathBuf::from)
        .unwrap_or_else(blender_stage_root);
    let script_path = dir.join("kite_blender_bridge.py");
    if fallback_dir.is_some() {
        fs::create_dir_all(&dir).map_err(|source| CoreError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        fs::write(&script_path, BLENDER_BRIDGE_PY).map_err(|source| CoreError::Io {
            path: script_path.display().to_string(),
            source,
        })?;
    }
    Ok((script_path, "embedded_fallback".to_string()))
}

use crate::runtime::process::JobObjectGuard;

pub(crate) fn clean_blender_display_path(path: &Path) -> String {
    let raw = path.display().to_string();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        raw
    }
}

fn validate_stage_id(raw: &str) -> Result<String, CoreError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(CoreError::InvalidDockingConfig {
            field: "stage_id".to_string(),
            reason: format!("invalid Blender stage identifier {raw:?}"),
        });
    }
    Ok(trimmed.to_string())
}

fn resolve_executable_candidate(raw_path: &Path) -> Option<PathBuf> {
    if raw_path.is_file() {
        return Some(raw_path.to_path_buf());
    }
    if raw_path.is_dir() {
        #[cfg(target_os = "macos")]
        {
            let mac_bin = raw_path.join("Contents").join("MacOS").join("Blender");
            if mac_bin.is_file() {
                return Some(mac_bin);
            }
        }
        for name in ["blender.exe", "blender", "Blender"] {
            let cand = raw_path.join(name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

pub(crate) fn parse_version_tuple(label: &str) -> Vec<u32> {
    label
        .split(|c: char| !c.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .filter_map(|part| part.parse::<u32>().ok())
        .collect()
}

pub(crate) fn sort_versioned_dirs_desc(dirs: &mut [PathBuf]) {
    dirs.sort_by(|a, b| {
        let va = parse_version_tuple(a.file_name().and_then(|s| s.to_str()).unwrap_or_default());
        let vb = parse_version_tuple(b.file_name().and_then(|s| s.to_str()).unwrap_or_default());
        vb.cmp(&va).then_with(|| b.cmp(a))
    });
}

pub(crate) fn parse_blender_version_line(output: &str) -> Option<String> {
    for line in output.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Blender ") {
            let ver_token = rest.split_whitespace().next().unwrap_or("").trim();
            if !ver_token.is_empty() && ver_token.chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                return Some(format!("Blender {ver_token}"));
            }
        }
    }
    None
}

pub(crate) fn parse_blender_progress_line(line: &str) -> Option<(u8, Option<u32>, Option<u32>, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(idx) = trimmed.find("Sample ") {
        let rest = &trimmed[idx + "Sample ".len()..];
        let token = rest.split([' ', '|', ',']).next().unwrap_or("");
        if let Some((cur_s, tot_s)) = token.split_once('/') {
            if let (Ok(cur), Ok(tot)) = (cur_s.trim().parse::<u32>(), tot_s.trim().parse::<u32>()) {
                if tot > 0 {
                    let frac = (cur.min(tot) as f64) / (tot as f64);
                    let pct = (12.0 + frac * 80.0).round().clamp(12.0, 92.0) as u8;
                    return Some((pct, Some(cur), Some(tot), format!("Sample {cur}/{tot}")));
                }
            }
        }
    }

    if let Some(idx) = trimmed.find("Rendering ") {
        let rest = &trimmed[idx + "Rendering ".len()..];
        if let Some(samples_pos) = rest.find(" samples") {
            let mid = &rest[..samples_pos];
            if let Some((cur_s, tot_s)) = mid.split_once('/') {
                if let (Ok(cur), Ok(tot)) = (cur_s.trim().parse::<u32>(), tot_s.trim().parse::<u32>())
                {
                    if tot > 0 {
                        let frac = (cur.min(tot) as f64) / (tot as f64);
                        let pct = (12.0 + frac * 80.0).round().clamp(12.0, 92.0) as u8;
                        return Some((
                            pct,
                            Some(cur),
                            Some(tot),
                            format!("Rendering {cur}/{tot} samples"),
                        ));
                    }
                }
            }
        }
    }

    if trimmed.contains("Denoising") {
        return Some((95, None, None, "Denoising render output".to_string()));
    }
    if trimmed.starts_with("Saved:") {
        return Some((99, None, None, "Saved PNG output".to_string()));
    }

    None
}

fn append_diag_capped(buf: &mut String, chunk: &str) {
    if buf.len() >= STDERR_DIAG_LIMIT {
        let drain_target = buf.len() - STDERR_DIAG_LIMIT / 2;
        if let Some((cut, _)) = buf.char_indices().find(|(i, _)| *i >= drain_target) {
            buf.drain(..cut);
        }
    }
    buf.push_str(chunk);
}

fn configure_background_command(bin: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn modified_nanos(path: &Path) -> u128 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn probe_blender_version(state: &BlenderBridgeState, bin: &Path) -> Option<String> {
    let canon = fs::canonicalize(bin).unwrap_or_else(|_| bin.to_path_buf());
    let mtime = modified_nanos(&canon);
    if let Ok(cache) = state.probe_cache.lock() {
        if let Some((cached_mtime, cached_ver)) = cache.get(&canon) {
            if *cached_mtime == mtime {
                return cached_ver.clone();
            }
        }
    }

    let mut cmd = configure_background_command(bin);
    cmd.arg("--version")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => return None,
    };

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.read_to_string(&mut s);
        }
        s
    });
    let err_handle = std::thread::spawn(move || {
        let mut s = String::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.read_to_string(&mut s);
        }
        s
    });

    let start = Instant::now();
    let exited_ok = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) => {
                if start.elapsed() >= PROBE_TIMEOUT {
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
                std::thread::sleep(Duration::from_millis(30));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break false;
            }
        }
    };

    let stdout_text = out_handle.join().unwrap_or_default();
    let stderr_text = err_handle.join().unwrap_or_default();
    let version = if exited_ok {
        parse_blender_version_line(&stdout_text).or_else(|| parse_blender_version_line(&stderr_text))
    } else {
        None
    };

    if let Ok(mut cache) = state.probe_cache.lock() {
        cache.insert(canon, (mtime, version.clone()));
    }
    version
}

fn scan_blender_foundation_root(root: &Path, out: &mut Vec<PathBuf>) {
    if !root.is_dir() {
        return;
    }
    let direct = root.join("blender.exe");
    if direct.is_file() {
        out.push(direct);
    }
    let mut subdirs: Vec<PathBuf> = fs::read_dir(root)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    sort_versioned_dirs_desc(&mut subdirs);
    for dir in subdirs {
        let exe = dir.join("blender.exe");
        if exe.is_file() {
            out.push(exe);
        }
    }
}

fn collect_standard_blender_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();

    #[cfg(windows)]
    {
        for env_key in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
            if let Ok(base) = std::env::var(env_key) {
                scan_blender_foundation_root(&Path::new(&base).join("Blender Foundation"), &mut out);
            }
        }
        scan_blender_foundation_root(
            Path::new(r"C:\Program Files\Blender Foundation"),
            &mut out,
        );
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            scan_blender_foundation_root(
                &Path::new(&local_app)
                    .join("Programs")
                    .join("Blender Foundation"),
                &mut out,
            );
        }
        let steam = PathBuf::from(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe");
        if steam.is_file() {
            out.push(steam);
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let scoop = PathBuf::from(profile)
                .join("scoop")
                .join("apps")
                .join("blender")
                .join("current")
                .join("blender.exe");
            if scoop.is_file() {
                out.push(scoop);
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        let mut search_roots = vec![PathBuf::from("/Applications")];
        if let Ok(home) = std::env::var("HOME") {
            search_roots.push(PathBuf::from(home).join("Applications"));
        }
        for root in search_roots {
            let mut apps: Vec<PathBuf> = fs::read_dir(&root)
                .ok()
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|entry| entry.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|name| name.starts_with("Blender") && name.ends_with(".app"))
                })
                .collect();
            sort_versioned_dirs_desc(&mut apps);
            for app in apps {
                let bin = app.join("Contents").join("MacOS").join("Blender");
                if bin.is_file() {
                    out.push(bin);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    {
        for path in [
            "/usr/bin/blender",
            "/usr/local/bin/blender",
            "/snap/bin/blender",
            "/opt/blender/blender",
        ] {
            let p = PathBuf::from(path);
            if p.is_file() {
                out.push(p);
            }
        }
        let is_wsl = std::env::var_os("WSL_DISTRO_NAME").is_some()
            || fs::read_to_string("/proc/version")
                .map(|v| {
                    let low = v.to_ascii_lowercase();
                    low.contains("microsoft") || low.contains("wsl")
                })
                .unwrap_or(false);
        if is_wsl {
            scan_blender_foundation_root(
                Path::new("/mnt/c/Program Files/Blender Foundation"),
                &mut out,
            );
        }
    }

    out
}

fn collect_path_blenders() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(path_var) = std::env::var_os("PATH") else {
        return out;
    };
    #[cfg(windows)]
    let names = ["blender.exe", "blender"];
    #[cfg(not(windows))]
    let names = ["blender"];

    for dir in std::env::split_paths(&path_var) {
        if !dir.is_dir() {
            continue;
        }
        for name in names {
            let cand = dir.join(name);
            if cand.is_file() {
                out.push(cand);
            }
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn to_blender_host_path(blender_bin: &str, local_path: &Path) -> String {
    let low = blender_bin.to_ascii_lowercase();
    if low.starts_with("/mnt/") && low.ends_with(".exe") {
        if let Ok(output) = Command::new("wslpath").arg("-w").arg(local_path).output() {
            if output.status.success() {
                let converted = String::from_utf8_lossy(&output.stdout).trim().to_string();
                if !converted.is_empty() {
                    return converted;
                }
            }
        }
    }
    local_path.display().to_string()
}

#[cfg(not(target_os = "linux"))]
fn to_blender_host_path(_blender_bin: &str, local_path: &Path) -> String {
    clean_blender_display_path(local_path)
}

fn blender_version_slug(version_label: Option<&str>) -> String {
    let nums = version_label.map(parse_version_tuple).unwrap_or_default();
    if nums.len() >= 2 {
        format!("{}_{}", nums[0], nums[1])
    } else if nums.len() == 1 {
        format!("{}_0", nums[0])
    } else {
        "default".to_string()
    }
}

fn blender_stage_root() -> PathBuf {
    std::env::temp_dir().join("kite-studio-blender")
}

fn prune_old_stages(
    staged_dirs: &mut BTreeMap<String, PathBuf>,
    protected_stages: &BTreeSet<String>,
) {
    while staged_dirs.len() > MAX_STAGED_DIRS {
        let Some(victim_key) = staged_dirs
            .keys()
            .find(|k| !protected_stages.contains(*k))
            .cloned()
        else {
            break;
        };
        if let Some(dir) = staged_dirs.remove(&victim_key) {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn validate_render_manifest(manifest: &BlenderSceneManifest) -> Result<(), CoreError> {
    if !(128..=7680).contains(&manifest.width) || !(128..=4320).contains(&manifest.height) {
        return Err(CoreError::InvalidDockingConfig {
            field: "resolution".to_string(),
            reason: format!(
                "Blender resolution must fit 128..=7680 x 128..=4320, got {}x{}",
                manifest.width, manifest.height
            ),
        });
    }
    if !(1..=4096).contains(&manifest.samples) {
        return Err(CoreError::InvalidDockingConfig {
            field: "samples".to_string(),
            reason: format!("Blender samples must be in 1..=4096, got {}", manifest.samples),
        });
    }
    Ok(())
}

impl StudioCore {
    /// Discovers external Blender executables (`override` -> `BLENDER_BIN_PATH` -> platform defaults -> `PATH`).
    pub fn discover_blender_capabilities(
        &self,
        override_path: Option<&str>,
    ) -> BlenderCapabilities {
        let env_override_set = std::env::var("BLENDER_BIN_PATH")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);

        let mut seen = BTreeSet::<String>::new();
        let mut raw_candidates: Vec<(PathBuf, String)> = Vec::new();

        let mut push_unique = |path: PathBuf, source: &str| {
            let Some(exe) = resolve_executable_candidate(&path) else {
                return;
            };
            let canon = fs::canonicalize(&exe).unwrap_or_else(|_| exe.clone());
            let key = clean_blender_display_path(&canon).to_ascii_lowercase();
            if seen.insert(key) {
                raw_candidates.push((exe, source.to_string()));
            }
        };

        if let Some(ovr) = override_path.map(str::trim).filter(|s| !s.is_empty()) {
            push_unique(PathBuf::from(ovr), "override");
        }
        if let Ok(env_val) = std::env::var("BLENDER_BIN_PATH") {
            let trimmed = env_val.trim();
            if !trimmed.is_empty() {
                push_unique(PathBuf::from(trimmed), "env:BLENDER_BIN_PATH");
            }
        }
        for path in collect_standard_blender_paths() {
            push_unique(path, "standard");
        }
        for path in collect_path_blenders() {
            push_unique(path, "PATH");
        }

        let mut candidates = Vec::with_capacity(raw_candidates.len());
        for (exe, source) in raw_candidates {
            let version = probe_blender_version(&self.blender_state, &exe);
            candidates.push(BlenderBinaryCandidate {
                path: clean_blender_display_path(&exe),
                version,
                source,
            });
        }

        let resolved = candidates
            .iter()
            .find(|c| c.version.is_some())
            .or_else(|| candidates.first());

        let cached_hello = resolved.and_then(|c| {
            let canon = fs::canonicalize(&c.path).unwrap_or_else(|_| PathBuf::from(&c.path));
            let mtime = modified_nanos(&canon);
            self.blender_state
                .hello_cache
                .lock()
                .ok()
                .and_then(|map| {
                    map.get(&canon)
                        .and_then(|(m, val)| (*m == mtime).then(|| val.clone()).flatten())
                })
        });

        let env_bridge = std::env::var("KITE_BLENDER_BRIDGE_PATH").ok();
        let (bridge_script_source, bridge_script_path) =
            match resolve_bridge_script_with_override(
                env_bridge.as_deref(),
                self.bundled_bridge_script(),
                None,
            ) {
                Ok((p, src)) => (Some(src), Some(clean_blender_display_path(&p))),
                Err(_) => (Some("invalid_env_override".to_string()), env_bridge),
            };

        BlenderCapabilities {
            available: resolved.is_some(),
            resolved_path: resolved.map(|c| c.path.clone()),
            version: resolved.and_then(|c| c.version.clone()),
            env_override_set,
            candidates,
            bridge_probe: cached_hello,
            intro_ack_version: self.get_blender_intro_ack_version(),
            bridge_script_source,
            bridge_script_path,
        }
    }

    fn resolve_bridge_script_for_exec(
        &self,
        fallback_dir: &Path,
    ) -> Result<(PathBuf, String), CoreError> {
        let env_bridge = std::env::var("KITE_BLENDER_BRIDGE_PATH").ok();
        resolve_bridge_script_with_override(
            env_bridge.as_deref(),
            self.bundled_bridge_script(),
            Some(fallback_dir),
        )
    }

    /// Reads the persisted first-use Blender attribution acknowledgement version (`0` if unacknowledged).
    pub fn get_blender_intro_ack_version(&self) -> u32 {
        let Ok(raw) = fs::read_to_string(&self.prefs_path) else {
            return 0;
        };
        serde_json::from_str::<serde_json::Value>(&raw)
            .ok()
            .and_then(|v| v.get("blender_intro_ack_version").and_then(|n| n.as_u64()))
            .map(|n| n as u32)
            .unwrap_or(0)
    }

    /// Persists the first-use Blender attribution acknowledgement version without creating external files outside `prefs_path`.
    pub fn acknowledge_blender_intro(&self, version: u32) -> Result<u32, CoreError> {
        let target_ver = version.max(BLENDER_INTRO_CURRENT_VERSION);
        if let Some(parent) = self.prefs_path.parent() {
            fs::create_dir_all(parent).map_err(|source| CoreError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let mut obj = fs::read_to_string(&self.prefs_path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        obj.insert(
            "blender_intro_ack_version".to_string(),
            serde_json::json!(target_ver),
        );
        let serialized = serde_json::to_string_pretty(&serde_json::Value::Object(obj))?;
        let tmp_path = self.prefs_path.with_extension("json.tmp");
        fs::write(&tmp_path, serialized.as_bytes()).map_err(|source| CoreError::Io {
            path: tmp_path.display().to_string(),
            source,
        })?;
        if fs::rename(&tmp_path, &self.prefs_path).is_err() {
            fs::write(&self.prefs_path, serialized.as_bytes()).map_err(|source| CoreError::Io {
                path: self.prefs_path.display().to_string(),
                source,
            })?;
            let _ = fs::remove_file(&tmp_path);
        }
        Ok(target_ver)
    }

    /// Returns metadata and source text of the active `Apache-2.0 OR MIT` Blender bridge script.
    pub fn get_blender_bridge_script_info(&self) -> Result<BlenderBridgeScriptInfo, CoreError> {
        let env_bridge = std::env::var("KITE_BLENDER_BRIDGE_PATH").ok();
        let (path, source) = resolve_bridge_script_with_override(
            env_bridge.as_deref(),
            self.bundled_bridge_script(),
            None,
        )?;
        let content = if source == "embedded_fallback" {
            BLENDER_BRIDGE_PY.to_string()
        } else {
            fs::read_to_string(&path).map_err(|source_err| CoreError::Io {
                path: clean_blender_display_path(&path),
                source: source_err,
            })?
        };
        Ok(BlenderBridgeScriptInfo {
            source,
            path: clean_blender_display_path(&path),
            spdx_license: "Apache-2.0 OR MIT".to_string(),
            line_count: content.lines().count(),
            content,
        })
    }

    /// Probes external Blender via `kite_blender_bridge.py -- --hello` (cached by binary mtime)
    /// to detect available engines, Cycles GPU backends, AgX looks, and Principled BSDF sockets.
    pub fn probe_blender_bridge(&self, override_path: Option<&str>) -> BlenderCapabilities {
        let mut caps = self.discover_blender_capabilities(override_path);
        let Some(resolved_path) = caps.resolved_path.clone() else {
            return caps;
        };
        if caps.bridge_probe.is_some() {
            return caps;
        }
        let bin = PathBuf::from(&resolved_path);
        let canon = fs::canonicalize(&bin).unwrap_or_else(|_| bin.clone());
        let mtime = modified_nanos(&canon);

        let probe_dir = blender_stage_root().join("_probe");
        let Ok((script_path, _bridge_source)) = self.resolve_bridge_script_for_exec(&probe_dir)
        else {
            return caps;
        };
        let script_arg = to_blender_host_path(&resolved_path, &script_path);
        let mut cmd = configure_background_command(&bin);
        cmd.args([
            "--background",
            "--factory-startup",
            "--python",
            &script_arg,
            "--",
            "--hello",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let Ok(mut child) = cmd.spawn() else {
            return caps;
        };
        let _job = JobObjectGuard::new_kill_on_close().inspect(|g| {
            let _ = g.attach_child(&child);
        });

        let stdout_pipe = child.stdout.take();
        let out_handle = std::thread::spawn(move || {
            let mut s = String::new();
            if let Some(mut r) = stdout_pipe {
                let _ = r.read_to_string(&mut s);
            }
            s
        });
        let start = Instant::now();
        let exited_ok = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status.success(),
                Ok(None) => {
                    if start.elapsed() >= HELLO_PROBE_TIMEOUT {
                        let _ = child.kill();
                        let _ = child.wait();
                        break false;
                    }
                    std::thread::sleep(Duration::from_millis(40));
                }
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break false;
                }
            }
        };
        let stdout_text = out_handle.join().unwrap_or_default();
        let parsed = if exited_ok {
            stdout_text.lines().find_map(|line| {
                line.trim()
                    .strip_prefix("KITE_BLENDER_HELLO:")
                    .and_then(|json_part| serde_json::from_str::<serde_json::Value>(json_part.trim()).ok())
            })
        } else {
            None
        };
        if let Ok(mut map) = self.blender_state.hello_cache.lock() {
            map.insert(canon, (mtime, parsed.clone()));
        }
        caps.bridge_probe = parsed;
        caps
    }

    /// Validates and stages binary `.glb` scene geometry on disk for external Blender consumption.
    pub fn stage_blender_glb(&self, glb_bytes: &[u8]) -> Result<StagedBlenderScene, CoreError> {
        if glb_bytes.len() < 12 {
            return Err(CoreError::UnsupportedFormat(
                "Staged GLB payload is empty or too short".to_string(),
            ));
        }
        if glb_bytes.len() > MAX_STAGE_BYTES {
            return Err(CoreError::UnsupportedFormat(format!(
                "Staged GLB payload ({} bytes) exceeds 256 MiB limit",
                glb_bytes.len()
            )));
        }
        if &glb_bytes[0..4] != b"glTF" {
            return Err(CoreError::UnsupportedFormat(
                "Invalid binary glTF (.glb) header; expected 'glTF' magic".to_string(),
            ));
        }

        let seq = self.blender_state.stage_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let stage_id = format!("kite_stage_{ts}_{seq}");
        let stage_dir = blender_stage_root().join(&stage_id);
        fs::create_dir_all(&stage_dir).map_err(|source| CoreError::Io {
            path: stage_dir.display().to_string(),
            source,
        })?;

        let glb_path = stage_dir.join("scene.glb");
        fs::write(&glb_path, glb_bytes).map_err(|source| CoreError::Io {
            path: glb_path.display().to_string(),
            source,
        })?;

        let protected: BTreeSet<String> = self
            .blender_state
            .render_outputs
            .read()
            .ok()
            .map(|cache| cache.values().map(|v| v.stage_id.clone()).collect())
            .unwrap_or_default();

        if let Ok(mut guard) = self.blender_state.staged_dirs.write() {
            guard.insert(stage_id.clone(), stage_dir);
            prune_old_stages(&mut guard, &protected);
        }

        Ok(StagedBlenderScene {
            stage_id,
            glb_path: clean_blender_display_path(&glb_path),
            glb_bytes_len: glb_bytes.len(),
        })
    }

    fn resolve_stage_glb(&self, stage_id: &str) -> Result<(String, PathBuf, PathBuf), CoreError> {
        let clean_stage_id = validate_stage_id(stage_id)?;
        let stage_dir = {
            let from_map = self
                .blender_state
                .staged_dirs
                .read()
                .ok()
                .and_then(|g| g.get(&clean_stage_id).cloned());
            from_map.unwrap_or_else(|| blender_stage_root().join(&clean_stage_id))
        };
        let glb_path = stage_dir.join("scene.glb");
        Ok((clean_stage_id, stage_dir, glb_path))
    }

    /// Reads staged binary `.glb` bytes for single-source viewport rendering inside Mini Studio.
    pub fn get_staged_blender_glb(&self, stage_id: &str) -> Result<Vec<u8>, CoreError> {
        let (_clean_stage_id, _stage_dir, glb_path) = self.resolve_stage_glb(stage_id)?;
        fs::read(&glb_path).map_err(|source| CoreError::Io {
            path: clean_blender_display_path(&glb_path),
            source,
        })
    }

    /// Launches external Blender (render window, viewport, or headless Cycles/EEVEE PNG/EXR render).
    pub fn run_blender_render<F>(
        &self,
        stage_id: &str,
        manifest: BlenderSceneManifest,
        mut on_progress: F,
    ) -> Result<BlenderRenderResult, CoreError>
    where
        F: FnMut(BlenderRenderProgress),
    {
        validate_render_manifest(&manifest)?;
        let (clean_stage_id, stage_dir, glb_path) = self.resolve_stage_glb(stage_id)?;
        if !glb_path.is_file() {
            return Err(CoreError::Io {
                path: clean_blender_display_path(&glb_path),
                source: std::io::Error::new(
                    ErrorKind::NotFound,
                    format!("Staged Blender GLB not found for stage {clean_stage_id:?}"),
                ),
            });
        }

        let caps = self.discover_blender_capabilities(manifest.blender_bin_path.as_deref());
        let Some(blender_path) = caps.resolved_path else {
            return Err(CoreError::ExternalBinaryFailed {
                message: "External Blender executable not found. Install Blender (e.g. Blender 4.2+ / 5.x) or browse to blender.exe / set BLENDER_BIN_PATH.".to_string(),
                detail: Some("Searched override path, BLENDER_BIN_PATH, standard install directories, and PATH.".to_string()),
            });
        };

        let (script_path, _bridge_source) = self.resolve_bridge_script_for_exec(&stage_dir)?;

        let r_seq = self.blender_state.render_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let render_id = format!("kite_render_{ts}_{r_seq}");
        let render_dir = stage_dir.join("renders").join(&render_id);
        fs::create_dir_all(&render_dir).map_err(|source| CoreError::Io {
            path: render_dir.display().to_string(),
            source,
        })?;

        let ver_slug = blender_version_slug(caps.version.as_deref());
        let base_blend_path = stage_dir.join(format!("base_{ver_slug}.blend"));
        let blend_path = render_dir.join("scene.blend");
        let output_png_path = render_dir.join("render.png");
        let output_exr_path = render_dir.join("render.exr");
        let _ = fs::remove_file(&output_png_path);
        let _ = fs::remove_file(&output_exr_path);

        let runtime_manifest = BridgeRuntimeManifest {
            scene: &manifest,
            glb_path: to_blender_host_path(&blender_path, &glb_path),
            base_blend_path: to_blender_host_path(&blender_path, &base_blend_path),
            use_cached_base_blend: true,
            blend_path: to_blender_host_path(&blender_path, &blend_path),
            output_png_path: to_blender_host_path(&blender_path, &output_png_path),
            output_exr_path: to_blender_host_path(&blender_path, &output_exr_path),
        };
        let manifest_json = serde_json::to_string_pretty(&runtime_manifest)?;
        let manifest_path = render_dir.join("manifest.json");
        fs::write(&manifest_path, manifest_json).map_err(|source| CoreError::Io {
            path: manifest_path.display().to_string(),
            source,
        })?;

        let start = Instant::now();
        let engine_label = match manifest.engine {
            BlenderRenderEngine::Cycles => "CYCLES",
            BlenderRenderEngine::Eevee => "BLENDER_EEVEE",
        };
        let script_arg = to_blender_host_path(&blender_path, &script_path);
        let manifest_arg = to_blender_host_path(&blender_path, &manifest_path);

        if matches!(
            manifest.mode,
            BlenderLaunchMode::OpenRenderWindow | BlenderLaunchMode::OpenViewport
        ) {
            on_progress(BlenderRenderProgress {
                stage: "launching".to_string(),
                percent: 40,
                sample: None,
                total_samples: Some(manifest.samples),
                elapsed_ms: start.elapsed().as_millis() as u64,
                message: "Launching external Blender GUI...".to_string(),
            });

            let mut cmd = Command::new(&blender_path);
            cmd.args([
                "--factory-startup",
                "--python",
                &script_arg,
                "--",
                &manifest_arg,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

            let _child = cmd.spawn().map_err(|e| CoreError::ExternalBinaryFailed {
                message: format!("Failed to spawn Blender GUI at {blender_path}: {e}"),
                detail: None,
            })?;

            on_progress(BlenderRenderProgress {
                stage: "launched".to_string(),
                percent: 100,
                sample: None,
                total_samples: Some(manifest.samples),
                elapsed_ms: start.elapsed().as_millis() as u64,
                message: "Blender GUI launched with synchronized camera, lights, and native shaders."
                    .to_string(),
            });

            let note = match manifest.mode {
                BlenderLaunchMode::OpenRenderWindow => {
                    "Blender GUI and Render Window launched with synced camera, lights, and .blend scene."
                }
                BlenderLaunchMode::OpenViewport => {
                    "Blender Rendered Viewport launched with synced camera, lights, and .blend scene."
                }
                BlenderLaunchMode::HeadlessPng => "",
            };

            return Ok(BlenderRenderResult {
                ok: true,
                mode: manifest.mode,
                engine_used: engine_label.to_string(),
                blender_path,
                blender_version: caps.version,
                elapsed_ms: start.elapsed().as_millis() as u64,
                scene_dir: clean_blender_display_path(&stage_dir),
                glb_path: clean_blender_display_path(&glb_path),
                blend_path: Some(clean_blender_display_path(&blend_path)),
                output_png_path: None,
                render_id: Some(render_id),
                png_bytes_len: None,
                width: manifest.width,
                height: manifest.height,
                note: Some(note.to_string()),
                stage_id: Some(clean_stage_id),
                output_format: manifest.output_format,
                output_exr_path: None,
                base_blend_cached: base_blend_path.is_file(),
                capabilities_report: caps.bridge_probe,
            });
        }

        // HeadlessPng / EXR execution with streaming progress, Job Object protection, and cancel
        self.blender_state
            .cancel_requested
            .store(false, Ordering::SeqCst);

        on_progress(BlenderRenderProgress {
            stage: "starting".to_string(),
            percent: 5,
            sample: Some(0),
            total_samples: Some(manifest.samples),
            elapsed_ms: 0,
            message: if base_blend_path.is_file() {
                format!("Starting cached Blender {engine_label} render...")
            } else {
                format!("Importing stage & starting Blender {engine_label} render...")
            },
        });

        let mut cmd = configure_background_command(Path::new(&blender_path));
        cmd.args([
            "--background",
            "--factory-startup",
            "--python",
            &script_arg,
            "--",
            &manifest_arg,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| CoreError::ExternalBinaryFailed {
            message: format!("Failed to spawn headless Blender at {blender_path}: {e}"),
            detail: None,
        })?;

        let _job_guard = JobObjectGuard::new_kill_on_close().inspect(|guard| {
            let _ = guard.attach_child(&child);
        });

        if let Ok(mut pid_guard) = self.blender_state.active_child_pid.lock() {
            *pid_guard = Some(child.id());
        }

        let res = self.drive_headless_blender(
            &mut child,
            &manifest,
            &clean_stage_id,
            &render_id,
            &stage_dir,
            &glb_path,
            &blend_path,
            &output_png_path,
            &output_exr_path,
            &blender_path,
            caps.version.clone(),
            caps.bridge_probe.clone(),
            engine_label,
            start,
            &mut on_progress,
        );

        if let Ok(mut pid_guard) = self.blender_state.active_child_pid.lock() {
            *pid_guard = None;
        }
        self.blender_state
            .cancel_requested
            .store(false, Ordering::SeqCst);

        res
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_headless_blender<F>(
        &self,
        child: &mut Child,
        manifest: &BlenderSceneManifest,
        stage_id: &str,
        render_id: &str,
        stage_dir: &Path,
        glb_path: &Path,
        blend_path: &Path,
        output_png_path: &Path,
        output_exr_path: &Path,
        blender_path: &str,
        blender_version: Option<String>,
        capabilities_report: Option<serde_json::Value>,
        default_engine_label: &str,
        start: Instant,
        on_progress: &mut F,
    ) -> Result<BlenderRenderResult, CoreError>
    where
        F: FnMut(BlenderRenderProgress),
    {
        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();

        let stderr_handle = std::thread::spawn(move || {
            let mut diag = String::new();
            if let Some(err_stream) = stderr_pipe {
                let mut reader = BufReader::new(err_stream);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        break;
                    }
                    append_diag_capped(&mut diag, &line);
                    line.clear();
                }
            }
            diag
        });

        let (line_tx, line_rx) = mpsc::channel::<String>();
        let stdout_handle = std::thread::spawn(move || {
            if let Some(out_stream) = stdout_pipe {
                let mut reader = BufReader::new(out_stream);
                let mut line = String::new();
                while let Ok(n) = reader.read_line(&mut line) {
                    if n == 0 {
                        break;
                    }
                    let trimmed = line.trim_end_matches(&['\r', '\n'][..]).to_string();
                    if line_tx.send(trimmed).is_err() {
                        break;
                    }
                    line.clear();
                }
            }
        });

        let mut engine_used = default_engine_label.to_string();
        let mut resolved_blender_version = blender_version;
        let mut base_blend_cached = false;
        let mut stdout_tail = String::new();
        let mut last_pct: u8 = 5;
        let mut emitted_cold_hint = false;

        let handle_line = |line: String,
                           engine_used: &mut String,
                           resolved_blender_version: &mut Option<String>,
                           base_blend_cached: &mut bool,
                           stdout_tail: &mut String,
                           last_pct: &mut u8,
                           on_progress: &mut F| {
            append_diag_capped(stdout_tail, &line);
            append_diag_capped(stdout_tail, "\n");
            if let Some(raw_meta) = line.strip_prefix("KITE_BLENDER_META:") {
                if let Ok(meta) = serde_json::from_str::<BridgeMetaLine>(raw_meta.trim()) {
                    *engine_used = meta.engine_used;
                    *base_blend_cached = meta.base_blend_cached;
                    if resolved_blender_version.is_none() {
                        *resolved_blender_version = meta.blender_version;
                    }
                    *last_pct = (*last_pct).max(10);
                    on_progress(BlenderRenderProgress {
                        stage: "scene_ready".to_string(),
                        percent: *last_pct,
                        sample: Some(0),
                        total_samples: Some(manifest.samples),
                        elapsed_ms: start.elapsed().as_millis() as u64,
                        message: format!("Blender initialized ({})", *engine_used),
                    });
                }
                return;
            }
            if let Some((pct, cur, tot, msg)) = parse_blender_progress_line(&line) {
                let monotonic = pct.max(*last_pct);
                *last_pct = monotonic;
                on_progress(BlenderRenderProgress {
                    stage: "rendering".to_string(),
                    percent: monotonic,
                    sample: cur,
                    total_samples: tot.or(Some(manifest.samples)),
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    message: msg,
                });
            }
        };

        loop {
            if self.blender_state.cancel_requested.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                let _ = stderr_handle.join();
                return Err(CoreError::BatchCancelled("blender_render".to_string()));
            }

            if !emitted_cold_hint
                && last_pct <= 12
                && start.elapsed() >= Duration::from_secs(4)
                && matches!(manifest.engine, BlenderRenderEngine::Cycles)
            {
                emitted_cold_hint = true;
                on_progress(BlenderRenderProgress {
                    stage: "initializing".to_string(),
                    percent: last_pct.max(12),
                    sample: Some(0),
                    total_samples: Some(manifest.samples),
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    message: "Compiling OptiX render kernels (first run on this Blender/driver)..."
                        .to_string(),
                });
            }

            match line_rx.recv_timeout(Duration::from_millis(120)) {
                Ok(line) => handle_line(
                    line,
                    &mut engine_used,
                    &mut resolved_blender_version,
                    &mut base_blend_cached,
                    &mut stdout_tail,
                    &mut last_pct,
                    on_progress,
                ),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Ok(Some(_)) = child.try_wait() {
                        while let Ok(line) = line_rx.try_recv() {
                            handle_line(
                                line,
                                &mut engine_used,
                                &mut resolved_blender_version,
                                &mut base_blend_cached,
                                &mut stdout_tail,
                                &mut last_pct,
                                on_progress,
                            );
                        }
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }

        let status = child.wait().map_err(|e| CoreError::ExternalBinaryFailed {
            message: format!("Failed waiting on headless Blender process: {e}"),
            detail: None,
        })?;
        let _ = stdout_handle.join();
        let stderr_diag = stderr_handle.join().unwrap_or_default();

        if self.blender_state.cancel_requested.load(Ordering::Relaxed) {
            return Err(CoreError::BatchCancelled("blender_render".to_string()));
        }

        if !status.success() {
            let detail_text = if !stderr_diag.trim().is_empty() {
                stderr_diag.trim().to_string()
            } else {
                stdout_tail.trim().to_string()
            };
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "Headless Blender render exited with status {}",
                    status.code().map_or_else(|| "signal".to_string(), |c| c.to_string())
                ),
                detail: if detail_text.is_empty() {
                    None
                } else {
                    Some(detail_text)
                },
            });
        }

        let is_exr = manifest.output_format == BlenderOutputFormat::Exr;
        let active_out_path = if is_exr {
            output_exr_path
        } else {
            output_png_path
        };
        let out_bytes = fs::read(active_out_path).map_err(|source| CoreError::Io {
            path: clean_blender_display_path(active_out_path),
            source,
        })?;

        if is_exr {
            if out_bytes.len() < 8 || &out_bytes[0..4] != b"\x76\x2f\x31\x01" {
                return Err(CoreError::ExternalBinaryFailed {
                    message: "Blender completed but did not write a valid OpenEXR output file"
                        .to_string(),
                    detail: Some(clean_blender_display_path(active_out_path)),
                });
            }
        } else if out_bytes.len() < 8 || &out_bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
            return Err(CoreError::ExternalBinaryFailed {
                message: "Blender completed but did not write a valid PNG output file".to_string(),
                detail: Some(clean_blender_display_path(active_out_path)),
            });
        }

        let out_len = out_bytes.len();
        let eng_tok = engine_used
            .split_whitespace()
            .next()
            .unwrap_or("blender")
            .to_ascii_lowercase();
        let ext = if is_exr { "exr" } else { "png" };
        let mime_type = if is_exr { "image/x-exr" } else { "image/png" };
        let export_filename = format!("kite_{}_{}_{}.{}", manifest.complex_id, manifest.preset_id, eng_tok, ext);
        if let Ok(mut cache) = self.blender_state.render_outputs.write() {
            cache.insert(
                render_id.to_string(),
                CachedRenderOutput {
                    stage_id: stage_id.to_string(),
                    filename: export_filename,
                    mime_type: mime_type.to_string(),
                    bytes: out_bytes,
                },
            );
            while cache.len() > MAX_CACHED_OUTPUTS {
                let Some(oldest) = cache.keys().next().cloned() else {
                    break;
                };
                cache.remove(&oldest);
            }
        }

        on_progress(BlenderRenderProgress {
            stage: "complete".to_string(),
            percent: 100,
            sample: Some(manifest.samples),
            total_samples: Some(manifest.samples),
            elapsed_ms: start.elapsed().as_millis() as u64,
            message: format!("Render complete ({engine_used})"),
        });

        Ok(BlenderRenderResult {
            ok: true,
            mode: manifest.mode,
            engine_used,
            blender_path: blender_path.to_string(),
            blender_version: resolved_blender_version,
            elapsed_ms: start.elapsed().as_millis() as u64,
            scene_dir: clean_blender_display_path(stage_dir),
            glb_path: clean_blender_display_path(glb_path),
            blend_path: blend_path
                .is_file()
                .then(|| clean_blender_display_path(blend_path)),
            output_png_path: (!is_exr).then(|| clean_blender_display_path(output_png_path)),
            render_id: Some(render_id.to_string()),
            png_bytes_len: Some(out_len),
            width: manifest.width,
            height: manifest.height,
            note: None,
            stage_id: Some(stage_id.to_string()),
            output_format: manifest.output_format,
            output_exr_path: is_exr.then(|| clean_blender_display_path(output_exr_path)),
            base_blend_cached,
            capabilities_report,
        })
    }

    /// Stops any active persistent Blender live-render worker cleanly.
    pub fn stop_live_blender_worker(&self) -> bool {
        if let Ok(mut guard) = self.blender_state.live_worker.0.lock() {
            return guard.take().is_some();
        }
        false
    }

    /// Renders a live interactive frame (or warm-worker final render) using a persistent Blender
    /// background process, reusing the staged scene in memory so EEVEE (~98ms) and Cycles (~320-600ms)
    /// update in real time without CLI startup overhead.
    pub fn render_live_blender_frame(
        &self,
        stage_id: &str,
        mut manifest: BlenderSceneManifest,
    ) -> Result<BlenderRenderResult, CoreError> {
        validate_render_manifest(&manifest)?;
        let (clean_stage_id, stage_dir, glb_path) = self.resolve_stage_glb(stage_id)?;
        if !glb_path.is_file() {
            return Err(CoreError::Io {
                path: clean_blender_display_path(&glb_path),
                source: std::io::Error::new(
                    ErrorKind::NotFound,
                    format!("Staged Blender GLB not found for stage {clean_stage_id:?}"),
                ),
            });
        }

        let caps = self.discover_blender_capabilities(manifest.blender_bin_path.as_deref());
        let Some(blender_path) = caps.resolved_path else {
            return Err(CoreError::ExternalBinaryFailed {
                message: "External Blender executable not found. Install Blender (e.g. Blender 4.2+ / 5.x) or browse to blender.exe / set BLENDER_BIN_PATH.".to_string(),
                detail: Some("Searched override path, BLENDER_BIN_PATH, standard install directories, and PATH.".to_string()),
            });
        };

        let is_final_job = manifest.render_job_tag.as_deref() == Some("final")
            || manifest.output_format == BlenderOutputFormat::Exr;
        let my_seq = self
            .blender_state
            .live_req_seq
            .fetch_add(1, Ordering::SeqCst)
            + 1;
        if !is_final_job {
            manifest.png_fast = true;
            manifest.always_transparent_film = true;
        }

        let start = Instant::now();
        let mut worker_guard = self.blender_state.live_worker.0.lock().map_err(|_| {
            CoreError::ExternalBinaryFailed {
                message: "Blender live worker lock poisoned".to_string(),
                detail: None,
            }
        })?;

        if !is_final_job && self.blender_state.live_req_seq.load(Ordering::SeqCst) != my_seq {
            return Err(CoreError::BatchCancelled("live_frame_superseded".to_string()));
        }

        // Discard stale/exited/mismatched worker before issuing the frame
        let needs_spawn = match worker_guard.as_mut() {
            Some(w) => {
                w.stage_id != clean_stage_id
                    || w.blender_path != blender_path
                    || matches!(w.child.try_wait(), Ok(Some(_)) | Err(_))
            }
            None => true,
        };

        if needs_spawn {
            *worker_guard = None;
            let (script_path, _bridge_source) = self.resolve_bridge_script_for_exec(&stage_dir)?;
            let ver_slug = blender_version_slug(caps.version.as_deref());
            let base_blend_path = stage_dir.join(format!("base_{ver_slug}.blend"));
            let init_path = stage_dir.join("worker_init.json");
            let init_json = serde_json::json!({
                "glb_path": to_blender_host_path(&blender_path, &glb_path),
                "base_blend_path": to_blender_host_path(&blender_path, &base_blend_path),
            });
            fs::write(&init_path, serde_json::to_string(&init_json)?).map_err(|source| CoreError::Io {
                path: init_path.display().to_string(),
                source,
            })?;

            let script_arg = to_blender_host_path(&blender_path, &script_path);
            let init_arg = to_blender_host_path(&blender_path, &init_path);
            let mut cmd = configure_background_command(Path::new(&blender_path));
            cmd.args([
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                &script_arg,
                "--",
                "--worker",
                &init_arg,
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

            let mut child = cmd.spawn().map_err(|e| CoreError::ExternalBinaryFailed {
                message: format!("Failed to spawn persistent Blender worker at {blender_path}: {e}"),
                detail: None,
            })?;
            let job = JobObjectGuard::new_kill_on_close()
                .inspect(|g| {
                    let _ = g.attach_child(&child);
                });
            let stdin = child.stdin.take().ok_or_else(|| CoreError::ExternalBinaryFailed {
                message: "Blender worker missing stdin pipe".to_string(),
                detail: None,
            })?;
            let stdout = child.stdout.take().ok_or_else(|| CoreError::ExternalBinaryFailed {
                message: "Blender worker missing stdout pipe".to_string(),
                detail: None,
            })?;
            let stderr_pipe = child.stderr.take();
            let stderr_handle = std::thread::spawn(move || {
                let mut tail = String::new();
                if let Some(err_stream) = stderr_pipe {
                    let mut reader = BufReader::new(err_stream);
                    let mut line = String::new();
                    while let Ok(n) = reader.read_line(&mut line) {
                        if n == 0 {
                            break;
                        }
                        append_diag_capped(&mut tail, &line);
                        line.clear();
                    }
                }
                tail
            });

            let mut out_reader = BufReader::new(stdout);
            let mut ready_meta: Option<serde_json::Value> = None;
            let spawn_t0 = Instant::now();
            let mut line = String::new();
            while spawn_t0.elapsed() < WORKER_STARTUP_TIMEOUT {
                line.clear();
                match out_reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if let Some(json_part) = line.trim().strip_prefix("KITE_WORKER_READY:") {
                            ready_meta = serde_json::from_str(json_part.trim()).ok();
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let Some(meta) = ready_meta else {
                let _ = child.kill();
                let _ = child.wait();
                let err_tail = stderr_handle.join().unwrap_or_default();
                return Err(CoreError::ExternalBinaryFailed {
                    message: "Persistent Blender worker failed to initialize staged scene".to_string(),
                    detail: (!err_tail.trim().is_empty()).then(|| err_tail.trim().to_string()),
                });
            };
            let base_blend_cached = meta
                .get("base_blend_cached")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            *worker_guard = Some(PersistentBlenderWorker {
                stage_id: clean_stage_id.clone(),
                blender_path: blender_path.clone(),
                blender_version: caps.version.clone(),
                scene_dir: stage_dir.clone(),
                glb_path: glb_path.clone(),
                base_blend_cached,
                child,
                _job: job,
                stdin: BufWriter::new(stdin),
                stdout: out_reader,
                _stderr_handle: Some(stderr_handle),
            });
        }

        if !is_final_job && self.blender_state.live_req_seq.load(Ordering::SeqCst) != my_seq {
            return Err(CoreError::BatchCancelled("live_frame_superseded".to_string()));
        }

        let r_seq = self.blender_state.render_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let render_id = if is_final_job {
            format!("kite_render_{ts}_{r_seq}")
        } else {
            format!("kite_live_{ts}_{r_seq}")
        };

        let render_dir = if is_final_job {
            let d = stage_dir.join("renders").join(&render_id);
            fs::create_dir_all(&d).map_err(|source| CoreError::Io {
                path: d.display().to_string(),
                source,
            })?;
            d
        } else {
            stage_dir.clone()
        };

        let blend_path = render_dir.join("scene.blend");
        let output_png_path = if is_final_job {
            render_dir.join("render.png")
        } else {
            stage_dir.join("live_frame.png")
        };
        let output_exr_path = render_dir.join("render.exr");
        let _ = fs::remove_file(&output_png_path);
        let _ = fs::remove_file(&output_exr_path);

        let runtime_manifest = BridgeRuntimeManifest {
            scene: &manifest,
            glb_path: to_blender_host_path(&blender_path, &glb_path),
            base_blend_path: String::new(),
            use_cached_base_blend: true,
            blend_path: to_blender_host_path(&blender_path, &blend_path),
            output_png_path: to_blender_host_path(&blender_path, &output_png_path),
            output_exr_path: to_blender_host_path(&blender_path, &output_exr_path),
        };
        let cmd_json = serde_json::json!({
            "op": if is_final_job { "render_final" } else { "render_frame" },
            "req_id": my_seq,
            "manifest": runtime_manifest,
        });

        let worker = worker_guard.as_mut().expect("worker spawned cleanly");
        if writeln!(worker.stdin, "{}", serde_json::to_string(&cmd_json)?)
            .and_then(|()| worker.stdin.flush())
            .is_err()
        {
            *worker_guard = None;
            return Err(CoreError::ExternalBinaryFailed {
                message: "Lost connection writing to persistent Blender worker".to_string(),
                detail: None,
            });
        }

        let mut frame_meta: Option<serde_json::Value> = None;
        let mut worker_err: Option<String> = None;
        let mut line = String::new();
        loop {
            line.clear();
            match worker.stdout.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed = line.trim();
                    if let Some(json_part) = trimmed.strip_prefix("KITE_WORKER_FRAME:") {
                        frame_meta = serde_json::from_str(json_part.trim()).ok();
                        break;
                    }
                    if let Some(err_part) = trimmed.strip_prefix("KITE_WORKER_ERR:") {
                        worker_err = Some(err_part.trim().to_string());
                        break;
                    }
                }
                Err(e) => {
                    worker_err = Some(e.to_string());
                    break;
                }
            }
        }

        if frame_meta.is_none() {
            *worker_guard = None;
            return Err(CoreError::ExternalBinaryFailed {
                message: "Persistent Blender worker failed to render frame".to_string(),
                detail: worker_err,
            });
        }

        let meta_val = frame_meta.unwrap();
        let engine_used = meta_val
            .get("engine_used")
            .and_then(|v| v.as_str())
            .unwrap_or("CYCLES")
            .to_string();
        let out_w = meta_val
            .get("width")
            .and_then(|v| v.as_u64())
            .unwrap_or(u64::from(manifest.width)) as u32;
        let out_h = meta_val
            .get("height")
            .and_then(|v| v.as_u64())
            .unwrap_or(u64::from(manifest.height)) as u32;
        let blender_ver = meta_val
            .get("blender_version")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .or_else(|| worker.blender_version.clone());
        let base_blend_cached = worker.base_blend_cached;
        let scene_dir_str = clean_blender_display_path(&worker.scene_dir);
        let glb_path_str = clean_blender_display_path(&worker.glb_path);
        drop(worker_guard);

        let is_exr = manifest.output_format == BlenderOutputFormat::Exr;
        let active_out_path = if is_exr {
            &output_exr_path
        } else {
            &output_png_path
        };
        let out_bytes = fs::read(active_out_path).map_err(|source| CoreError::Io {
            path: clean_blender_display_path(active_out_path),
            source,
        })?;
        let out_len = out_bytes.len();
        if is_exr {
            if out_bytes.len() < 8 || &out_bytes[0..4] != b"\x76\x2f\x31\x01" {
                return Err(CoreError::ExternalBinaryFailed {
                    message: "Blender worker did not produce a valid OpenEXR output".to_string(),
                    detail: Some(clean_blender_display_path(active_out_path)),
                });
            }
        } else if out_bytes.len() < 8 || &out_bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
            return Err(CoreError::ExternalBinaryFailed {
                message: "Blender worker did not produce a valid PNG frame".to_string(),
                detail: Some(clean_blender_display_path(active_out_path)),
            });
        }

        let ext = if is_exr { "exr" } else { "png" };
        let mime_type = if is_exr { "image/x-exr" } else { "image/png" };
        let cached_entry = CachedRenderOutput {
            stage_id: clean_stage_id.clone(),
            filename: format!("kite_{}_{}.{}", manifest.complex_id, manifest.preset_id, ext),
            mime_type: mime_type.to_string(),
            bytes: out_bytes,
        };
        if is_final_job {
            if let Ok(mut cache) = self.blender_state.render_outputs.write() {
                cache.insert(render_id.clone(), cached_entry);
                while cache.len() > MAX_CACHED_OUTPUTS {
                    let Some(oldest) = cache.keys().next().cloned() else {
                        break;
                    };
                    cache.remove(&oldest);
                }
            }
        } else if let Ok(mut cache) = self.blender_state.live_outputs.write() {
            cache.insert(render_id.clone(), cached_entry);
            while cache.len() > MAX_LIVE_OUTPUTS {
                let Some(oldest) = cache.keys().next().cloned() else {
                    break;
                };
                cache.remove(&oldest);
            }
        }

        Ok(BlenderRenderResult {
            ok: true,
            mode: BlenderLaunchMode::HeadlessPng,
            engine_used,
            blender_path,
            blender_version: blender_ver,
            elapsed_ms: start.elapsed().as_millis() as u64,
            scene_dir: scene_dir_str,
            glb_path: glb_path_str,
            blend_path: (is_final_job && blend_path.is_file())
                .then(|| clean_blender_display_path(&blend_path)),
            output_png_path: (!is_exr).then(|| clean_blender_display_path(&output_png_path)),
            render_id: Some(render_id),
            png_bytes_len: Some(out_len),
            width: out_w,
            height: out_h,
            note: None,
            stage_id: Some(clean_stage_id),
            output_format: manifest.output_format,
            output_exr_path: is_exr.then(|| clean_blender_display_path(&output_exr_path)),
            base_blend_cached,
            capabilities_report: None,
        })
    }

    /// Retrieves cached PNG or EXR bytes `(filename, mime_type, bytes)` for a finished or live render.
    pub fn get_blender_render_output(
        &self,
        render_id: &str,
    ) -> Result<(String, String, Vec<u8>), CoreError> {
        let clean_id = validate_stage_id(render_id)?;
        if let Ok(cache) = self.blender_state.live_outputs.read() {
            if let Some(entry) = cache.get(&clean_id) {
                return Ok((
                    entry.filename.clone(),
                    entry.mime_type.clone(),
                    entry.bytes.clone(),
                ));
            }
        }
        if let Ok(cache) = self.blender_state.render_outputs.read() {
            if let Some(entry) = cache.get(&clean_id) {
                return Ok((
                    entry.filename.clone(),
                    entry.mime_type.clone(),
                    entry.bytes.clone(),
                ));
            }
        }

        if let Ok(stages) = self.blender_state.staged_dirs.read() {
            for stage_dir in stages.values() {
                for (fname, mime) in [("render.png", "image/png"), ("render.exr", "image/x-exr")] {
                    let cand = stage_dir.join("renders").join(&clean_id).join(fname);
                    if cand.is_file() {
                        let bytes = fs::read(&cand).map_err(|source| CoreError::Io {
                            path: clean_blender_display_path(&cand),
                            source,
                        })?;
                        let ext = if mime == "image/x-exr" { "exr" } else { "png" };
                        return Ok((format!("{clean_id}.{ext}"), mime.to_string(), bytes));
                    }
                }
            }
        }

        let legacy_png = blender_stage_root().join(&clean_id).join("render.png");
        if legacy_png.is_file() {
            let bytes = fs::read(&legacy_png).map_err(|source| CoreError::Io {
                path: clean_blender_display_path(&legacy_png),
                source,
            })?;
            return Ok((format!("{clean_id}.png"), "image/png".to_string(), bytes));
        }

        Err(CoreError::Io {
            path: clean_blender_display_path(&legacy_png),
            source: std::io::Error::new(
                ErrorKind::NotFound,
                format!("Rendered Blender output not found for {clean_id:?}"),
            ),
        })
    }

    /// Retrieves cached PNG bytes (plus suggested filename) for a finished headless Blender render.
    pub fn get_blender_render_png(&self, render_id: &str) -> Result<(String, Vec<u8>), CoreError> {
        let (filename, _mime, bytes) = self.get_blender_render_output(render_id)?;
        Ok((filename, bytes))
    }

    /// Requests cancellation of the active headless Blender render process, if any.
    pub fn cancel_blender_render(&self) -> bool {
        let active = self
            .blender_state
            .active_child_pid
            .lock()
            .ok()
            .and_then(|g| *g)
            .is_some();
        if active {
            self.blender_state
                .cancel_requested
                .store(true, Ordering::SeqCst);
        }
        let stopped_worker = self.stop_live_blender_worker();
        active || stopped_worker
    }

    /// Launches external Blender GUI directly on a saved `.blend` scene file.
    pub fn open_blender_blend_file(
        &self,
        blend_path: &str,
        override_path: Option<&str>,
    ) -> Result<String, CoreError> {
        let raw_trimmed = blend_path.trim();
        let target = Path::new(raw_trimmed);
        let is_blend_ext = target
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("blend"));
        if raw_trimmed.is_empty() || !is_blend_ext || !target.is_file() {
            return Err(CoreError::Io {
                path: raw_trimmed.to_string(),
                source: std::io::Error::new(
                    ErrorKind::NotFound,
                    format!("Saved Blender scene (.blend) not found at {raw_trimmed:?}"),
                ),
            });
        }

        let caps = self.discover_blender_capabilities(override_path);
        let Some(blender_path) = caps.resolved_path else {
            return Err(CoreError::ExternalBinaryFailed {
                message: "External Blender executable not found to open .blend scene.".to_string(),
                detail: None,
            });
        };

        let target_arg = to_blender_host_path(&blender_path, target);
        let mut cmd = Command::new(&blender_path);
        cmd.arg(&target_arg)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn().map_err(|e| CoreError::ExternalBinaryFailed {
            message: format!("Failed to open {target_arg} in Blender ({blender_path}): {e}"),
            detail: None,
        })?;

        Ok(blender_path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_proto::{BlenderCameraSpec, BlenderDevice, BlenderLightSpec};

    fn workspace_fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
    }

    pub(crate) fn build_minimal_triangle_glb() -> Vec<u8> {
        let positions: [f32; 9] = [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 4.0, 0.0];
        let normals: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let mut bin = Vec::with_capacity(72);
        for f in positions.iter().chain(normals.iter()) {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        let json = serde_json::json!({
            "asset": { "version": "2.0", "generator": "kite-studio-test" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0, "name": "TestTriangle" }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.1, 0.55, 0.85, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.25
                }
            }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1 },
                    "material": 0
                }]
            }],
            "buffers": [{ "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 36, "target": 34962 }
            ],
            "accessors": [
                {
                    "bufferView": 0, "byteOffset": 0, "componentType": 5126,
                    "count": 3, "type": "VEC3",
                    "min": [0.0, 0.0, 0.0], "max": [4.0, 4.0, 0.0]
                },
                {
                    "bufferView": 1, "byteOffset": 0, "componentType": 5126,
                    "count": 3, "type": "VEC3"
                }
            ]
        });
        let mut json_bytes = serde_json::to_vec(&json).unwrap();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(b' ');
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total_len);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(total_len as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        glb.extend_from_slice(&json_bytes);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E4942u32.to_le_bytes());
        glb.extend_from_slice(&bin);
        glb
    }

    #[test]
    fn parses_blender_version_and_sorts_version_dirs_descending() {
        assert_eq!(
            parse_blender_version_line("Blender 5.3.1\n\tbuild date: 2026-12-08"),
            Some("Blender 5.3.1".to_string())
        );
        assert_eq!(parse_blender_version_line("not blender"), None);

        let mut dirs = vec![
            PathBuf::from("Blender 4.2"),
            PathBuf::from("Blender 5.3"),
            PathBuf::from("Blender 5.10"),
            PathBuf::from("Blender 4.5"),
        ];
        sort_versioned_dirs_desc(&mut dirs);
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("Blender 5.10"),
                PathBuf::from("Blender 5.3"),
                PathBuf::from("Blender 4.5"),
                PathBuf::from("Blender 4.2"),
            ]
        );
    }

    #[test]
    fn parses_cycles_and_eevee_stdout_progress_lines() {
        let p1 = parse_blender_progress_line(
            "Fra:1 Mem:42.10M | Time:00:01.25 | Sample 32/64",
        )
        .expect("Cycles sample line");
        assert_eq!(p1.0, 52);
        assert_eq!(p1.1, Some(32));
        assert_eq!(p1.2, Some(64));

        let p2 = parse_blender_progress_line("Rendering 16 / 32 samples").expect("EEVEE samples");
        assert_eq!(p2.0, 52);
        assert_eq!(p2.1, Some(16));
        assert_eq!(p2.2, Some(32));

        assert_eq!(parse_blender_progress_line("Denoising").unwrap().0, 95);
        assert_eq!(parse_blender_progress_line("Saved: 'render.png'").unwrap().0, 99);
    }

    #[test]
    fn rejects_invalid_glb_magic_and_stages_valid_glb() {
        let core = StudioCore::new(workspace_fixtures_dir());
        assert!(matches!(
            core.stage_blender_glb(b"NOT_GLB_BYTES"),
            Err(CoreError::UnsupportedFormat(_))
        ));

        let glb = build_minimal_triangle_glb();
        let staged = core.stage_blender_glb(&glb).expect("valid GLB stages cleanly");
        assert!(staged.stage_id.starts_with("kite_stage_"));
        assert_eq!(staged.glb_bytes_len, glb.len());
        assert!(Path::new(&staged.glb_path).is_file());
        let fetched_glb = core
            .get_staged_blender_glb(&staged.stage_id)
            .expect("get_staged_blender_glb returns identical GLB bytes");
        assert_eq!(fetched_glb, glb);
        if let Some(dir) = Path::new(&staged.glb_path).parent() {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn windows_job_object_initializes_cleanly() {
        let guard = JobObjectGuard::new_kill_on_close();
        assert!(guard.is_some(), "JobObjectGuard should initialize cleanly");
    }

    #[test]
    fn bridge_python_script_contains_camera_and_engine_compat_guards() {
        assert!(BLENDER_BRIDGE_PY.contains("BLENDER_EEVEE_NEXT"));
        assert!(BLENDER_BRIDGE_PY.contains("BLENDER_EEVEE"));
        assert!(BLENDER_BRIDGE_PY.contains("bpy.app.version < (5, 0, 0)"));
        assert!(BLENDER_BRIDGE_PY.contains("bpy.ops.import_scene.gltf"));
        assert!(BLENDER_BRIDGE_PY.contains("bpy.ops.render.render(\"INVOKE_DEFAULT\")"));
        assert!(BLENDER_BRIDGE_PY.contains("cycles_transmission_bounces"));
        assert!(BLENDER_BRIDGE_PY.contains("transmission_bounces = max("));
        assert!(BLENDER_BRIDGE_PY.contains("KITE_WORKER_READY"));
        assert!(BLENDER_BRIDGE_PY.contains("film_transparent_glass = True"));
        assert!(BLENDER_BRIDGE_PY.contains("ghost_shell"));
        assert!(BLENDER_BRIDGE_PY.contains("manifest_uses_shader_raytrace"));

        let bad_manifest = BlenderSceneManifest {
            complex_id: "2HYY".to_string(),
            preset_id: "active-scene".to_string(),
            engine: BlenderRenderEngine::Cycles,
            device: BlenderDevice::Auto,
            mode: BlenderLaunchMode::HeadlessPng,
            width: 100,
            height: 100,
            samples: 64,
            denoise: true,
            transparent_bg: false,
            background_hex: "#ffffff".to_string(),
            lighting_preset: "light-lab".to_string(),
            env_intensity: 1.0,
            exposure: 1.0,
            camera: BlenderCameraSpec::default(),
            lights: vec![BlenderLightSpec {
                position: [26.0, 34.0, 32.0],
                target: [0.0, 0.0, 0.0],
                color_hex: "#ffffff".to_string(),
                intensity: 5.0,
                width: 20.0,
                height: 20.0,
            }],
            blender_bin_path: None,
            ..Default::default()
        };
        assert!(matches!(
            validate_render_manifest(&bad_manifest),
            Err(CoreError::InvalidDockingConfig { .. })
        ));
    }

    fn live_blender_test_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn live_blender_headless_cycles_eevee_cache_hello_and_exr_if_installed() {
        let _gpu_guard = live_blender_test_lock();
        let core = StudioCore::new(workspace_fixtures_dir());
        let caps = core.probe_blender_bridge(None);
        if !caps.available {
            eprintln!("Skipping live Blender test: no external Blender installed on this host.");
            return;
        }
        eprintln!(
            "Running live Blender test against {:?} ({:?})",
            caps.resolved_path, caps.version
        );
        assert!(
            caps.bridge_probe.is_some(),
            "probe_blender_bridge should populate --hello capabilities JSON"
        );

        let glb = build_minimal_triangle_glb();
        let staged = core.stage_blender_glb(&glb).expect("stage glb");

        // Render 1 (Cycles, creates base_<ver>.blend cache) + subsequent cached renders across shader families
        let mut render_ids = Vec::new();
        for (run_idx, engine, out_fmt, ortho) in [
            (0usize, BlenderRenderEngine::Cycles, BlenderOutputFormat::Png, true),
            (1usize, BlenderRenderEngine::Cycles, BlenderOutputFormat::Png, false),
            (2usize, BlenderRenderEngine::Eevee, BlenderOutputFormat::Png, false),
            (3usize, BlenderRenderEngine::Cycles, BlenderOutputFormat::Exr, false),
        ] {
            let look_recipe = match run_idx {
                0 => serde_json::json!({
                    "schema_version": 1,
                    "components": {
                        "surface": {
                            "visible": true,
                            "material_id": "matte_clay",
                            "color_source": "scene",
                            "roughness": 0.78,
                            "cavity_ao": 0.45
                        }
                    },
                    "lighting": { "rig_id": "soft_studio", "env_strength": 1.0, "warmth": 0.0 }
                }),
                1 => serde_json::json!({
                    "schema_version": 1,
                    "components": {
                        "surface": {
                            "visible": true,
                            "material_id": "frosted_crystal",
                            "color_source": "scene",
                            "roughness": 0.32,
                            "transmission_weight": 0.85,
                            "volume_density": 0.4,
                            "cavity_ao": 0.15
                        }
                    },
                    "lighting": { "rig_id": "soft_studio", "env_strength": 1.0, "warmth": 0.0 }
                }),
                2 => serde_json::json!({
                    "schema_version": 1,
                    "components": {
                        "surface": {
                            "visible": true,
                            "material_id": "ghost_shell",
                            "color_source": "scene",
                            "roughness": 0.25,
                            "opacity": 0.85,
                            "cavity_ao": 0.0,
                            "shell_shadow": false
                        }
                    },
                    "lighting": { "rig_id": "soft_studio", "env_strength": 1.0, "warmth": 0.0 }
                }),
                _ => serde_json::json!({
                    "schema_version": 1,
                    "components": {
                        "surface": {
                            "visible": true,
                            "material_id": "soft_wax",
                            "color_source": "scene",
                            "roughness": 0.45,
                            "sss_weight": 0.85,
                            "sss_depth_angstrom": 1.8,
                            "cavity_ao": 0.0
                        }
                    },
                    "lighting": { "rig_id": "soft_studio", "env_strength": 1.0, "warmth": 0.0 }
                }),
            };
            let manifest = BlenderSceneManifest {
                complex_id: "TEST".to_string(),
                preset_id: if run_idx == 0 {
                    "journal_clean".to_string()
                } else {
                    "glass_reveal".to_string()
                },
                engine,
                device: BlenderDevice::Auto,
                mode: BlenderLaunchMode::HeadlessPng,
                width: 640,
                height: 360,
                samples: 12,
                denoise: true,
                transparent_bg: false,
                always_transparent_film: true,
                background_hex: "#ffffff".to_string(),
                lighting_preset: "soft_studio".to_string(),
                env_intensity: 1.0,
                exposure: 1.0,
                camera: BlenderCameraSpec {
                    position: [2.0, 2.0, 12.0],
                    target: [1.0, 1.0, 0.0],
                    up: [0.0, 1.0, 0.0],
                    fov_deg: 36.0,
                    projection: if ortho {
                        kite_proto::BlenderProjectionMode::Orthographic
                    } else {
                        kite_proto::BlenderProjectionMode::Perspective
                    },
                    ortho_scale: ortho.then_some(14.0),
                    dof_enabled: !ortho && engine == BlenderRenderEngine::Cycles,
                    dof_fstop: Some(2.8),
                    dof_focus_point: Some([1.0, 1.0, 0.0]),
                    ..Default::default()
                },
                lights: vec![BlenderLightSpec {
                    position: [12.0, 16.0, 14.0],
                    target: [1.0, 1.0, 0.0],
                    color_hex: "#ffffff".to_string(),
                    intensity: 5.5,
                    width: 20.0,
                    height: 20.0,
                }],
                blender_bin_path: caps.resolved_path.clone(),
                output_format: out_fmt,
                view_transform: Some("AgX".to_string()),
                agx_look: Some("AgX - Base Contrast".to_string()),
                look_recipe: Some(look_recipe.clone()),
                render_job_tag: Some("preview".to_string()),
                ..Default::default()
            };

            let mut progress_events = Vec::new();
            let res = core
                .run_blender_render(&staged.stage_id, manifest, |evt| {
                    progress_events.push(evt);
                })
                .expect("live headless Blender render should succeed");

            assert!(res.ok);
            assert_eq!(res.width, 640);
            assert_eq!(res.height, 360);
            assert_eq!(res.stage_id.as_deref(), Some(staged.stage_id.as_str()));
            if run_idx > 0 {
                assert!(res.base_blend_cached, "subsequent render should reuse cached base_<ver>.blend");
                eprintln!(
                    "Warm cached {} ({:?}) 640x360 12spp latency: {} ms",
                    res.engine_used, out_fmt, res.elapsed_ms
                );
            }
            assert!(
                res.blend_path.as_deref().is_some_and(|p| Path::new(p).is_file()),
                ".blend file should exist"
            );
            let render_id = res.render_id.expect("render_id present");
            assert_ne!(render_id, staged.stage_id, "render_id must be distinct from stage_id");
            assert!(!render_ids.contains(&render_id), "every render gets a unique render_id");
            render_ids.push(render_id.clone());

            let (fname, mime, bytes) = core
                .get_blender_render_output(&render_id)
                .expect("cached output should exist");
            if out_fmt == BlenderOutputFormat::Exr {
                assert!(fname.ends_with(".exr"));
                assert_eq!(mime, "image/x-exr");
                assert_eq!(&bytes[0..4], b"\x76\x2f\x31\x01");
            } else {
                assert!(fname.ends_with(".png"));
                assert_eq!(mime, "image/png");
                assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
            }
            assert!(bytes.len() > 256, "output too small: {}", bytes.len());
            assert!(progress_events.iter().any(|p| p.percent == 100));
        }

        // Verify all 4 render outputs remain independently retrievable on the same stage!
        for rid in &render_ids {
            assert!(core.get_blender_render_output(rid).is_ok());
        }
        let _ = fs::remove_dir_all(Path::new(&staged.glb_path).parent().unwrap());
        let _ = fs::remove_dir_all(blender_stage_root().join("_probe"));
    }

    #[test]
    fn live_blender_persistent_worker_streams_real_time_frames_and_stops_cleanly() {
        let _gpu_guard = live_blender_test_lock();
        let core = StudioCore::new(workspace_fixtures_dir());
        let caps = core.probe_blender_bridge(None);
        if !caps.available {
            eprintln!("Skipping persistent live worker test: Blender not installed.");
            return;
        }
        let glb = build_minimal_triangle_glb();
        let staged = core.stage_blender_glb(&glb).expect("stage glb");

        let frame1 = core
            .render_live_blender_frame(
                &staged.stage_id,
                BlenderSceneManifest {
                    engine: BlenderRenderEngine::Eevee,
                    width: 480,
                    height: 270,
                    samples: 8,
                    blender_bin_path: caps.resolved_path.clone(),
                    render_job_tag: Some("live".to_string()),
                    ..Default::default()
                },
            )
            .expect("persistent EEVEE live frame 1");
        let frame2 = core
            .render_live_blender_frame(
                &staged.stage_id,
                BlenderSceneManifest {
                    engine: BlenderRenderEngine::Eevee,
                    width: 480,
                    height: 270,
                    samples: 8,
                    blender_bin_path: caps.resolved_path.clone(),
                    render_job_tag: Some("live".to_string()),
                    ..Default::default()
                },
            )
            .expect("persistent EEVEE live frame 2");
        let frame3 = core
            .render_live_blender_frame(
                &staged.stage_id,
                BlenderSceneManifest {
                    engine: BlenderRenderEngine::Cycles,
                    width: 480,
                    height: 270,
                    samples: 4,
                    denoise: true,
                    blender_bin_path: caps.resolved_path.clone(),
                    render_job_tag: Some("live".to_string()),
                    ..Default::default()
                },
            )
            .expect("persistent Cycles live frame 3");

        let frame4 = core
            .render_live_blender_frame(
                &staged.stage_id,
                BlenderSceneManifest {
                    engine: BlenderRenderEngine::Cycles,
                    width: 480,
                    height: 270,
                    samples: 4,
                    denoise: true,
                    blender_bin_path: caps.resolved_path.clone(),
                    render_job_tag: Some("live".to_string()),
                    ..Default::default()
                },
            )
            .expect("persistent Cycles live frame 4 (warm)");

        assert!(frame2.elapsed_ms < 2500, "warm live EEVEE took {} ms", frame2.elapsed_ms);
        assert!(frame4.elapsed_ms < 3500, "warm live Cycles took {} ms", frame4.elapsed_ms);
        eprintln!(
            "Persistent worker live latency: EEVEE cold={}ms, EEVEE warm={}ms, Cycles init={}ms, Cycles warm={}ms",
            frame1.elapsed_ms, frame2.elapsed_ms, frame3.elapsed_ms, frame4.elapsed_ms
        );
        for rid in [frame1.render_id, frame2.render_id, frame3.render_id, frame4.render_id] {
            let (_fn, mime, bytes) = core
                .get_blender_render_output(&rid.expect("live render_id"))
                .expect("live frame bytes retrievable");
            assert_eq!(mime, "image/png");
            assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        }
        assert!(core.stop_live_blender_worker());
        let _ = fs::remove_dir_all(Path::new(&staged.glb_path).parent().unwrap());
    }

    #[test]
    fn first_use_intro_ack_persists_in_isolated_prefs_file() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "kite_prefs_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let prefs_file = tmp_dir.join("preferences.json");
        let core = StudioCore::new(workspace_fixtures_dir()).with_prefs_path(prefs_file.clone());
        assert_eq!(core.get_blender_intro_ack_version(), 0);

        fs::create_dir_all(&tmp_dir).expect("create test prefs dir");
        fs::write(&prefs_file, r#"{"other_key":"keep_me"}"#).expect("seed prefs");
        let stored = core.acknowledge_blender_intro(1).expect("ack intro");
        assert_eq!(stored, BLENDER_INTRO_CURRENT_VERSION);
        assert_eq!(core.get_blender_intro_ack_version(), 1);

        let raw = fs::read_to_string(&prefs_file).expect("read prefs");
        let parsed: serde_json::Value = serde_json::from_str(&raw).expect("parse prefs");
        assert_eq!(parsed["other_key"], "keep_me");
        assert_eq!(parsed["blender_intro_ack_version"], 1);

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn hybrid_bridge_script_resolution_and_sha_parity() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "kite_bridge_res_test_{}",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&tmp_dir).expect("create temp dir");

        let custom_py = tmp_dir.join("custom_bridge.py");
        fs::write(&custom_py, "# SPDX-License-Identifier: Apache-2.0 OR MIT\n").expect("write custom py");
        let (p1, s1) = resolve_bridge_script_with_override(
            custom_py.to_str(),
            None,
            Some(&tmp_dir),
        )
        .expect("env override resolves");
        assert_eq!(s1, "env:KITE_BLENDER_BRIDGE_PATH");
        assert!(p1.is_file());

        let missing_err = resolve_bridge_script_with_override(
            Some(tmp_dir.join("does_not_exist.py").to_str().unwrap()),
            None,
            Some(&tmp_dir),
        )
        .expect_err("missing override should error");
        assert!(matches!(missing_err, CoreError::InvalidDockingConfig { .. }));

        let repo_bridge = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("scripts")
            .join("kite_blender_bridge.py");
        assert_eq!(
            fs::read_to_string(&repo_bridge).expect("read script"),
            BLENDER_BRIDGE_PY
        );
        let (p2, s2) = resolve_bridge_script_with_override(None, Some(&repo_bridge), Some(&tmp_dir))
            .expect("bundled resource resolves");
        assert_eq!(s2, "bundled_resource");
        assert_eq!(
            fs::canonicalize(&p2).unwrap(),
            fs::canonicalize(&repo_bridge).unwrap()
        );

        let core = StudioCore::new(workspace_fixtures_dir()).with_bundled_bridge_script(repo_bridge);
        let info = core.get_blender_bridge_script_info().expect("script info");
        assert_eq!(info.source, "bundled_resource");
        assert_eq!(info.spdx_license, "Apache-2.0 OR MIT");
        assert!(info.content.contains("KITE_WORKER_READY"));

        let fallback_dir = tmp_dir.join("fallback_stage");
        let (p3, s3) = resolve_bridge_script_with_override(None, None, Some(&fallback_dir))
            .expect("embedded fallback writes script");
        assert_eq!(s3, "embedded_fallback");
        assert_eq!(fs::read_to_string(&p3).unwrap(), BLENDER_BRIDGE_PY);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
