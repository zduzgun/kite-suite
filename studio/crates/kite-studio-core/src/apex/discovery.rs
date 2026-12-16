//! Two-tier passive CPU discovery for KITE Apex, KITE Apex+, and KITE Affinity executables.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use kite_proto::{ApexBinaryTier, ApexProfileDescriptor, DiscoveredApexBinary};
use serde::Deserialize;

use crate::apex::external::{clean_display_path, run_command_with_timeout};
use crate::CoreError;

#[derive(Clone, Debug)]
struct CachedProbe {
    modified_nanos: u128,
    file_len: u64,
    tier: ApexBinaryTier,
    version: Option<String>,
    profiles: Vec<ApexProfileDescriptor>,
}

static PROBE_CACHE: OnceLock<Mutex<BTreeMap<PathBuf, CachedProbe>>> = OnceLock::new();

#[derive(Clone, Debug)]
pub(crate) struct ResolvedBinary {
    pub path: PathBuf,
    pub version: String,
    pub profiles: Vec<ApexProfileDescriptor>,
    pub tier: ApexBinaryTier,
    pub supports_apex_plus: bool,
    pub supports_boltz2_affinity: bool,
    pub supports_universal_rescore: bool,
}

#[derive(Debug, Default, Deserialize)]
struct UserKitePathsConfig {
    #[serde(default)]
    kite_bin_path: Option<String>,
    #[serde(default)]
    affinity_bin_path: Option<String>,
    #[serde(default)]
    extra_bin_dirs: Vec<String>,
}

fn user_paths_json_location() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        std::env::var_os("LOCALAPPDATA")
            .filter(|v| !v.is_empty())
            .map(|root| PathBuf::from(root).join("KITE").join("paths.json"))
    }
    #[cfg(not(windows))]
    {
        if let Some(cfg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
            return Some(PathBuf::from(cfg).join("kite").join("paths.json"));
        }
        std::env::var_os("HOME")
            .filter(|v| !v.is_empty())
            .map(|h| PathBuf::from(h).join(".config").join("kite").join("paths.json"))
    }
}

fn load_user_paths_config() -> UserKitePathsConfig {
    let Some(path) = user_paths_json_location() else {
        return UserKitePathsConfig::default();
    };
    let Ok(bytes) = fs::read(&path) else {
        return UserKitePathsConfig::default();
    };
    parse_user_paths_config(&String::from_utf8_lossy(&bytes))
}

fn parse_user_paths_config(raw: &str) -> UserKitePathsConfig {
    serde_json::from_str::<UserKitePathsConfig>(raw).unwrap_or_default()
}

fn binary_fingerprint(path: &Path) -> (u128, u64) {
    match fs::metadata(path) {
        Ok(m) => {
            let nanos = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (nanos, m.len())
        }
        Err(_) => (0, 0),
    }
}

pub(crate) fn default_profiles_detail() -> Vec<ApexProfileDescriptor> {
    vec![
        ApexProfileDescriptor {
            id: "hop".to_string(),
            label: "Hop (fast)".to_string(),
            engines: vec!["kite3".to_string()],
            is_default: false,
        },
        ApexProfileDescriptor {
            id: "cruise".to_string(),
            label: "Cruise (balanced)".to_string(),
            engines: vec!["qvina2".to_string(), "kite_ga".to_string()],
            is_default: true,
        },
        ApexProfileDescriptor {
            id: "soar".to_string(),
            label: "Soar (deep)".to_string(),
            engines: vec![
                "kite3".to_string(),
                "qvina2".to_string(),
                "kite_ga".to_string(),
            ],
            is_default: false,
        },
        ApexProfileDescriptor {
            id: "apex".to_string(),
            label: "Apex (max)".to_string(),
            engines: vec![
                "kite3".to_string(),
                "qvina2".to_string(),
                "gnina".to_string(),
                "kite_ga".to_string(),
            ],
            is_default: false,
        },
    ]
}

fn looks_like_engine_list(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    trimmed.split('+').all(|tok| {
        let t = tok.trim();
        !t.is_empty()
            && t.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    })
}

/// Parses `kite profiles` stdout lines across both classic spacing (`"  "`) and compact
/// Prototype 3 single-space separation (`"apex+   Apex+ (4 physical + Boltz-2 RePaint diffusion) kite3 + qvina2 + ..."`).
pub(crate) fn parse_profiles_stdout(text: &str) -> Vec<ApexProfileDescriptor> {
    let mut parsed = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut ws = trimmed.splitn(2, char::is_whitespace);
        let id = ws.next().unwrap_or("").trim().to_ascii_lowercase();
        let rest = ws.next().unwrap_or("").trim();
        if !matches!(id.as_str(), "hop" | "cruise" | "soar" | "apex" | "apex+") {
            continue;
        }

        let (label, engines_part) = if let Some(idx) = rest.rfind("  ") {
            (rest[..idx].trim(), rest[idx..].trim())
        } else if let Some(paren_idx) = rest.rfind(") ") {
            let after_paren = rest[paren_idx + 2..].trim();
            if looks_like_engine_list(after_paren) {
                (rest[..=paren_idx].trim(), after_paren)
            } else {
                (id.as_str(), rest)
            }
        } else if looks_like_engine_list(rest) {
            (id.as_str(), rest)
        } else {
            (id.as_str(), "")
        };

        let engines: Vec<String> = engines_part
            .split('+')
            .map(|e| e.trim().to_ascii_lowercase())
            .filter(|e| !e.is_empty())
            .collect();
        parsed.push(ApexProfileDescriptor {
            id: id.clone(),
            label: if label.is_empty() {
                id.clone()
            } else {
                label.to_string()
            },
            engines,
            is_default: id == "cruise" || label.to_ascii_lowercase().contains("default"),
        });
    }
    if parsed.is_empty() {
        default_profiles_detail()
    } else {
        parsed
    }
}

pub(crate) fn classify_binary_tier(
    path: &Path,
    version_out: Option<&str>,
    profiles: &[ApexProfileDescriptor],
    help_text: Option<&str>,
) -> (ApexBinaryTier, bool) {
    let fname = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ver_low = version_out.unwrap_or("").to_ascii_lowercase();
    let help_low = help_text.unwrap_or("").to_ascii_lowercase();

    let has_apex_plus_profile = profiles
        .iter()
        .any(|p| p.id == "apex+" || p.engines.iter().any(|e| e == "kite2"));

    if has_apex_plus_profile
        || fname.contains("apex-plus-aff")
        || ver_low.contains("kite-apex-plus-aff")
        || help_low.contains("kite-apex-plus-aff")
        || (help_low.contains("apex+") && help_low.contains("dock"))
    {
        return (ApexBinaryTier::ApexPlusAffinity, false);
    }

    if (help_low.contains("kite-affinity") || fname == "kite-affinity")
        && !help_low.contains("kite-apex-aff")
        && !ver_low.contains("kite dock")
    {
        return (ApexBinaryTier::AffinityOnly, true);
    }

    if fname.contains("apex-aff")
        || ver_low.contains("kite-apex-aff")
        || ver_low.contains("affinity")
        || help_low.contains("--affinity")
        || help_low.contains("rescore-batch")
    {
        return (ApexBinaryTier::ApexAffinity, false);
    }

    (ApexBinaryTier::ClassicApex, false)
}

fn probe_binary_metadata(path: &Path) -> CachedProbe {
    let (mtime, file_len) = binary_fingerprint(path);
    let cache = PROBE_CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&key) {
            if hit.modified_nanos == mtime && hit.file_len == file_len {
                return hit.clone();
            }
        }
    }

    let fname = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Standalone `kite-affinity` exits non-zero on `--version` / `profiles` but responds in <100 ms to `--help`.
    if fname == "kite-affinity" {
        let help_text = run_command_with_timeout(path, &["--help".to_string()], None, 3)
            .ok()
            .map(|o| {
                let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
                if s.trim().is_empty() {
                    s = String::from_utf8_lossy(&o.stderr).into_owned();
                }
                s
            });
        let (tier, _) = classify_binary_tier(path, None, &[], help_text.as_deref());
        let version = help_text
            .as_deref()
            .and_then(|t| t.lines().next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        let probe = CachedProbe {
            modified_nanos: mtime,
            file_len,
            tier,
            version,
            profiles: Vec::new(),
        };
        if let Ok(mut guard) = cache.lock() {
            guard.insert(key, probe.clone());
        }
        return probe;
    }

    let version = run_command_with_timeout(path, &["--version".to_string()], None, 4)
        .ok()
        .filter(|o| o.success)
        .and_then(|o| {
            let text = String::from_utf8_lossy(&o.stdout).trim().to_string();
            (!text.is_empty()).then_some(text)
        });

    let profiles = run_command_with_timeout(path, &["profiles".to_string()], None, 4)
        .ok()
        .filter(|o| o.success)
        .map(|o| parse_profiles_stdout(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_else(default_profiles_detail);

    // Check `--help` ONLY when filename + `--version` + `profiles` didn't already confirm Apex+/Affinity.
    let preliminary = classify_binary_tier(path, version.as_deref(), &profiles, None);
    let help_text = if preliminary.0 == ApexBinaryTier::ClassicApex {
        run_command_with_timeout(path, &["--help".to_string()], None, 3)
            .ok()
            .map(|o| {
                let out = String::from_utf8_lossy(&o.stdout).into_owned();
                if out.trim().is_empty() {
                    String::from_utf8_lossy(&o.stderr).into_owned()
                } else {
                    out
                }
            })
    } else {
        None
    };

    let (tier, _) = classify_binary_tier(
        path,
        version.as_deref(),
        &profiles,
        help_text.as_deref(),
    );

    let probe = CachedProbe {
        modified_nanos: mtime,
        file_len,
        tier,
        version: version.or_else(|| {
            help_text
                .as_deref()
                .and_then(|t| t.lines().next())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        }),
        profiles,
    };

    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, probe.clone());
    }
    probe
}

fn tier_flags(tier: ApexBinaryTier) -> (bool, bool, bool) {
    match tier {
        ApexBinaryTier::ClassicApex => (false, false, false),
        ApexBinaryTier::ApexAffinity => (false, true, true),
        ApexBinaryTier::ApexPlusAffinity => (true, true, true),
        ApexBinaryTier::AffinityOnly => (false, true, true),
    }
}

fn build_resolved_binary(path: PathBuf, probe: CachedProbe) -> ResolvedBinary {
    let (supports_apex_plus, supports_boltz2_affinity, supports_universal_rescore) =
        tier_flags(probe.tier);
    ResolvedBinary {
        path,
        version: probe.version.unwrap_or_else(|| "kite-external".to_string()),
        profiles: if probe.profiles.is_empty() {
            default_profiles_detail()
        } else {
            probe.profiles
        },
        tier: probe.tier,
        supports_apex_plus,
        supports_boltz2_affinity,
        supports_universal_rescore,
    }
}

fn platform_binary_filenames(stems: &[&str]) -> Vec<String> {
    let mut names = Vec::with_capacity(stems.len() * if cfg!(windows) { 2 } else { 1 });
    for stem in stems {
        if cfg!(windows) {
            names.push(format!("{stem}.exe"));
        }
        names.push((*stem).to_string());
    }
    names
}

fn find_in_path_candidates(stems: &[&str]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Some(path_os) = std::env::var_os("PATH") else {
        return out;
    };
    let names = platform_binary_filenames(stems);
    for dir in std::env::split_paths(&path_os) {
        for name in &names {
            let cand = dir.join(name);
            if cand.is_file() {
                out.push(cand);
            }
        }
    }
    out
}

fn expand_binary_candidates_in_dir(path: &Path, stems: &[&str]) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    if !path.is_dir() {
        return Vec::new();
    }
    let names = platform_binary_filenames(stems);
    let platform_subdir = if cfg!(windows) {
        "windows"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        ""
    };
    let mut found = Vec::new();
    for name in &names {
        let direct = path.join(name);
        if direct.is_file() {
            found.push(direct);
        }
        if !platform_subdir.is_empty() {
            let nested = path.join(platform_subdir).join(name);
            if nested.is_file() {
                found.push(nested);
            }
        }
        let bin_sub = path.join("bin");
        if bin_sub.is_dir() {
            let bin_direct = bin_sub.join(name);
            if bin_direct.is_file() {
                found.push(bin_direct);
            }
            if !platform_subdir.is_empty() {
                let bin_nested = bin_sub.join(platform_subdir).join(name);
                if bin_nested.is_file() {
                    found.push(bin_nested);
                }
            }
        }
    }
    found
}

fn expand_kite_binary_candidate(path: &Path) -> Option<PathBuf> {
    expand_binary_candidates_in_dir(
        path,
        &["kite-apex-plus-aff", "kite-apex-aff", "kite"],
    )
    .into_iter()
    .next()
}

fn collect_search_dirs(
    bundled_bin_dir: Option<&Path>,
    user_cfg: &UserKitePathsConfig,
) -> Vec<(PathBuf, &'static str)> {
    let mut dirs = Vec::new();
    if let Some(dir_list) = std::env::var_os("KITE_APEX_BIN_DIR") {
        for dir in std::env::split_paths(&dir_list) {
            if !dir.as_os_str().is_empty() {
                dirs.push((dir, "KITE_APEX_BIN_DIR"));
            }
        }
    }
    if let Some(bdir) = bundled_bin_dir {
        dirs.push((bdir.to_path_buf(), "bundled_bin_dir"));
    }
    for dir in &user_cfg.extra_bin_dirs {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            dirs.push((PathBuf::from(trimmed), "paths.json"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push((dir.to_path_buf(), "bundled_exe_dir"));
            dirs.push((dir.join("bin"), "bundled_bin_dir"));
        }
    }
    if cfg!(debug_assertions) || std::env::var_os("KITE_ALLOW_CWD_BIN").is_some() {
        if let Ok(cwd) = std::env::current_dir() {
            dirs.push((cwd.join("bin"), "workspace_bin_dir"));
        }
    }

    #[cfg(windows)]
    {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let trimmed = local_app_data.trim();
            if !trimmed.is_empty() {
                dirs.push((PathBuf::from(trimmed).join("KITE").join("bin"), "user_local_bin"));
            }
        }
        if let Ok(profile) = std::env::var("USERPROFILE") {
            let trimmed = profile.trim();
            if !trimmed.is_empty() {
                dirs.push((PathBuf::from(trimmed).join(".kite").join("bin"), "user_home_bin"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            let trimmed = home.trim();
            if !trimmed.is_empty() {
                let home_path = PathBuf::from(trimmed);
                dirs.push((home_path.join(".kite").join("bin"), "user_home_bin"));
                dirs.push((home_path.join(".local").join("bin"), "user_local_bin"));
            }
        }
        dirs.push((PathBuf::from("/usr/local/bin"), "system_local_bin"));
    }

    dirs
}

/// Discovers installed or bundled `kite` / `kite-apex-aff` / `kite-apex-plus-aff` (and companion
/// `kite-affinity` rescorer) binaries on the host machine using strictly CPU-only probes.
pub fn discover_kite_binaries() -> Vec<DiscoveredApexBinary> {
    discover_binaries_for_stems(
        None,
        &["kite-apex-plus-aff", "kite-apex-aff", "kite"],
        true,
    )
}

/// Discovers standalone `kite-affinity` companion executables (`Tier 2`).
pub fn discover_affinity_binaries(bundled_bin_dir: Option<&Path>) -> Vec<DiscoveredApexBinary> {
    discover_binaries_for_stems(bundled_bin_dir, &["kite-affinity"], false)
}

fn discover_binaries_for_stems(
    bundled_bin_dir: Option<&Path>,
    stems: &[&str],
    is_primary_dock: bool,
) -> Vec<DiscoveredApexBinary> {
    let user_cfg = load_user_paths_config();
    let mut raw_candidates: Vec<(PathBuf, &'static str)> = Vec::new();

    if is_primary_dock {
        if let Ok(env_val) = std::env::var("KITE_BIN_PATH") {
            let trimmed = env_val.trim();
            if !trimmed.is_empty() {
                raw_candidates.push((PathBuf::from(trimmed), "KITE_BIN_PATH"));
            }
        }
        if let Some(cfg_bin) = user_cfg.kite_bin_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            raw_candidates.push((PathBuf::from(cfg_bin), "paths.json"));
        }
    } else {
        if let Ok(env_val) = std::env::var("KITE_AFFINITY_BIN_PATH") {
            let trimmed = env_val.trim();
            if !trimmed.is_empty() {
                raw_candidates.push((PathBuf::from(trimmed), "KITE_AFFINITY_BIN_PATH"));
            }
        }
        if let Some(cfg_bin) = user_cfg
            .affinity_bin_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            raw_candidates.push((PathBuf::from(cfg_bin), "paths.json"));
        }
    }

    for (dir, source) in collect_search_dirs(bundled_bin_dir, &user_cfg) {
        for cand in expand_binary_candidates_in_dir(&dir, stems) {
            raw_candidates.push((cand, source));
        }
    }
    for path_cand in find_in_path_candidates(stems) {
        raw_candidates.push((path_cand, "PATH"));
    }

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut discovered = Vec::new();

    for (raw_path, source) in raw_candidates {
        let resolved_paths: Vec<PathBuf> = if raw_path.is_file() {
            vec![raw_path]
        } else {
            expand_binary_candidates_in_dir(&raw_path, stems)
        };
        for path in resolved_paths {
            let norm_key = path
                .canonicalize()
                .unwrap_or_else(|_| path.clone())
                .display()
                .to_string()
                .to_ascii_lowercase();
            if !seen.insert(norm_key) {
                continue;
            }
            let probe = probe_binary_metadata(&path);
            if !is_primary_dock && probe.tier == ApexBinaryTier::ClassicApex {
                continue;
            }
            let (supports_apex_plus, supports_boltz2_affinity, supports_universal_rescore) =
                tier_flags(probe.tier);
            discovered.push(DiscoveredApexBinary {
                path: clean_display_path(&path),
                version: probe.version,
                source: source.to_string(),
                tier: probe.tier,
                supports_apex_plus,
                supports_boltz2_affinity,
                supports_universal_rescore,
            });
        }
    }

    discovered
}

/// Resolves the active `kite` / `kite-apex-aff` / `kite-apex-plus-aff` docking binary,
/// failing explicitly if an explicit override or env var does not resolve to an executable.
pub(crate) fn resolve_kite_binary(explicit_path: Option<&str>) -> Result<ResolvedBinary, CoreError> {
    if let Some(raw) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
        let raw_path = PathBuf::from(raw);
        let p = expand_kite_binary_candidate(&raw_path).ok_or_else(|| {
            CoreError::UnavailableKiteBinary(format!(
                "configured KITE Apex binary path does not resolve to an executable file: {raw}"
            ))
        })?;
        let probe = probe_binary_metadata(&p);
        return Ok(build_resolved_binary(p, probe));
    }

    if let Ok(env_val) = std::env::var("KITE_BIN_PATH") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let env_path = PathBuf::from(trimmed);
            let p = expand_kite_binary_candidate(&env_path).ok_or_else(|| {
                CoreError::UnavailableKiteBinary(format!(
                    "KITE_BIN_PATH points to missing binary or directory without kite executable: {trimmed}"
                ))
            })?;
            let probe = probe_binary_metadata(&p);
            return Ok(build_resolved_binary(p, probe));
        }
    }

    let discovered = discover_kite_binaries();
    if let Some(first) = discovered.into_iter().next() {
        let p = PathBuf::from(&first.path);
        let probe = probe_binary_metadata(&p);
        return Ok(build_resolved_binary(p, probe));
    }

    Err(CoreError::UnavailableKiteBinary(
        "No KITE Apex (`kite`, `kite-apex-aff`, or `kite-apex-plus-aff`) executable found. Set KITE_BIN_PATH, configure paths.json / Binary Path in KITE Studio, or place the binary next to KITE Studio.".to_string(),
    ))
}

/// Resolves the active KITE executable for `profile`, falling back to a discovered `Apex+`
/// binary if no explicit per-request override was given and the default binary lacks `apex+`.
pub(crate) fn resolve_kite_binary_for_profile(
    explicit_path: Option<&str>,
    profile: kite_proto::KiteProfile,
) -> Result<ResolvedBinary, CoreError> {
    resolve_kite_binary_for_job(explicit_path, profile, false)
}

fn select_kite_candidate_for_job(
    discovered: &[DiscoveredApexBinary],
    needs_plus: bool,
    wants_affinity: bool,
) -> Option<&DiscoveredApexBinary> {
    discovered
        .iter()
        .find(|b| (!needs_plus || b.supports_apex_plus) && (!wants_affinity || b.supports_boltz2_affinity))
        .or_else(|| {
            needs_plus
                .then(|| discovered.iter().find(|b| b.supports_apex_plus))
                .flatten()
        })
}

/// Resolves the best KITE executable for `profile` and optional `wants_affinity`, preferring a
/// discovered `ApexPlusAffinity` / `ApexAffinity` binary when the default binary lacks required tiers
/// and no explicit per-request path override was supplied.
pub(crate) fn resolve_kite_binary_for_job(
    explicit_path: Option<&str>,
    profile: kite_proto::KiteProfile,
    wants_affinity: bool,
) -> Result<ResolvedBinary, CoreError> {
    if let Some(raw) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_kite_binary(Some(raw));
    }
    let primary = resolve_kite_binary(None)?;
    let needs_plus = profile == kite_proto::KiteProfile::ApexPlus && !primary.supports_apex_plus;
    let needs_aff = wants_affinity && !primary.supports_boltz2_affinity;
    if needs_plus || needs_aff {
        let discovered = discover_kite_binaries();
        if let Some(cand) = select_kite_candidate_for_job(&discovered, needs_plus, wants_affinity) {
            let p = PathBuf::from(&cand.path);
            let probe = probe_binary_metadata(&p);
            return Ok(build_resolved_binary(p, probe));
        }
    }
    Ok(primary)
}

/// Resolves the best Tier 2 Boltz-2 GPU affinity binary (`ApexPlusAffinity` / `ApexAffinity` / `kite-affinity`).
pub(crate) fn resolve_affinity_binary(
    explicit_path: Option<&str>,
    bundled_bin_dir: Option<&Path>,
) -> Result<ResolvedBinary, CoreError> {
    resolve_affinity_binary_inner(explicit_path, bundled_bin_dir, false)
}

/// Resolves an affinity-capable binary, falling through to auto-discovery if `explicit_path` is a
/// classic docking-only binary (`ClassicApex`) configured in Tab 1.
pub(crate) fn resolve_affinity_binary_with_fallback(
    explicit_path: Option<&str>,
    bundled_bin_dir: Option<&Path>,
) -> Result<ResolvedBinary, CoreError> {
    resolve_affinity_binary_inner(explicit_path, bundled_bin_dir, true)
}

fn resolve_affinity_binary_inner(
    explicit_path: Option<&str>,
    bundled_bin_dir: Option<&Path>,
    allow_fallback_on_classic: bool,
) -> Result<ResolvedBinary, CoreError> {
    let mut non_affinity_err: Option<CoreError> = None;
    if let Some(raw) = explicit_path.map(str::trim).filter(|s| !s.is_empty()) {
        let raw_path = PathBuf::from(raw);
        let cand_opt = expand_binary_candidates_in_dir(
            &raw_path,
            &["kite-apex-plus-aff", "kite-apex-aff", "kite-affinity"],
        )
        .into_iter()
        .next();
        if let Some(p) = cand_opt {
            let probe = probe_binary_metadata(&p);
            if tier_flags(probe.tier).1 {
                return Ok(build_resolved_binary(p, probe));
            }
            let err = CoreError::UnavailableKiteBinary(format!(
                "binary `{}` does not support Boltz-2 GPU Affinity",
                clean_display_path(&p)
            ));
            if !allow_fallback_on_classic {
                return Err(err);
            }
            non_affinity_err = Some(err);
        } else if !allow_fallback_on_classic || raw_path.is_file() {
            return Err(CoreError::UnavailableKiteBinary(format!(
                "configured affinity binary path does not resolve to an executable: {raw}"
            )));
        }
    }

    if let Ok(env_val) = std::env::var("KITE_AFFINITY_BIN_PATH") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let env_path = PathBuf::from(trimmed);
            let p = expand_binary_candidates_in_dir(
                &env_path,
                &["kite-apex-plus-aff", "kite-apex-aff", "kite-affinity"],
            )
            .into_iter()
            .next()
            .ok_or_else(|| {
                CoreError::UnavailableKiteBinary(format!(
                    "KITE_AFFINITY_BIN_PATH points to missing executable: {trimmed}"
                ))
            })?;
            let probe = probe_binary_metadata(&p);
            if tier_flags(probe.tier).1 {
                return Ok(build_resolved_binary(p, probe));
            }
        }
    }

    if let Ok(primary) = resolve_kite_binary(None) {
        if primary.supports_universal_rescore {
            return Ok(primary);
        }
    }

    if let Some(cand) = discover_kite_binaries()
        .into_iter()
        .find(|b| b.supports_universal_rescore)
    {
        let p = PathBuf::from(&cand.path);
        let probe = probe_binary_metadata(&p);
        return Ok(build_resolved_binary(p, probe));
    }

    let companion = discover_affinity_binaries(bundled_bin_dir);
    if let Some(first) = companion.into_iter().next() {
        let p = PathBuf::from(&first.path);
        let probe = probe_binary_metadata(&p);
        return Ok(build_resolved_binary(p, probe));
    }

    Err(non_affinity_err.unwrap_or_else(|| {
        CoreError::UnavailableKiteBinary(
            "No Boltz-2 GPU Affinity binary (`kite-apex-plus-aff`, `kite-apex-aff`, or `kite-affinity`) found on host. Configure paths.json or KITE_AFFINITY_BIN_PATH.".to_string(),
        )
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_classic_and_apex_plus_single_space_profiles() {
        let sample = "\
hop     Hop (fast)                                   kite_ga
cruise  Cruise (balanced, default)                   qvina2 + kite_ga
soar    Soar (deep)                                  qvina2 + gnina + kite_ga
apex    Apex (max 4-engine physical)                 kite3 + qvina2 + gnina + kite_ga
apex+   Apex+ (4 physical + Boltz-2 RePaint diffusion) kite3 + qvina2 + gnina + kite_ga + kite2
";
        let profiles = parse_profiles_stdout(sample);
        assert_eq!(profiles.len(), 5);
        assert_eq!(profiles[4].id, "apex+");
        assert_eq!(
            profiles[4].label,
            "Apex+ (4 physical + Boltz-2 RePaint diffusion)"
        );
        assert_eq!(
            profiles[4].engines,
            vec!["kite3", "qvina2", "gnina", "kite_ga", "kite2"]
        );
        assert!(profiles[1].is_default);
    }

    #[test]
    fn classifies_all_four_binary_tiers_accurately() {
        let profiles_plus = parse_profiles_stdout(
            "apex+   Apex+ (4 physical + Boltz-2 RePaint diffusion) kite3 + qvina2 + gnina + kite_ga + kite2",
        );
        assert_eq!(
            classify_binary_tier(
                Path::new("C:/bin/kite-apex-plus-aff.exe"),
                Some("kite-apex-plus-aff 1.0.0-alpha.4"),
                &profiles_plus,
                None
            ),
            (ApexBinaryTier::ApexPlusAffinity, false)
        );
        assert_eq!(
            classify_binary_tier(
                Path::new("C:/bin/kite-apex-aff.exe"),
                Some("kite-apex-aff 1.0.0-alpha.4"),
                &default_profiles_detail(),
                None
            ),
            (ApexBinaryTier::ApexAffinity, false)
        );
        assert_eq!(
            classify_binary_tier(
                Path::new("C:/bin/kite-affinity.exe"),
                None,
                &[],
                Some("kite-affinity (Prototype 1) — Universal Python-Free Pure-Rust/PTX")
            ),
            (ApexBinaryTier::AffinityOnly, true)
        );
        assert_eq!(
            classify_binary_tier(
                Path::new("C:/bin/kite.exe"),
                Some("kite 1.0.0-alpha.5.standalone.4"),
                &default_profiles_detail(),
                Some("Usage: kite dock [--mode hop|cruise|soar|apex]")
            ),
            (ApexBinaryTier::ClassicApex, false)
        );
    }

    #[test]
    fn parses_paths_json_user_config() {
        let cfg = parse_user_paths_config(
            r#"{"extra_bin_dirs": ["C:\\Kite\\dist"], "affinity_bin_path": "C:\\Kite\\kite-affinity.exe"}"#,
        );
        assert_eq!(cfg.extra_bin_dirs, vec![r"C:\Kite\dist"]);
        assert_eq!(
            cfg.affinity_bin_path.as_deref(),
            Some(r"C:\Kite\kite-affinity.exe")
        );
    }

    #[test]
    fn select_kite_candidate_prefers_matching_tier_over_classic() {
        let binaries = vec![
            DiscoveredApexBinary {
                path: r"C:\old\kite.exe".to_string(),
                version: Some("1.0.0-alpha.5.standalone.4".to_string()),
                source: "KITE_BIN_PATH".to_string(),
                tier: ApexBinaryTier::ClassicApex,
                supports_apex_plus: false,
                supports_boltz2_affinity: false,
                supports_universal_rescore: false,
            },
            DiscoveredApexBinary {
                path: r"C:\new\kite-apex-aff.exe".to_string(),
                version: Some("1.0.0-alpha.4".to_string()),
                source: "paths.json".to_string(),
                tier: ApexBinaryTier::ApexAffinity,
                supports_apex_plus: false,
                supports_boltz2_affinity: true,
                supports_universal_rescore: true,
            },
            DiscoveredApexBinary {
                path: r"C:\new\kite-apex-plus-aff.exe".to_string(),
                version: Some("1.0.0-alpha.4".to_string()),
                source: "paths.json".to_string(),
                tier: ApexBinaryTier::ApexPlusAffinity,
                supports_apex_plus: true,
                supports_boltz2_affinity: true,
                supports_universal_rescore: true,
            },
        ];
        assert_eq!(
            select_kite_candidate_for_job(&binaries, false, true).map(|b| b.tier),
            Some(ApexBinaryTier::ApexAffinity)
        );
        assert_eq!(
            select_kite_candidate_for_job(&binaries, true, true).map(|b| b.tier),
            Some(ApexBinaryTier::ApexPlusAffinity)
        );
    }
}
