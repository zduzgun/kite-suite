//! OS-protected credential & configuration persistence with origin-bound anti-leak guarantees (`SEC-01`).

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use kite_proto::{
    CopilotConfig, CopilotConfigView, CopilotProviderKind, DiscoveredCliBinary, KiteErrorCode,
    ProviderCredentialStatus, StructuredError,
};
use kite_studio_core::agent_state_dir;
use serde::{Deserialize, Serialize};

use super::http_client::parse_and_validate_url;
use super::providers::local_cli::discover_local_clis;

pub const GEMINI_FIXED_ORIGIN: &str = "https://generativelanguage.googleapis.com:443";
pub const ANTHROPIC_FIXED_ORIGIN: &str = "https://api.anthropic.com:443";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredCredentialRecord {
    bound_origin: String,
    key_hint: String,
    protected_payload: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct CredentialFile {
    records: BTreeMap<String, StoredCredentialRecord>,
}

/// Persists non-secret `CopilotConfig` and OS-protected origin-bound credentials.
pub struct CredentialStore {
    root_dir: PathBuf,
}

impl CredentialStore {
    pub fn default_store() -> Self {
        Self {
            root_dir: agent_state_dir().join("copilot"),
        }
    }

    pub fn with_dir(dir: PathBuf) -> Self {
        Self { root_dir: dir }
    }

    fn config_path(&self) -> PathBuf {
        self.root_dir.join("config.json")
    }

    fn credentials_path(&self) -> PathBuf {
        self.root_dir.join("credentials.json")
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn load_config(&self) -> CopilotConfig {
        let Ok(bytes) = fs::read(self.config_path()) else {
            return CopilotConfig::default();
        };
        serde_json::from_slice::<CopilotConfig>(&bytes).unwrap_or_default()
    }

    fn load_cred_file(&self) -> CredentialFile {
        let Ok(bytes) = fs::read(self.credentials_path()) else {
            return CredentialFile::default();
        };
        serde_json::from_slice::<CredentialFile>(&bytes).unwrap_or_default()
    }

    fn save_cred_file(&self, file: &CredentialFile) -> Result<(), StructuredError> {
        let bytes = serde_json::to_vec_pretty(file).map_err(|e| StructuredError {
            code: KiteErrorCode::IoError,
            message: format!("Failed serializing Co-Pilot credential metadata: {e}"),
            field: None,
            detail: None,
        })?;
        write_owner_only_atomic(&self.credentials_path(), &bytes)
    }

    /// Saves `CopilotConfig`, validating `openai_compat.base_url` against SSRF and
    /// clearing any stored `openai_compat` API key if the destination origin changed.
    pub fn save_config(
        &self,
        mut next: CopilotConfig,
        forbidden_ports: &[u16],
    ) -> Result<CopilotConfigView, StructuredError> {
        let parsed_openai =
            parse_and_validate_url(&next.openai_compat.base_url, false, forbidden_ports)?;
        next.openai_compat.base_url = next.openai_compat.base_url.trim().to_string();
        next.openai_compat.model = next.openai_compat.model.trim().to_string();
        next.gemini.model = next.gemini.model.trim().to_string();
        next.anthropic.model = next.anthropic.model.trim().to_string();
        if let Some(ref m) = next.local_cli.model {
            let trimmed = m.trim().to_string();
            next.local_cli.model = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            };
        }

        let mut creds = self.load_cred_file();
        if let Some(existing) = creds.records.get(provider_slug(CopilotProviderKind::OpenAiCompat))
        {
            if existing.bound_origin != parsed_openai.origin_key {
                creds
                    .records
                    .remove(provider_slug(CopilotProviderKind::OpenAiCompat));
                self.save_cred_file(&creds)?;
            }
        }

        let cfg_bytes = serde_json::to_vec_pretty(&next).map_err(|e| StructuredError {
            code: KiteErrorCode::IoError,
            message: format!("Failed serializing Co-Pilot configuration: {e}"),
            field: None,
            detail: None,
        })?;
        write_owner_only_atomic(&self.config_path(), &cfg_bytes)?;
        Ok(self.build_view_for_config(&next, forbidden_ports))
    }

    /// Encrypts and stores an API key bound strictly to `origin_key`.
    pub fn set_api_key(
        &self,
        provider: CopilotProviderKind,
        raw_api_key: &str,
        base_url_override: Option<&str>,
        forbidden_ports: &[u16],
    ) -> Result<CopilotConfigView, StructuredError> {
        let secret = raw_api_key.trim();
        if secret.is_empty() {
            return Err(StructuredError {
                code: KiteErrorCode::InvalidDockingConfig,
                message: "API key must not be empty.".to_string(),
                field: Some("api_key".to_string()),
                detail: None,
            });
        }
        if secret.chars().any(|c| c.is_control() || matches!(c, '\r' | '\n')) {
            return Err(StructuredError {
                code: KiteErrorCode::AccessDenied,
                message: "API key contains disallowed control characters.".to_string(),
                field: Some("api_key".to_string()),
                detail: None,
            });
        }

        let mut cfg = self.load_config();
        let mut cfg_dirty = false;
        let prior_configured = self.build_view_for_config(&cfg, forbidden_ports).configured;
        if !prior_configured && cfg.active_provider != provider {
            cfg.active_provider = provider;
            cfg_dirty = true;
        }
        let origin_key = match provider {
            CopilotProviderKind::Gemini => GEMINI_FIXED_ORIGIN.to_string(),
            CopilotProviderKind::Anthropic => ANTHROPIC_FIXED_ORIGIN.to_string(),
            CopilotProviderKind::OpenAiCompat => {
                let candidate_url = base_url_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(cfg.openai_compat.base_url.as_str());
                let parsed = parse_and_validate_url(candidate_url, false, forbidden_ports)?;
                if candidate_url != cfg.openai_compat.base_url {
                    cfg.openai_compat.base_url = candidate_url.to_string();
                    cfg_dirty = true;
                }
                parsed.origin_key
            }
            CopilotProviderKind::LocalCli => {
                return Err(StructuredError {
                    code: KiteErrorCode::InvalidDockingConfig,
                    message: "Local CLI provider authenticates via your existing claude/codex CLI login; no API key is stored here.".to_string(),
                    field: Some("provider".to_string()),
                    detail: None,
                })
            }
        };

        if cfg_dirty {
            let cfg_bytes = serde_json::to_vec_pretty(&cfg).map_err(|e| StructuredError {
                code: KiteErrorCode::IoError,
                message: format!("Failed updating Co-Pilot config: {e}"),
                field: None,
                detail: None,
            })?;
            write_owner_only_atomic(&self.config_path(), &cfg_bytes)?;
        }

        let protected = protect_secret(secret)?;
        let mut creds = self.load_cred_file();
        creds.records.insert(
            provider_slug(provider).to_string(),
            StoredCredentialRecord {
                bound_origin: origin_key,
                key_hint: mask_key_hint(secret),
                protected_payload: protected,
            },
        );
        self.save_cred_file(&creds)?;
        Ok(self.build_view_for_config(&cfg, forbidden_ports))
    }

    pub fn clear_api_key(
        &self,
        provider: CopilotProviderKind,
        forbidden_ports: &[u16],
    ) -> Result<CopilotConfigView, StructuredError> {
        let mut creds = self.load_cred_file();
        creds.records.remove(provider_slug(provider));
        self.save_cred_file(&creds)?;
        let cfg = self.load_config();
        Ok(self.build_view_for_config(&cfg, forbidden_ports))
    }

    /// Resolves and decrypts a stored secret ONLY if its `bound_origin` exactly matches `expected_origin`.
    pub fn resolve_api_key(
        &self,
        provider: CopilotProviderKind,
        expected_origin: &str,
    ) -> Result<Option<String>, StructuredError> {
        let creds = self.load_cred_file();
        let Some(rec) = creds.records.get(provider_slug(provider)) else {
            return Ok(None);
        };
        if rec.bound_origin != expected_origin {
            return Ok(None);
        }
        unprotect_secret(&rec.protected_payload).map(Some)
    }

    pub fn config_view(&self, forbidden_ports: &[u16]) -> CopilotConfigView {
        let cfg = self.load_config();
        self.build_view_for_config(&cfg, forbidden_ports)
    }

    pub fn build_view_for_config(
        &self,
        cfg: &CopilotConfig,
        forbidden_ports: &[u16],
    ) -> CopilotConfigView {
        let creds = self.load_cred_file();
        let openai_parsed =
            parse_and_validate_url(&cfg.openai_compat.base_url, false, forbidden_ports).ok();

        let openai_status = status_for_provider(
            &creds,
            CopilotProviderKind::OpenAiCompat,
            openai_parsed.as_ref().map(|u| u.origin_key.as_str()),
        );
        let gemini_status =
            status_for_provider(&creds, CopilotProviderKind::Gemini, Some(GEMINI_FIXED_ORIGIN));
        let anthropic_status = status_for_provider(
            &creds,
            CopilotProviderKind::Anthropic,
            Some(ANTHROPIC_FIXED_ORIGIN),
        );
        let discovered_clis: Vec<DiscoveredCliBinary> = discover_local_clis();

        let configured = match cfg.active_provider {
            CopilotProviderKind::OpenAiCompat => openai_parsed.as_ref().is_some_and(|u| {
                (u.is_loopback && !cfg.openai_compat.model.trim().is_empty())
                    || openai_status.has_api_key
            }),
            CopilotProviderKind::Gemini => gemini_status.has_api_key,
            CopilotProviderKind::Anthropic => anthropic_status.has_api_key,
            CopilotProviderKind::LocalCli => discovered_clis
                .iter()
                .any(|c| c.flavor == cfg.local_cli.flavor && c.available),
        };

        CopilotConfigView {
            config: cfg.clone(),
            configured,
            openai_compat_auth: openai_status,
            gemini_auth: gemini_status,
            anthropic_auth: anthropic_status,
            discovered_clis,
        }
    }
}

fn provider_slug(kind: CopilotProviderKind) -> &'static str {
    match kind {
        CopilotProviderKind::OpenAiCompat => "openai_compat",
        CopilotProviderKind::Gemini => "gemini",
        CopilotProviderKind::Anthropic => "anthropic",
        CopilotProviderKind::LocalCli => "local_cli",
    }
}

fn status_for_provider(
    creds: &CredentialFile,
    kind: CopilotProviderKind,
    expected_origin: Option<&str>,
) -> ProviderCredentialStatus {
    let Some(rec) = creds.records.get(provider_slug(kind)) else {
        return ProviderCredentialStatus::default();
    };
    let origin_matches = expected_origin.is_some_and(|o| o == rec.bound_origin);
    if !origin_matches {
        return ProviderCredentialStatus::default();
    }
    ProviderCredentialStatus {
        has_api_key: true,
        key_hint: Some(rec.key_hint.clone()),
        bound_origin: Some(rec.bound_origin.clone()),
    }
}

/// Produces a minimal masked key hint showing only the last 4 characters for long keys.
pub fn mask_key_hint(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() < 10 {
        return "••••".to_string();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("••••{tail}")
}

/// Redacts any secret literal from outbound logs/tool-error messages.
pub fn redact_secret(text: &str, secret: Option<&str>) -> String {
    let Some(sec) = secret.map(str::trim).filter(|s| s.len() >= 6) else {
        return text.to_string();
    };
    text.replace(sec, "[REDACTED]")
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn decode_hex(raw: &str) -> Result<Vec<u8>, StructuredError> {
    let s = raw.trim();
    let (pairs, rem) = s.as_bytes().as_chunks::<2>();
    if !rem.is_empty() {
        return Err(StructuredError {
            code: KiteErrorCode::IoError,
            message: "Corrupted credential hex payload.".to_string(),
            field: None,
            detail: None,
        });
    }
    let mut out = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let p = std::str::from_utf8(pair).map_err(|_| StructuredError {
            code: KiteErrorCode::IoError,
            message: "Corrupted UTF-8 in credential payload.".to_string(),
            field: None,
            detail: None,
        })?;
        let byte = u8::from_str_radix(p, 16).map_err(|_| StructuredError {
            code: KiteErrorCode::IoError,
            message: "Invalid hex byte in credential payload.".to_string(),
            field: None,
            detail: None,
        })?;
        out.push(byte);
    }
    Ok(out)
}

#[cfg(windows)]
const DPAPI_ENTROPY: &[u8] = b"KITE-STUDIO-COPILOT-DPAPI-V1";

#[cfg(windows)]
#[repr(C)]
struct DataBlob {
    cb_data: u32,
    pb_data: *mut u8,
}

#[cfg(windows)]
#[link(name = "crypt32")]
unsafe extern "system" {
    fn CryptProtectData(
        p_data_in: *const DataBlob,
        sz_data_descr: *const u16,
        p_optional_entropy: *const DataBlob,
        pv_reserved: *mut core::ffi::c_void,
        p_prompt_struct: *mut core::ffi::c_void,
        dw_flags: u32,
        p_data_out: *mut DataBlob,
    ) -> i32;
    fn CryptUnprotectData(
        p_data_in: *const DataBlob,
        ppsz_data_descr: *mut *mut u16,
        p_optional_entropy: *const DataBlob,
        pv_reserved: *mut core::ffi::c_void,
        p_prompt_struct: *mut core::ffi::c_void,
        dw_flags: u32,
        p_data_out: *mut DataBlob,
    ) -> i32;
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LocalFree(h_mem: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
}

#[cfg(windows)]
fn protect_secret(secret: &str) -> Result<String, StructuredError> {
    const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x1;

    let mut plain = secret.as_bytes().to_vec();
    let mut entropy = DPAPI_ENTROPY.to_vec();
    let in_blob = DataBlob {
        cb_data: plain.len() as u32,
        pb_data: plain.as_mut_ptr(),
    };
    let entropy_blob = DataBlob {
        cb_data: entropy.len() as u32,
        pb_data: entropy.as_mut_ptr(),
    };
    let mut out_blob = DataBlob {
        cb_data: 0,
        pb_data: std::ptr::null_mut(),
    };

    // SAFETY: Stack-allocated DATA_BLOBs point to live byte buffers; LocalFree frees pb_data.
    let ok = unsafe {
        CryptProtectData(
            &raw const in_blob,
            std::ptr::null(),
            &raw const entropy_blob,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &raw mut out_blob,
        )
    };
    plain.fill(0);
    if ok == 0 || out_blob.pb_data.is_null() {
        return Err(StructuredError {
            code: KiteErrorCode::IoError,
            message: format!(
                "Windows DPAPI CryptProtectData failed: {}",
                std::io::Error::last_os_error()
            ),
            field: Some("api_key".to_string()),
            detail: None,
        });
    }
    // SAFETY: DPAPI guarantees cb_data valid bytes allocated via LocalAlloc at pb_data.
    let cipher_hex = unsafe {
        let slice = std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize);
        let hex = encode_hex(slice);
        LocalFree(out_blob.pb_data.cast::<core::ffi::c_void>());
        hex
    };
    Ok(format!("dpapi_v1:{cipher_hex}"))
}

#[cfg(windows)]
fn unprotect_secret(payload: &str) -> Result<String, StructuredError> {
    const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x1;

    let hex = payload.strip_prefix("dpapi_v1:").ok_or_else(|| StructuredError {
        code: KiteErrorCode::IoError,
        message: "Unsupported Windows credential envelope format.".to_string(),
        field: None,
        detail: None,
    })?;
    let mut cipher = decode_hex(hex)?;
    let mut entropy = DPAPI_ENTROPY.to_vec();
    let in_blob = DataBlob {
        cb_data: cipher.len() as u32,
        pb_data: cipher.as_mut_ptr(),
    };
    let entropy_blob = DataBlob {
        cb_data: entropy.len() as u32,
        pb_data: entropy.as_mut_ptr(),
    };
    let mut out_blob = DataBlob {
        cb_data: 0,
        pb_data: std::ptr::null_mut(),
    };
    // SAFETY: Stack-allocated DATA_BLOBs point to live cipher + entropy buffers.
    let ok = unsafe {
        CryptUnprotectData(
            &raw const in_blob,
            std::ptr::null_mut(),
            &raw const entropy_blob,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            CRYPTPROTECT_UI_FORBIDDEN,
            &raw mut out_blob,
        )
    };
    if ok == 0 || out_blob.pb_data.is_null() {
        return Err(StructuredError {
            code: KiteErrorCode::IoError,
            message: format!(
                "Windows DPAPI CryptUnprotectData failed: {}",
                std::io::Error::last_os_error()
            ),
            field: None,
            detail: None,
        });
    }
    // SAFETY: DPAPI guarantees valid buffer of cb_data bytes until LocalFree.
    let plain_vec = unsafe {
        let slice = std::slice::from_raw_parts_mut(out_blob.pb_data, out_blob.cb_data as usize);
        let v = slice.to_vec();
        slice.fill(0);
        LocalFree(out_blob.pb_data.cast::<core::ffi::c_void>());
        v
    };
    String::from_utf8(plain_vec).map_err(|_| StructuredError {
        code: KiteErrorCode::IoError,
        message: "Decrypted credential is not valid UTF-8.".to_string(),
        field: None,
        detail: None,
    })
}

#[cfg(not(windows))]
fn protect_secret(secret: &str) -> Result<String, StructuredError> {
    Ok(format!("unix_v1:{}", encode_hex(secret.as_bytes())))
}

#[cfg(not(windows))]
fn unprotect_secret(payload: &str) -> Result<String, StructuredError> {
    let hex = payload.strip_prefix("unix_v1:").ok_or_else(|| StructuredError {
        code: KiteErrorCode::IoError,
        message: "Unsupported credential envelope format.".to_string(),
        field: None,
        detail: None,
    })?;
    let bytes = decode_hex(hex)?;
    String::from_utf8(bytes).map_err(|_| StructuredError {
        code: KiteErrorCode::IoError,
        message: "Decoded credential is not valid UTF-8.".to_string(),
        field: None,
        detail: None,
    })
}

fn write_owner_only_atomic(path: &Path, bytes: &[u8]) -> Result<(), StructuredError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| StructuredError {
            code: KiteErrorCode::IoError,
            message: format!("Failed preparing Co-Pilot directory: {e}"),
            field: None,
            detail: None,
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(parent, fs::Permissions::from_mode(0o700));
        }
    }
    let tmp = path.with_extension(format!(
        "tmp.{}.{}",
        std::process::id(),
        &crate::agent::generate_csprng_token_hex()[..8]
    ));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp).map_err(|e| StructuredError {
            code: KiteErrorCode::IoError,
            message: format!("Failed creating Co-Pilot state temp file: {e}"),
            field: None,
            detail: None,
        })?;
        f.write_all(bytes).map_err(|e| StructuredError {
            code: KiteErrorCode::IoError,
            message: format!("Failed writing Co-Pilot state temp file: {e}"),
            field: None,
            detail: None,
        })?;
        let _ = f.flush();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
        }
    }
    if fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(path);
        fs::rename(&tmp, path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            StructuredError {
                code: KiteErrorCode::IoError,
                message: format!("Failed committing Co-Pilot state file: {e}"),
                field: None,
                detail: None,
            }
        })?;
    }
    Ok(())
}
