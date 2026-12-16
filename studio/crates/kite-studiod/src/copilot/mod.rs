//! Integrated 4-provider AI Co-Pilot broker (`OpenAI-Compat`, `Gemini`, `Anthropic`, `Local CLI`).
//!
//! Runs directly inside `kite-studiod` / Tauri desktop memory without opening any TCP listener port.

pub mod credentials;
pub mod http_client;
pub mod prompt;
pub mod providers;

#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};

use kite_proto::{
    CopilotAttachment, CopilotChatMessage, CopilotConfig, CopilotConfigView,
    CopilotModelListReport, CopilotProviderKind, CopilotProviderTestReport, CopilotRole,
    CopilotStreamEvent, CopilotToolCallStep, KiteErrorCode, LocalCliFlavor, StructuredError,
};
use kite_studio_core::current_epoch_ms;
use tokio::sync::Notify;

use crate::agent::disclosure::finalize_error_body;
use crate::agent::{strip_windows_verbatim_local_drive, AgentBroker, MAX_AGENT_REPLY_BYTES};

use credentials::{
    redact_secret, CredentialStore, ANTHROPIC_FIXED_ORIGIN, GEMINI_FIXED_ORIGIN,
};
use http_client::parse_and_validate_url;
use providers::{CopilotEndpointOverrides, CopilotTurnRuntime};

pub const MAX_HISTORY_MESSAGES: usize = 24;

struct ActiveTurnSignal {
    cancelled: AtomicBool,
    cancel_notify: Notify,
}

struct TurnSlotGuard {
    slot: Arc<StdMutex<Option<Arc<ActiveTurnSignal>>>>,
    signal: Arc<ActiveTurnSignal>,
}

impl Drop for TurnSlotGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock() {
            if guard
                .as_ref()
                .is_some_and(|cur| Arc::ptr_eq(cur, &self.signal))
            {
                *guard = None;
            }
        }
    }
}

/// Manages AI Co-Pilot configuration, OS-protected API credentials, bounded chat history, and live tool loops.
pub struct CopilotBroker {
    agent_broker: Arc<AgentBroker>,
    store: CredentialStore,
    history: StdMutex<VecDeque<CopilotChatMessage>>,
    active_turn: Arc<StdMutex<Option<Arc<ActiveTurnSignal>>>>,
    turn_counter: AtomicU64,
    overrides: CopilotEndpointOverrides,
}

impl CopilotBroker {
    pub fn new(agent_broker: Arc<AgentBroker>) -> Self {
        Self::with_store_dir(
            agent_broker,
            kite_studio_core::agent_state_dir().join("copilot"),
        )
    }

    pub fn with_store_dir(agent_broker: Arc<AgentBroker>, dir: PathBuf) -> Self {
        Self {
            agent_broker,
            store: CredentialStore::with_dir(dir),
            history: StdMutex::new(VecDeque::with_capacity(MAX_HISTORY_MESSAGES)),
            active_turn: Arc::new(StdMutex::new(None)),
            turn_counter: AtomicU64::new(1),
            overrides: CopilotEndpointOverrides::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_overrides(mut self, overrides: CopilotEndpointOverrides) -> Self {
        self.overrides = overrides;
        self
    }

    pub fn config_view(&self, forbidden_ports: &[u16]) -> CopilotConfigView {
        self.store.config_view(forbidden_ports)
    }

    pub fn save_config(
        &self,
        next: CopilotConfig,
        forbidden_ports: &[u16],
    ) -> Result<CopilotConfigView, StructuredError> {
        self.store.save_config(next, forbidden_ports)
    }

    pub fn set_api_key(
        &self,
        provider: CopilotProviderKind,
        api_key: &str,
        base_url: Option<&str>,
        forbidden_ports: &[u16],
    ) -> Result<CopilotConfigView, StructuredError> {
        self.store
            .set_api_key(provider, api_key, base_url, forbidden_ports)
    }

    pub fn clear_api_key(
        &self,
        provider: CopilotProviderKind,
        forbidden_ports: &[u16],
    ) -> Result<CopilotConfigView, StructuredError> {
        self.store.clear_api_key(provider, forbidden_ports)
    }

    pub fn history_snapshot(&self) -> Vec<CopilotChatMessage> {
        self.history
            .lock()
            .expect("copilot history poisoned")
            .iter()
            .cloned()
            .collect()
    }

    pub fn clear_history(&self) {
        self.history
            .lock()
            .expect("copilot history poisoned")
            .clear();
    }

    fn push_history(&self, msg: CopilotChatMessage) {
        let mut guard = self.history.lock().expect("copilot history poisoned");
        while guard.len() >= MAX_HISTORY_MESSAGES {
            guard.pop_front();
        }
        guard.push_back(msg);
    }

    /// Cancels an active turn cooperatively (stopping HTTP waits, approval waits, and child CLI jobs).
    pub fn cancel_active_turn(&self) -> bool {
        let Ok(guard) = self.active_turn.lock() else {
            return false;
        };
        if let Some(sig) = guard.as_ref() {
            sig.cancelled.store(true, Ordering::SeqCst);
            sig.cancel_notify.notify_waiters();
            return true;
        }
        false
    }

    fn active_model_label(cfg: &CopilotConfig) -> String {
        match cfg.active_provider {
            CopilotProviderKind::OpenAiCompat => cfg.openai_compat.model.trim().to_string(),
            CopilotProviderKind::Gemini => cfg.gemini.model.trim().to_string(),
            CopilotProviderKind::Anthropic => cfg.anthropic.model.trim().to_string(),
            CopilotProviderKind::LocalCli => cfg
                .local_cli
                .model
                .clone()
                .unwrap_or_else(|| format!("{:?} default", cfg.local_cli.flavor)),
        }
    }

    fn resolve_runtime_secret(
        &self,
        cfg: &CopilotConfig,
        forbidden_ports: &[u16],
    ) -> Result<Option<String>, StructuredError> {
        match cfg.active_provider {
            CopilotProviderKind::OpenAiCompat => {
                let parsed = parse_and_validate_url(
                    &cfg.openai_compat.base_url,
                    false,
                    forbidden_ports,
                )?;
                self.store
                    .resolve_api_key(CopilotProviderKind::OpenAiCompat, &parsed.origin_key)
            }
            CopilotProviderKind::Gemini => self
                .store
                .resolve_api_key(CopilotProviderKind::Gemini, GEMINI_FIXED_ORIGIN),
            CopilotProviderKind::Anthropic => self
                .store
                .resolve_api_key(CopilotProviderKind::Anthropic, ANTHROPIC_FIXED_ORIGIN),
            CopilotProviderKind::LocalCli => Ok(None),
        }
    }

    /// Runs a lightweight health-check request against the selected (or draft) Co-Pilot provider.
    pub async fn test_provider(
        &self,
        override_cfg: Option<CopilotConfig>,
        forbidden_ports: &[u16],
    ) -> Result<CopilotProviderTestReport, StructuredError> {
        let cfg = override_cfg.unwrap_or_else(|| self.store.load_config());
        let secret = self.resolve_runtime_secret(&cfg, forbidden_ports)?;
        match cfg.active_provider {
            CopilotProviderKind::OpenAiCompat => {
                providers::openai_compat::test_connection(
                    &cfg.openai_compat,
                    secret.as_deref(),
                    forbidden_ports,
                )
                .await
            }
            CopilotProviderKind::Gemini => {
                providers::gemini::test_connection(
                    &cfg.gemini,
                    secret.as_deref(),
                    self.overrides.gemini_origin.as_deref(),
                    forbidden_ports,
                )
                .await
            }
            CopilotProviderKind::Anthropic => {
                providers::anthropic::test_connection(
                    &cfg.anthropic,
                    secret.as_deref(),
                    self.overrides.anthropic_origin.as_deref(),
                    forbidden_ports,
                )
                .await
            }
            CopilotProviderKind::LocalCli => {
                providers::local_cli::test_connection(&cfg.local_cli).await
            }
        }
    }

    /// Scans live available models for a given provider using saved credentials (or loopback/CLI state).
    pub async fn list_models(
        &self,
        provider: CopilotProviderKind,
        base_url_override: Option<&str>,
        cli_flavor_override: Option<LocalCliFlavor>,
        forbidden_ports: &[u16],
    ) -> Result<CopilotModelListReport, StructuredError> {
        let cfg = self.store.load_config();
        let (secret, res) = match provider {
            CopilotProviderKind::OpenAiCompat => {
                let effective_base = base_url_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(cfg.openai_compat.base_url.as_str());
                let parsed = parse_and_validate_url(effective_base, false, forbidden_ports)?;
                let sec = self
                    .store
                    .resolve_api_key(CopilotProviderKind::OpenAiCompat, &parsed.origin_key)?;
                let r = providers::openai_compat::list_models(
                    effective_base,
                    sec.as_deref(),
                    forbidden_ports,
                )
                .await;
                (sec, r)
            }
            CopilotProviderKind::Gemini => {
                let sec = self
                    .store
                    .resolve_api_key(CopilotProviderKind::Gemini, GEMINI_FIXED_ORIGIN)?;
                let r = providers::gemini::list_models(
                    sec.as_deref(),
                    self.overrides.gemini_origin.as_deref(),
                    forbidden_ports,
                )
                .await;
                (sec, r)
            }
            CopilotProviderKind::Anthropic => {
                let sec = self
                    .store
                    .resolve_api_key(CopilotProviderKind::Anthropic, ANTHROPIC_FIXED_ORIGIN)?;
                let r = providers::anthropic::list_models(
                    sec.as_deref(),
                    self.overrides.anthropic_origin.as_deref(),
                    forbidden_ports,
                )
                .await;
                (sec, r)
            }
            CopilotProviderKind::LocalCli => {
                let flavor = cli_flavor_override.unwrap_or(cfg.local_cli.flavor);
                (None, providers::local_cli::list_models(flavor))
            }
        };

        res.map_err(|err| {
            let mut clean = finalize_error_body(err, MAX_AGENT_REPLY_BYTES);
            clean.message = redact_secret(&clean.message, secret.as_deref());
            clean
        })
    }

    /// Executes one full conversational Co-Pilot turn (with bounded multi-step tool calling).
    pub async fn run_turn<F>(
        &self,
        prompt: &str,
        forbidden_ports: &[u16],
        emit: F,
    ) -> Result<CopilotChatMessage, StructuredError>
    where
        F: Fn(CopilotStreamEvent) + Send + Sync,
    {
        let user_text = prompt.trim();
        if user_text.is_empty() {
            return Err(StructuredError {
                code: KiteErrorCode::InvalidDockingConfig,
                message: "Prompt message must not be empty.".to_string(),
                field: Some("prompt".to_string()),
                detail: None,
            });
        }

        let signal = Arc::new(ActiveTurnSignal {
            cancelled: AtomicBool::new(false),
            cancel_notify: Notify::new(),
        });
        {
            let mut slot = self.active_turn.lock().expect("active_turn poisoned");
            if slot.is_some() {
                return Err(StructuredError {
                    code: KiteErrorCode::PolicyDenied,
                    message: "Another AI Co-Pilot turn is already running. Stop or wait for it to finish."
                        .to_string(),
                    field: Some("active_turn".to_string()),
                    detail: None,
                });
            }
            *slot = Some(Arc::clone(&signal));
        }
        let _slot_guard = TurnSlotGuard {
            slot: Arc::clone(&self.active_turn),
            signal: Arc::clone(&signal),
        };

        let cfg = self.store.load_config();
        let turn_seq = self.turn_counter.fetch_add(1, Ordering::SeqCst);
        let turn_id = format!("turn_{turn_seq}");
        let model_label = Self::active_model_label(&cfg);
        let active_secret = self.resolve_runtime_secret(&cfg, forbidden_ports)?;
        let granted_paths =
            extract_and_grant_user_paths(user_text, self.store.root_dir(), &self.agent_broker);

        let prior_history = self.history_snapshot();
        self.push_history(CopilotChatMessage {
            id: format!("msg_{turn_seq}_u"),
            role: CopilotRole::User,
            content: user_text.to_string(),
            tool_steps: Vec::new(),
            attachments: Vec::new(),
            created_at_ms: current_epoch_ms(),
        });

        emit(CopilotStreamEvent::TurnStarted {
            turn_id: turn_id.clone(),
            provider: cfg.active_provider,
            model: model_label.clone(),
        });

        let tool_steps = StdMutex::new(Vec::<CopilotToolCallStep>::new());
        let attachments = StdMutex::new(Vec::<CopilotAttachment>::new());
        let runtime = CopilotTurnRuntime {
            turn_id: &turn_id,
            broker: &self.agent_broker,
            cancelled: &signal.cancelled,
            cancel_notify: &signal.cancel_notify,
            active_secret: active_secret.as_deref(),
            emit: &emit,
            tool_steps: &tool_steps,
            overrides: &self.overrides,
            granted_paths: &granted_paths,
            attachments: &attachments,
        };

        let run_res = match cfg.active_provider {
            CopilotProviderKind::OpenAiCompat => {
                providers::openai_compat::run_turn(
                    &cfg.openai_compat,
                    active_secret.as_deref(),
                    forbidden_ports,
                    &prior_history,
                    user_text,
                    &runtime,
                )
                .await
            }
            CopilotProviderKind::Gemini => {
                providers::gemini::run_turn(
                    &cfg.gemini,
                    active_secret.as_deref(),
                    forbidden_ports,
                    &prior_history,
                    user_text,
                    &runtime,
                )
                .await
            }
            CopilotProviderKind::Anthropic => {
                providers::anthropic::run_turn(
                    &cfg.anthropic,
                    active_secret.as_deref(),
                    forbidden_ports,
                    &prior_history,
                    user_text,
                    &runtime,
                )
                .await
            }
            CopilotProviderKind::LocalCli => {
                providers::local_cli::run_turn(
                    &cfg.local_cli,
                    &prior_history,
                    user_text,
                    &runtime,
                )
                .await
            }
        };

        match run_res {
            Ok(assistant_text) => {
                let steps = tool_steps
                    .lock()
                    .expect("tool_steps poisoned")
                    .clone();
                let collected_attachments = attachments
                    .lock()
                    .expect("attachments poisoned")
                    .clone();
                let msg = CopilotChatMessage {
                    id: format!("msg_{turn_seq}_a"),
                    role: CopilotRole::Assistant,
                    content: assistant_text,
                    tool_steps: steps,
                    attachments: collected_attachments,
                    created_at_ms: current_epoch_ms(),
                };
                self.push_history(msg.clone());
                emit(CopilotStreamEvent::TurnFinished {
                    turn_id,
                    message: msg.clone(),
                });
                Ok(msg)
            }
            Err(err) => {
                if signal.cancelled.load(Ordering::Relaxed)
                    || err.code == KiteErrorCode::BatchCancelled
                {
                    let steps = tool_steps
                        .lock()
                        .expect("tool_steps poisoned")
                        .clone();
                    if !steps.is_empty() {
                        self.push_history(CopilotChatMessage {
                            id: format!("msg_{turn_seq}_c"),
                            role: CopilotRole::Assistant,
                            content: "(Turn cancelled by user.)".to_string(),
                            tool_steps: steps,
                            attachments: Vec::new(),
                            created_at_ms: current_epoch_ms(),
                        });
                    }
                    emit(CopilotStreamEvent::TurnCancelled { turn_id });
                    return Err(StructuredError {
                        code: KiteErrorCode::BatchCancelled,
                        message: "AI Co-Pilot turn cancelled.".to_string(),
                        field: None,
                        detail: None,
                    });
                }

                let mut clean_err = finalize_error_body(err, MAX_AGENT_REPLY_BYTES);
                clean_err.message = redact_secret(&clean_err.message, active_secret.as_deref());
                emit(CopilotStreamEvent::TurnError {
                    turn_id,
                    error: clean_err.clone(),
                });
                Err(clean_err)
            }
        }
    }
}

fn expand_tilde_prefix(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
            return Path::new(&home).join(rest).to_string_lossy().to_string();
        }
    }
    trimmed.to_string()
}

fn trim_trailing_path_punct(raw: &str) -> &str {
    raw.trim_end_matches([',', '.', ';', ':', ')', ']', '>', '!', '?'])
}

fn is_sensitive_or_system_dir(canon_dir: &Path, store_dir: &Path) -> bool {
    if canon_dir.parent().is_none() {
        return true;
    }
    if !store_dir.as_os_str().is_empty() {
        if let Ok(canon_store) = fs::canonicalize(store_dir) {
            if canon_dir.starts_with(&canon_store) || canon_store.starts_with(canon_dir) {
                return true;
            }
        }
    }
    for comp in canon_dir.components() {
        if let Component::Normal(seg) = comp {
            let low = seg.to_string_lossy().to_ascii_lowercase();
            if matches!(
                low.as_str(),
                ".ssh" | ".gnupg" | ".aws" | ".azure" | ".kube" | ".docker" | "system volume information"
            ) {
                return true;
            }
        }
    }
    let norm = strip_windows_verbatim_local_drive(&canon_dir.to_string_lossy())
        .replace('\\', "/")
        .to_ascii_lowercase();
    for prefix in [
        "c:/windows",
        "c:/program files",
        "c:/program files (x86)",
        "c:/programdata",
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/bin",
        "/sbin",
        "/usr",
        "/system",
        "/library",
    ] {
        if norm == prefix || norm.starts_with(&format!("{prefix}/")) {
            return true;
        }
    }
    false
}

fn is_safe_user_grant_target(candidate: &Path, store_dir: &Path) -> Option<PathBuf> {
    let raw_s = candidate.to_string_lossy();
    if raw_s.is_empty()
        || raw_s.contains('\0')
        || raw_s.chars().any(|c| c.is_control())
        || raw_s.starts_with(r"\\?\")
        || raw_s.starts_with(r"\\.\")
        || raw_s.starts_with(r"\\")
    {
        return None;
    }
    for comp in candidate.components() {
        if matches!(comp, Component::ParentDir) {
            return None;
        }
    }
    let meta = fs::symlink_metadata(candidate).ok()?;
    if meta.file_type().is_symlink() {
        return None;
    }
    let canon = fs::canonicalize(candidate).ok()?;
    let target_dir = if canon.is_file() {
        let parent = canon.parent()?;
        let p_meta = fs::symlink_metadata(parent).ok()?;
        if p_meta.file_type().is_symlink() {
            return None;
        }
        fs::canonicalize(parent).ok()?
    } else if canon.is_dir() {
        canon
    } else {
        return None;
    };
    if is_sensitive_or_system_dir(&target_dir, store_dir) {
        return None;
    }
    Some(target_dir)
}

fn try_match_existing_prefix(slice: &str, store_dir: &Path) -> Option<PathBuf> {
    let clean = trim_trailing_path_punct(slice.trim());
    if clean.is_empty() {
        return None;
    }
    let expanded = expand_tilde_prefix(clean);
    if let Some(dir) = is_safe_user_grant_target(Path::new(&expanded), store_dir) {
        return Some(dir);
    }

    let mut cur = expanded.as_str();
    for _ in 0..16 {
        let Some(ws_pos) = cur.rfind(char::is_whitespace) else {
            break;
        };
        let next = trim_trailing_path_punct(cur[..ws_pos].trim_end());
        if next.is_empty() {
            break;
        }
        if let Some(dir) = is_safe_user_grant_target(Path::new(next), store_dir) {
            return Some(dir);
        }
        cur = next;
    }
    None
}

/// Scans only the human user's pasted prompt text for real, non-symlink, non-system local folder/file
/// paths, grants their directories in `AgentBroker::allowed_roots`, and returns human-readable paths.
pub fn extract_and_grant_user_paths(
    user_text: &str,
    store_dir: &Path,
    agent_broker: &AgentBroker,
) -> Vec<String> {
    let mut granted_dirs: Vec<PathBuf> = Vec::new();
    let mut push_dir = |dir: PathBuf| {
        if !granted_dirs.contains(&dir) {
            granted_dirs.push(dir);
        }
    };

    // 1. Check quoted substrings (`"..."`, `'...'`, `` `...` ``)
    for delim in ['"', '\'', '`'] {
        for (i, part) in user_text.split(delim).enumerate() {
            if i % 2 == 1 {
                let p = expand_tilde_prefix(part.trim());
                if let Some(dir) = is_safe_user_grant_target(Path::new(&p), store_dir) {
                    push_dir(dir);
                }
            }
        }
    }

    // 2. Scan each line for unquoted Windows drive paths (`D:\...`, `D:/...`), `~/...`, or POSIX prefixes
    for line in user_text.lines() {
        let bytes = line.as_bytes();
        let mut idx = 0usize;
        while idx < line.len() {
            if !line.is_char_boundary(idx) {
                idx += 1;
                continue;
            }
            let tail = &line[idx..];
            let at_boundary = idx == 0
                || bytes
                    .get(idx - 1)
                    .is_some_and(|b| b.is_ascii_whitespace() || matches!(b, b'"' | b'\'' | b'`' | b':' | b'(' | b'['));

            let is_win_drive = tail.len() >= 3
                && bytes[idx].is_ascii_alphabetic()
                && bytes[idx + 1] == b':'
                && matches!(bytes[idx + 2], b'\\' | b'/');
            let is_tilde = tail.starts_with("~/") || tail.starts_with("~\\");
            let is_posix_root = [
                "/Users/",
                "/home/",
                "/tmp/",
                "/mnt/",
                "/var/folders/",
                "/opt/",
                "/data/",
            ]
            .iter()
            .any(|p| tail.starts_with(p));

            if at_boundary && (is_win_drive || is_tilde || is_posix_root) {
                let end = tail
                    .find(['"', '\'', '`', '\r', '\n'])
                    .unwrap_or(tail.len());
                if let Some(dir) = try_match_existing_prefix(&tail[..end], store_dir) {
                    push_dir(dir);
                }
            }
            let step = tail.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            idx += step;
        }
    }

    if !granted_dirs.is_empty() {
        agent_broker.add_allowed_roots(&granted_dirs);
    }
    granted_dirs
        .into_iter()
        .map(|d| strip_windows_verbatim_local_drive(&d.to_string_lossy()))
        .collect()
}
