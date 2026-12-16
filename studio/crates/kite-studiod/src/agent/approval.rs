//! Out-of-band `PendingApproval` registry resolved strictly via trusted desktop UI IPC.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::http::StatusCode;
use kite_proto::{ApprovalStatus, KiteErrorCode, PendingApprovalSummary, StructuredError};
use kite_studio_core::current_epoch_ms;
use tokio::sync::Notify;

use crate::agent::generate_csprng_token_hex;
use crate::agent::policy::ApprovalRequirement;
use crate::constant_time_eq;

pub const DEFAULT_APPROVAL_TTL_MS: u64 = 120_000;
const MAX_STORED_APPROVALS: usize = 64;

#[derive(Clone)]
struct ApprovalEntry {
    summary: PendingApprovalSummary,
    notify: Arc<Notify>,
}

/// Thread-safe registry tracking single-use bound action approvals per session epoch.
pub struct ApprovalRegistry {
    entries: Mutex<BTreeMap<String, ApprovalEntry>>,
    ttl_ms: u64,
    notify: Notify,
}

impl Default for ApprovalRegistry {
    fn default() -> Self {
        Self::new(DEFAULT_APPROVAL_TTL_MS)
    }
}

impl ApprovalRegistry {
    pub fn new(ttl_ms: u64) -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            ttl_ms: ttl_ms.max(1_000),
            notify: Notify::new(),
        }
    }

    fn sweep_expired_locked(entries: &mut BTreeMap<String, ApprovalEntry>, now_ms: u64) {
        for entry in entries.values_mut() {
            if matches!(
                entry.summary.status,
                ApprovalStatus::Pending | ApprovalStatus::Approved
            ) && now_ms > entry.summary.expires_at_ms
            {
                entry.summary.status = ApprovalStatus::Expired;
                entry.notify.notify_waiters();
            }
        }
        while entries.len() >= MAX_STORED_APPROVALS {
            let evict_id = entries
                .iter()
                .filter(|(_, e)| e.summary.status != ApprovalStatus::Pending)
                .min_by_key(|(_, e)| e.summary.created_at_ms)
                .map(|(k, _)| k.clone())
                .or_else(|| {
                    entries
                        .iter()
                        .min_by_key(|(_, e)| e.summary.created_at_ms)
                        .map(|(k, _)| k.clone())
                });
            if let Some(id) = evict_id {
                if let Some(old) = entries.remove(&id) {
                    old.notify.notify_waiters();
                }
            } else {
                break;
            }
        }
    }

    /// Creates (or reuses an identical unexpired `Pending` card for) an approval requirement.
    pub fn create_or_reuse_pending(
        &self,
        session_epoch: u64,
        tool: &str,
        req: &ApprovalRequirement,
    ) -> PendingApprovalSummary {
        let now_ms = current_epoch_ms();
        let mut guard = self.entries.lock().expect("approval registry poisoned");
        Self::sweep_expired_locked(&mut guard, now_ms);

        if let Some(existing) = guard.values().find(|e| {
            e.summary.status == ApprovalStatus::Pending
                && e.summary.session_epoch == session_epoch
                && e.summary.tool == tool
                && constant_time_eq(&e.summary.action_sha256, &req.action_sha256)
                && now_ms <= e.summary.expires_at_ms
        }) {
            return existing.summary.clone();
        }

        let raw_hex = generate_csprng_token_hex();
        let id_suffix = &raw_hex[..32.min(raw_hex.len())];
        let approval_id = format!("appr_{id_suffix}");
        let summary = PendingApprovalSummary {
            approval_id: approval_id.clone(),
            session_epoch,
            tool: tool.to_string(),
            category: req.category.clone(),
            summary: req.summary.clone(),
            action_sha256: req.action_sha256.clone(),
            details: req.details.clone(),
            status: ApprovalStatus::Pending,
            created_at_ms: now_ms,
            expires_at_ms: now_ms.saturating_add(self.ttl_ms),
        };
        guard.insert(
            approval_id,
            ApprovalEntry {
                summary: summary.clone(),
                notify: Arc::new(Notify::new()),
            },
        );
        summary
    }

    /// Resolves a `Pending` approval exclusively from trusted UI IPC (`Pending -> Approved | Denied`).
    pub fn resolve_from_trusted_ui(
        &self,
        approval_id: &str,
        approved: bool,
        current_session_epoch: u64,
    ) -> Result<PendingApprovalSummary, StructuredError> {
        let now_ms = current_epoch_ms();
        let id_trim = approval_id.trim();
        let mut guard = self.entries.lock().expect("approval registry poisoned");
        Self::sweep_expired_locked(&mut guard, now_ms);

        let Some(entry) = guard.get_mut(id_trim) else {
            return Err(StructuredError {
                code: KiteErrorCode::ApprovalDenied,
                message: format!("Approval '{id_trim}' not found."),
                field: Some("approval_id".to_string()),
                detail: None,
            });
        };

        if entry.summary.session_epoch != current_session_epoch {
            return Err(StructuredError {
                code: KiteErrorCode::ApprovalExpired,
                message: "Approval belongs to a previous session epoch.".to_string(),
                field: Some("approval_id".to_string()),
                detail: None,
            });
        }
        if now_ms > entry.summary.expires_at_ms || entry.summary.status == ApprovalStatus::Expired {
            entry.summary.status = ApprovalStatus::Expired;
            entry.notify.notify_waiters();
            return Err(StructuredError {
                code: KiteErrorCode::ApprovalExpired,
                message: format!("Approval '{id_trim}' expired before confirmation."),
                field: Some("approval_id".to_string()),
                detail: None,
            });
        }
        if entry.summary.status != ApprovalStatus::Pending {
            return Err(StructuredError {
                code: KiteErrorCode::ApprovalDenied,
                message: format!(
                    "Approval '{id_trim}' is no longer pending (status={:?}).",
                    entry.summary.status
                ),
                field: Some("approval_id".to_string()),
                detail: None,
            });
        }

        entry.summary.status = if approved {
            ApprovalStatus::Approved
        } else {
            ApprovalStatus::Denied
        };
        entry.notify.notify_waiters();
        let out = entry.summary.clone();
        drop(guard);
        self.notify.notify_waiters();
        Ok(out)
    }

    /// Atomically verifies binding `(session_epoch, tool, action_sha256)` and consumes `Approved -> Consumed`.
    pub fn consume_approved(
        &self,
        approval_id: &str,
        current_session_epoch: u64,
        tool: &str,
        action_sha256: &str,
    ) -> Result<PendingApprovalSummary, (StatusCode, StructuredError)> {
        let now_ms = current_epoch_ms();
        let id_trim = approval_id.trim();
        let mut guard = self.entries.lock().expect("approval registry poisoned");
        Self::sweep_expired_locked(&mut guard, now_ms);

        let Some(entry) = guard.get_mut(id_trim) else {
            return Err((
                StatusCode::FORBIDDEN,
                StructuredError {
                    code: KiteErrorCode::ApprovalDenied,
                    message: format!("Unknown or evicted approval_id '{id_trim}'."),
                    field: Some("_approval_id".to_string()),
                    detail: None,
                },
            ));
        };

        if entry.summary.session_epoch != current_session_epoch {
            return Err((
                StatusCode::CONFLICT,
                StructuredError {
                    code: KiteErrorCode::ApprovalExpired,
                    message: "Approval belongs to an inactive or ended bridge session.".to_string(),
                    field: Some("_approval_id".to_string()),
                    detail: None,
                },
            ));
        }

        if entry.summary.tool != tool || !constant_time_eq(&entry.summary.action_sha256, action_sha256)
        {
            return Err((
                StatusCode::FORBIDDEN,
                StructuredError {
                    code: KiteErrorCode::PolicyDenied,
                    message: "Supplied arguments do not match the approved action digest."
                        .to_string(),
                    field: Some("_approval_id".to_string()),
                    detail: None,
                },
            ));
        }

        if now_ms > entry.summary.expires_at_ms || entry.summary.status == ApprovalStatus::Expired {
            entry.summary.status = ApprovalStatus::Expired;
            entry.notify.notify_waiters();
            return Err((
                StatusCode::CONFLICT,
                StructuredError {
                    code: KiteErrorCode::ApprovalExpired,
                    message: format!("Approval '{id_trim}' has expired; request a new approval."),
                    field: Some("_approval_id".to_string()),
                    detail: None,
                },
            ));
        }

        match entry.summary.status {
            ApprovalStatus::Pending => Err((
                StatusCode::CONFLICT,
                StructuredError {
                    code: KiteErrorCode::ApprovalRequired,
                    message: format!(
                        "Approval '{id_trim}' is still waiting for user confirmation in KITE Studio."
                    ),
                    field: Some("_approval_id".to_string()),
                    detail: serde_json::to_string(&entry.summary).ok(),
                },
            )),
            ApprovalStatus::Approved => {
                entry.summary.status = ApprovalStatus::Consumed;
                entry.notify.notify_waiters();
                Ok(entry.summary.clone())
            }
            ApprovalStatus::Denied | ApprovalStatus::Consumed | ApprovalStatus::Cancelled => Err((
                StatusCode::FORBIDDEN,
                StructuredError {
                    code: KiteErrorCode::ApprovalDenied,
                    message: format!(
                        "Approval '{id_trim}' cannot be used (status={:?}).",
                        entry.summary.status
                    ),
                    field: Some("_approval_id".to_string()),
                    detail: None,
                },
            )),
            ApprovalStatus::Expired => Err((
                StatusCode::CONFLICT,
                StructuredError {
                    code: KiteErrorCode::ApprovalExpired,
                    message: format!("Approval '{id_trim}' has expired."),
                    field: Some("_approval_id".to_string()),
                    detail: None,
                },
            )),
        }
    }

    /// Awaits confirmation or cancellation up to `min(max_wait, remaining_ttl)`.
    pub async fn wait_for_decision(
        &self,
        approval_id: &str,
        max_wait: Duration,
    ) -> Option<PendingApprovalSummary> {
        let id_trim = approval_id.trim().to_string();
        let deadline = tokio::time::Instant::now() + max_wait;
        loop {
            let (summary, notify, remaining_ms) = {
                let now_ms = current_epoch_ms();
                let mut guard = self.entries.lock().expect("approval registry poisoned");
                Self::sweep_expired_locked(&mut guard, now_ms);
                let entry = guard.get(&id_trim)?;
                if entry.summary.status != ApprovalStatus::Pending {
                    return Some(entry.summary.clone());
                }
                let rem_ms = entry.summary.expires_at_ms.saturating_sub(now_ms);
                (
                    entry.summary.clone(),
                    Arc::clone(&entry.notify),
                    rem_ms,
                )
            };
            let now = tokio::time::Instant::now();
            if now >= deadline || remaining_ms == 0 {
                return Some(summary);
            }
            let wait_for = (deadline - now).min(Duration::from_millis(remaining_ms.max(1)));
            let _ = tokio::time::timeout(wait_for, notify.notified()).await;
        }
    }

    /// Returns active unexpired `Pending` approvals belonging to `current_session_epoch`.
    pub fn list_pending(&self, current_session_epoch: u64) -> Vec<PendingApprovalSummary> {
        let now_ms = current_epoch_ms();
        let mut guard = self.entries.lock().expect("approval registry poisoned");
        Self::sweep_expired_locked(&mut guard, now_ms);
        guard
            .values()
            .filter(|e| {
                e.summary.status == ApprovalStatus::Pending
                    && e.summary.session_epoch == current_session_epoch
                    && now_ms <= e.summary.expires_at_ms
            })
            .map(|e| e.summary.clone())
            .collect()
    }

    /// Awaits an approval decision with missed-wakeup-safe notification ordering.
    pub async fn wait_for_resolution(
        &self,
        approval_id: &str,
        session_epoch: u64,
        timeout: Duration,
    ) -> ApprovalStatus {
        let id_trim = approval_id.trim();
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);

            let resolved = {
                let now_ms = current_epoch_ms();
                let mut guard = self.entries.lock().expect("approval registry poisoned");
                Self::sweep_expired_locked(&mut guard, now_ms);
                match guard.get(id_trim) {
                    None => Some(ApprovalStatus::Expired),
                    Some(entry) if entry.summary.session_epoch != session_epoch => {
                        Some(ApprovalStatus::Expired)
                    }
                    Some(entry)
                        if now_ms > entry.summary.expires_at_ms
                            || entry.summary.status == ApprovalStatus::Expired =>
                    {
                        Some(ApprovalStatus::Expired)
                    }
                    Some(entry) => match entry.summary.status {
                        ApprovalStatus::Pending => None,
                        ApprovalStatus::Approved => Some(ApprovalStatus::Approved),
                        ApprovalStatus::Denied => Some(ApprovalStatus::Denied),
                        ApprovalStatus::Cancelled => Some(ApprovalStatus::Cancelled),
                        ApprovalStatus::Consumed | ApprovalStatus::Expired => {
                            Some(ApprovalStatus::Expired)
                        }
                    },
                }
            };

            if let Some(status) = resolved {
                return status;
            }

            let now = tokio::time::Instant::now();
            if now >= deadline {
                return ApprovalStatus::Expired;
            }
            let tick = (deadline - now).min(Duration::from_millis(200));
            tokio::select! {
                _ = &mut notified => {},
                _ = tokio::time::sleep(tick) => {},
            }
        }
    }

    /// Cancels every `Pending` or unconsumed `Approved` entry and wakes all waiting callers.
    pub fn cancel_all(&self) {
        let mut guard = self.entries.lock().expect("approval registry poisoned");
        for entry in guard.values_mut() {
            if matches!(
                entry.summary.status,
                ApprovalStatus::Pending | ApprovalStatus::Approved
            ) {
                entry.summary.status = ApprovalStatus::Cancelled;
                entry.notify.notify_waiters();
            }
        }
        drop(guard);
        self.notify.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_req(sha: &str) -> ApprovalRequirement {
        ApprovalRequirement {
            category: "batch_docking".to_string(),
            summary: "Batch dock".to_string(),
            action_sha256: sha.to_string(),
            details: json!({ "complex_id": "2HYY" }),
        }
    }

    #[test]
    fn approval_is_single_use_and_bound_to_digest() {
        let reg = ApprovalRegistry::new(60_000);
        let p = reg.create_or_reuse_pending(1, "kite_dock", &sample_req("sha_a"));
        assert!(p.approval_id.starts_with("appr_"));
        assert_eq!(p.status, ApprovalStatus::Pending);

        // Reuse returns identical pending card
        let p2 = reg.create_or_reuse_pending(1, "kite_dock", &sample_req("sha_a"));
        assert_eq!(p.approval_id, p2.approval_id);

        // Consuming before resolution -> ApprovalRequired
        let (_, pending_err) = reg
            .consume_approved(&p.approval_id, 1, "kite_dock", "sha_a")
            .unwrap_err();
        assert_eq!(pending_err.code, KiteErrorCode::ApprovalRequired);

        // Trusted UI approves
        let approved = reg
            .resolve_from_trusted_ui(&p.approval_id, true, 1)
            .expect("approve");
        assert_eq!(approved.status, ApprovalStatus::Approved);

        // Mismatched argument digest -> PolicyDenied (without consuming)
        let (_, mismatch) = reg
            .consume_approved(&p.approval_id, 1, "kite_dock", "sha_tampered")
            .unwrap_err();
        assert_eq!(mismatch.code, KiteErrorCode::PolicyDenied);

        // Exact digest succeeds once (`Approved -> Consumed`)
        let consumed = reg
            .consume_approved(&p.approval_id, 1, "kite_dock", "sha_a")
            .expect("consume once");
        assert_eq!(consumed.status, ApprovalStatus::Consumed);

        // Second replay is rejected (`ApprovalDenied`)
        let (_, replay) = reg
            .consume_approved(&p.approval_id, 1, "kite_dock", "sha_a")
            .unwrap_err();
        assert_eq!(replay.code, KiteErrorCode::ApprovalDenied);
    }

    #[test]
    fn expired_approval_is_rejected() {
        let reg = ApprovalRegistry::new(1_000);
        let p = reg.create_or_reuse_pending(1, "kite_rescore", &sample_req("sha_exp"));
        {
            let mut guard = reg.entries.lock().unwrap();
            let entry = guard.get_mut(&p.approval_id).unwrap();
            entry.summary.expires_at_ms = current_epoch_ms().saturating_sub(10);
        }
        let err = reg
            .resolve_from_trusted_ui(&p.approval_id, true, 1)
            .unwrap_err();
        assert_eq!(err.code, KiteErrorCode::ApprovalExpired);
        assert!(reg.list_pending(1).is_empty());
    }
}
