//! Universal output/error sanitization, secret redaction, and `<= 4096`-byte disclosure capping.

use kite_proto::StructuredError;
use serde_json::{json, Map, Value};

const PRESERVED_SCALAR_KEYS: &[&str] = &[
    "job_id",
    "status",
    "approval_id",
    "run_id",
    "batch_id",
    "complex_id",
    "ui_revision",
    "truncated",
    "next_offset",
];

const CRITICAL_OBJECT_KEYS: &[&str] = &[
    "job_id",
    "status",
    "approval_id",
    "run_id",
    "batch_id",
    "complex_id",
    "ui_revision",
    "artifact",
    "truncated",
    "next_offset",
    "error",
];

const SHRINKABLE_COLLECTION_KEYS: &[&str] = &[
    "poses",
    "top_poses",
    "residue_matrix",
    "pairwise",
    "candidates",
    "interactions",
    "rows",
    "ligands",
    "residues",
    "pocket_residues",
    "hbonds",
    "warnings",
    "metals",
    "cofactors",
    "complex_ids",
    "stored_runs",
    "results",
    "items",
    "runs",
    "batch_ids",
    "md_session_ids",
    "restored_run_ids",
    "restored_batch_ids",
    "restored_md_session_ids",
    "tampered_blobs",
    "fixture_drift_warnings",
    "binary_drift_warnings",
    "missing_external_trajectories",
    "sequence",
];

fn is_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')
}

fn redact_bearer_tokens(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let needle = "bearer ";
    if !lower.contains(needle) {
        return input.to_string();
    }
    let bytes = input.as_bytes();
    let lower_bytes = lower.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if lower_bytes[i..].starts_with(needle.as_bytes()) {
            let token_start = i + needle.len();
            let mut end = token_start;
            while end < bytes.len() && is_token_char(bytes[end]) {
                end += 1;
            }
            if end.saturating_sub(token_start) >= 20 {
                out.push_str(&input[i..token_start]);
                out.push_str("<redacted_token>");
                i = end;
                continue;
            }
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

fn redact_prefixed_tokens(input: &str, prefix: &str, min_tail_len: usize) -> String {
    if !input.contains(prefix) {
        return input.to_string();
    }
    let bytes = input.as_bytes();
    let pbytes = prefix.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(pbytes) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if prev_ok {
                let mut end = i + pbytes.len();
                while end < bytes.len() && is_token_char(bytes[end]) {
                    end += 1;
                }
                if end.saturating_sub(i + pbytes.len()) >= min_tail_len {
                    out.push_str("<redacted_token>");
                    i = end;
                    continue;
                }
            }
        }
        if let Some(ch) = input[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Strips disallowed control characters while preserving newlines/tabs and redacting common secret patterns.
pub fn sanitize_agent_string(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| !c.is_control() || matches!(c, '\n' | '\t'))
        .collect();
    let s = redact_bearer_tokens(&cleaned);
    let s = redact_prefixed_tokens(&s, "sk-", 16);
    let s = redact_prefixed_tokens(&s, "AIza", 16);
    let s = redact_prefixed_tokens(&s, "ghp_", 16);
    redact_prefixed_tokens(&s, "github_pat_", 16)
}

fn sanitize_value_strings(val: &mut Value) {
    match val {
        Value::String(s) => {
            let next = sanitize_agent_string(s);
            if next != *s {
                *s = next;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                sanitize_value_strings(item);
            }
        }
        Value::Object(map) => {
            for v in map.values_mut() {
                sanitize_value_strings(v);
            }
        }
        _ => {}
    }
}

fn truncate_str_to_max_chars(s: &mut String, max_chars: usize) {
    if s.chars().count() > max_chars {
        let mut cut: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        if max_chars >= 3 {
            cut.push_str("...");
        }
        *s = cut;
    }
}

fn json_byte_len(val: &Value) -> usize {
    serde_json::to_string(val).map(|s| s.len()).unwrap_or(usize::MAX)
}

/// Sanitizes every string and enforces a hard `<= max_bytes` serialized JSON limit while preserving critical IDs.
pub fn finalize_tool_result(mut value: Value, max_bytes: usize) -> Value {
    sanitize_value_strings(&mut value);
    if json_byte_len(&value) <= max_bytes {
        return value;
    }

    if let Some(obj) = value.as_object_mut() {
        obj.insert("truncated".to_string(), Value::Bool(true));

        for &key in SHRINKABLE_COLLECTION_KEYS {
            while json_byte_len(&Value::Object(obj.clone())) > max_bytes {
                let shrunk = match obj.get_mut(key) {
                    Some(Value::Array(arr)) if !arr.is_empty() => {
                        arr.truncate(arr.len() / 2);
                        true
                    }
                    Some(Value::String(s)) if s.chars().count() > 64 => {
                        let new_len = s.chars().count() / 2;
                        truncate_str_to_max_chars(s, new_len);
                        true
                    }
                    _ => false,
                };
                if !shrunk {
                    break;
                }
            }
        }
        if json_byte_len(&Value::Object(obj.clone())) <= max_bytes {
            return value;
        }

        // Trim any verbose strings remaining in the object (preserving IDs).
        let keys: Vec<String> = obj.keys().cloned().collect();
        for key in keys {
            if json_byte_len(&Value::Object(obj.clone())) <= max_bytes {
                return value;
            }
            if CRITICAL_OBJECT_KEYS.contains(&key.as_str()) {
                continue;
            }
            if let Some(Value::String(s)) = obj.get_mut(&key) {
                if s.chars().count() > 200 {
                    truncate_str_to_max_chars(s, 200);
                }
            }
        }
        if json_byte_len(&Value::Object(obj.clone())) <= max_bytes {
            return value;
        }

        // Drop non-critical fields starting with largest serialized entries.
        let mut removable: Vec<(String, usize)> = obj
            .iter()
            .filter(|(k, _)| !CRITICAL_OBJECT_KEYS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), json_byte_len(v)))
            .collect();
        removable.sort_by_key(|a| std::cmp::Reverse(a.1));
        for (k, _) in removable {
            obj.remove(&k);
            if json_byte_len(&Value::Object(obj.clone())) <= max_bytes {
                return value;
            }
        }
    }

    // Minimal preserved envelope fallback guaranteed <= max_bytes.
    let mut fallback = Map::new();
    fallback.insert("truncated".to_string(), Value::Bool(true));
    if let Value::Object(ref src) = value {
        for &k in PRESERVED_SCALAR_KEYS {
            if k == "truncated" {
                continue;
            }
            if let Some(v) = src.get(k) {
                if v.is_string() || v.is_number() || v.is_boolean() || v.is_null() {
                    let mut cand = fallback.clone();
                    cand.insert(k.to_string(), v.clone());
                    if json_byte_len(&Value::Object(cand.clone())) <= max_bytes {
                        fallback = cand;
                    }
                }
            }
        }
    }
    let hint = Value::String("Response trimmed to stay within the agent byte budget.".to_string());
    let mut with_hint = fallback.clone();
    with_hint.insert("summary".to_string(), hint);
    if json_byte_len(&Value::Object(with_hint.clone())) <= max_bytes {
        fallback = with_hint;
    }

    let out = Value::Object(fallback);
    if json_byte_len(&out) <= max_bytes {
        return out;
    }
    json!({ "truncated": true })
}

/// Sanitizes and bounds a [`StructuredError`] so `{"error": ...}` fits strictly within `max_bytes`.
pub fn finalize_error_body(mut err: StructuredError, max_bytes: usize) -> StructuredError {
    err.message = sanitize_agent_string(&err.message);
    if let Some(f) = err.field.as_mut() {
        *f = sanitize_agent_string(f);
    }
    if let Some(d) = err.detail.as_mut() {
        *d = sanitize_agent_string(d);
    }

    let fits = |candidate: &StructuredError| -> bool {
        serde_json::to_string(&json!({ "error": candidate }))
            .map(|s| s.len() <= max_bytes)
            .unwrap_or(false)
    };

    if fits(&err) {
        return err;
    }

    if let Some(ref mut d) = err.detail {
        truncate_str_to_max_chars(d, 512);
        if fits(&err) {
            return err;
        }
        err.detail = None;
        if fits(&err) {
            return err;
        }
    }

    let mut target_chars = err.message.chars().count().min(512);
    loop {
        truncate_str_to_max_chars(&mut err.message, target_chars);
        if fits(&err) || target_chars == 0 {
            break;
        }
        target_chars /= 2;
    }

    if !fits(&err) {
        err.field = None;
        err.message = "Error message trimmed".to_string();
    }
    err
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_proto::KiteErrorCode;

    #[test]
    fn sanitizes_control_chars_and_redacts_secrets() {
        let dirty = "ok\x00\x07\x1b line1\n\tAuthorization: Bearer secret_token_value_0123456789 sk-live1234567890abcdef AIzaSyDummyKeyValue123456";
        let clean = sanitize_agent_string(dirty);
        assert!(!clean.contains('\x00'));
        assert!(!clean.contains('\x1b'));
        assert!(clean.contains('\n'));
        assert!(clean.contains('\t'));
        assert!(!clean.contains("secret_token_value"));
        assert!(!clean.contains("sk-live1234567890"));
        assert!(!clean.contains("AIzaSyDummyKeyValue"));
        assert!(clean.contains("<redacted_token>"));
    }

    #[test]
    fn finalize_tool_result_bounds_bytes_while_preserving_ids() {
        let huge = json!({
            "job_id": "job_000042",
            "status": "completed",
            "approval_id": "appr_abc123",
            "run_id": 7,
            "batch_id": "batch_9",
            "huge_blob": "X".repeat(20_000),
            "poses": (0..200).map(|i| json!({ "pose_id": i, "note": "Y".repeat(120) })).collect::<Vec<_>>(),
        });
        let bounded = finalize_tool_result(huge, 4096);
        let serialized = serde_json::to_string(&bounded).unwrap();
        assert!(serialized.len() <= 4096, "got {} bytes", serialized.len());
        assert_eq!(bounded["job_id"], "job_000042");
        assert_eq!(bounded["status"], "completed");
        assert_eq!(bounded["truncated"], true);
    }

    #[test]
    fn finalize_error_body_bounds_bytes_while_preserving_code_and_field() {
        let huge_err = StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: format!("Failed sk-testsecret1234567890 {}", "E".repeat(8192)),
            field: Some("affinity".to_string()),
            detail: Some("D".repeat(8192)),
        };
        let bounded = finalize_error_body(huge_err, 4096);
        let wire = serde_json::to_string(&json!({ "error": &bounded })).unwrap();
        assert!(wire.len() <= 4096, "got {} bytes", wire.len());
        assert_eq!(bounded.code, KiteErrorCode::InvalidDockingConfig);
        assert_eq!(bounded.field.as_deref(), Some("affinity"));
        assert!(!bounded.message.contains("sk-testsecret"));
    }
}
