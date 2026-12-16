//! Google Gemini `v1beta` `generateContent` provider using `x-goog-api-key` header
//! (never URL query params) and preserving raw `thoughtSignature` across multi-step tool turns.

use std::collections::HashSet;
use std::time::Duration;

use kite_proto::{
    CopilotChatMessage, CopilotModelListReport, CopilotModelOption, CopilotProviderKind,
    CopilotProviderTestReport, CopilotRole, CopilotStreamEvent, GeminiProviderSettings,
    KiteErrorCode, StructuredError,
};
use serde_json::{json, Value};

use super::super::credentials::GEMINI_FIXED_ORIGIN;
use super::super::http_client::{get_json, parse_and_validate_url, post_json};
use super::super::prompt::{build_system_prompt, gemini_tools_payload};
use super::{
    execute_copilot_tool, extract_http_error_message, sanitize_preview, CopilotTurnRuntime,
    MAX_TOOL_ITERATIONS,
};

const GEMINI_TIMEOUT: Duration = Duration::from_secs(120);
const GEMINI_TEST_TIMEOUT: Duration = Duration::from_secs(20);

fn normalize_gemini_model_id(raw: &str) -> Result<String, StructuredError> {
    let trimmed = raw.trim().strip_prefix("models/").unwrap_or(raw.trim());
    if trimmed.is_empty()
        || trimmed.len() > 128
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    {
        return Err(StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: "Invalid Gemini model identifier (expected e.g. gemini-2.5-flash).".to_string(),
            field: Some("model".to_string()),
            detail: None,
        });
    }
    Ok(trimmed.to_string())
}

pub async fn run_turn(
    settings: &GeminiProviderSettings,
    api_key: Option<&str>,
    forbidden_ports: &[u16],
    history: &[CopilotChatMessage],
    user_prompt: &str,
    runtime: &CopilotTurnRuntime<'_>,
) -> Result<String, StructuredError> {
    let model = normalize_gemini_model_id(&settings.model)?;
    let key = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Google Gemini requires an API key saved in AI Chat settings.".to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        })?;

    let origin_str = runtime
        .overrides
        .gemini_origin
        .as_deref()
        .unwrap_or(GEMINI_FIXED_ORIGIN);
    let base_parsed = parse_and_validate_url(origin_str, false, forbidden_ports)?;
    let endpoint = base_parsed.join_path(&format!("/v1beta/models/{model}:generateContent"))?;

    // Header authentication ONLY — API keys are never embedded in URL query parameters.
    let headers = vec![("x-goog-api-key".to_string(), key.to_string())];

    let mut contents = Vec::new();
    for item in history {
        let role = match item.role {
            CopilotRole::User => "user",
            CopilotRole::Assistant => "model",
        };
        contents.push(json!({
            "role": role,
            "parts": [{ "text": item.content }],
        }));
    }
    contents.push(json!({
        "role": "user",
        "parts": [{ "text": user_prompt }],
    }));

    let system_instruction = json!({
        "parts": [{ "text": build_system_prompt(runtime.broker, runtime.granted_paths) }]
    });
    let tools = gemini_tools_payload();
    let mut final_text = String::new();

    for iter in 0..MAX_TOOL_ITERATIONS {
        if runtime.is_cancelled() {
            return Err(StructuredError {
                code: KiteErrorCode::BatchCancelled,
                message: "Co-Pilot turn cancelled.".to_string(),
                field: None,
                detail: None,
            });
        }

        let req_body = serde_json::to_string(&json!({
            "systemInstruction": system_instruction,
            "contents": contents,
            "tools": tools,
        }))
        .map_err(|e| StructuredError {
            code: KiteErrorCode::InternalError,
            message: format!("Failed serializing Gemini request: {e}"),
            field: None,
            detail: None,
        })?;

        let resp = post_json(
            &endpoint,
            &headers,
            &req_body,
            GEMINI_TIMEOUT,
            runtime.cancelled,
            runtime.cancel_notify,
        )
        .await?;

        if !(200..300).contains(&resp.status) {
            return Err(extract_http_error_message(resp.status, &resp.body, Some(key)));
        }

        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|e| StructuredError {
            code: KiteErrorCode::ParseError,
            message: format!("Invalid JSON from Gemini API: {e}"),
            field: None,
            detail: None,
        })?;

        let candidate = parsed
            .get("candidates")
            .and_then(|c| c.get(0))
            .ok_or_else(|| StructuredError {
                code: KiteErrorCode::ParseError,
                message: "Gemini response missing candidates[0].".to_string(),
                field: None,
                detail: None,
            })?;

        let Some(model_content) = candidate.get("content").cloned() else {
            let reason = candidate
                .get("finishReason")
                .and_then(|r| r.as_str())
                .unwrap_or("UNKNOWN");
            return Err(StructuredError {
                code: KiteErrorCode::ExternalBinaryFailed,
                message: format!("Gemini returned no content (finishReason={reason})."),
                field: None,
                detail: None,
            });
        };

        let parts = model_content
            .get("parts")
            .and_then(|p| p.as_array())
            .cloned()
            .unwrap_or_default();

        let mut text_chunks = Vec::new();
        let mut fn_calls: Vec<(String, Value)> = Vec::new();
        for part in &parts {
            let is_thought = part
                .get("thought")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if !is_thought {
                if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                    if !txt.trim().is_empty() {
                        text_chunks.push(txt.trim().to_string());
                    }
                }
            }
            if let Some(fc) = part.get("functionCall") {
                if let Some(name) = fc.get("name").and_then(|v| v.as_str()) {
                    let args = fc.get("args").cloned().unwrap_or_else(|| json!({}));
                    fn_calls.push((name.trim().to_string(), args));
                }
            }
        }

        let joined_text = text_chunks.join("\n").trim().to_string();
        if fn_calls.is_empty() {
            if !joined_text.is_empty() {
                final_text = joined_text.clone();
                runtime.emit_event(CopilotStreamEvent::AssistantMessage {
                    turn_id: runtime.turn_id.to_string(),
                    text: joined_text,
                });
            }
            return Ok(if final_text.is_empty() {
                "(Empty response from Gemini.)".to_string()
            } else {
                final_text
            });
        }

        if !joined_text.is_empty() {
            final_text = joined_text;
        }

        // Preserve exact raw `candidates[0].content` (including `thoughtSignature` & `thought` parts).
        contents.push(model_content);

        let mut response_parts = Vec::with_capacity(fn_calls.len());
        for (idx, (tool_name, args_val)) in fn_calls.into_iter().enumerate() {
            let call_id = format!("gem_{iter}_{idx}");
            let (tool_out, _is_err) =
                execute_copilot_tool(runtime, &call_id, &tool_name, args_val).await?;
            let resp_obj = match tool_out {
                Value::Object(m) => Value::Object(m),
                other => json!({ "result": other }),
            };
            response_parts.push(json!({
                "functionResponse": {
                    "name": tool_name,
                    "response": resp_obj,
                }
            }));
        }

        contents.push(json!({
            "role": "user",
            "parts": response_parts,
        }));
    }

    Ok(format!(
        "{}\n\n(Stopped after reaching max {MAX_TOOL_ITERATIONS} tool iterations.)",
        if final_text.is_empty() {
            "Completed requested Gemini tool calls."
        } else {
            &final_text
        }
    ))
}

pub async fn test_connection(
    settings: &GeminiProviderSettings,
    api_key: Option<&str>,
    origin_override: Option<&str>,
    forbidden_ports: &[u16],
) -> Result<CopilotProviderTestReport, StructuredError> {
    let model = normalize_gemini_model_id(&settings.model)?;
    let key = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Enter and save your Gemini API key first.".to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        })?;
    let origin_str = origin_override.unwrap_or(GEMINI_FIXED_ORIGIN);
    let base_parsed = parse_and_validate_url(origin_str, false, forbidden_ports)?;
    let endpoint = base_parsed.join_path(&format!("/v1beta/models/{model}:generateContent"))?;
    let headers = vec![("x-goog-api-key".to_string(), key.to_string())];
    let body = serde_json::to_string(&json!({
        "contents": [{ "role": "user", "parts": [{ "text": "Reply with OK." }] }]
    }))
    .unwrap_or_default();

    let started = std::time::Instant::now();
    let cancel_flag = std::sync::atomic::AtomicBool::new(false);
    let cancel_notify = tokio::sync::Notify::new();
    let resp = post_json(
        &endpoint,
        &headers,
        &body,
        GEMINI_TEST_TIMEOUT,
        &cancel_flag,
        &cancel_notify,
    )
    .await?;
    let latency_ms = started.elapsed().as_millis() as u64;

    if !(200..300).contains(&resp.status) {
        return Err(extract_http_error_message(resp.status, &resp.body, Some(key)));
    }

    let preview = serde_json::from_slice::<Value>(&resp.body)
        .ok()
        .and_then(|v| {
            v.get("candidates")?
                .get(0)?
                .get("content")?
                .get("parts")?
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join(" ")
                })
        })
        .unwrap_or_default();

    Ok(CopilotProviderTestReport {
        ok: true,
        provider: CopilotProviderKind::Gemini,
        model,
        latency_ms,
        message: format!(
            "Gemini API ready ({})",
            if preview.trim().is_empty() {
                "HTTP 200".to_string()
            } else {
                sanitize_preview(preview.trim(), 80)
            }
        ),
    })
}

fn gemini_rank_key(id: &str) -> (u32, i32) {
    let lower = id.to_ascii_lowercase();
    let after_prefix = lower.strip_prefix("gemini-").unwrap_or(&lower);
    let ver_tok = after_prefix.split(['-', '_']).next().unwrap_or("");
    let mut nums = ver_tok.split('.').filter_map(|p| p.parse::<u32>().ok());
    let major = nums.next().unwrap_or(0);
    let minor = nums.next().unwrap_or(0);
    let version_score = major * 100 + minor;

    let mut tier_score: i32 = 0;
    if lower.contains("flash") {
        tier_score += 30;
    }
    if lower.contains("pro") {
        tier_score += 25;
    }
    if lower.contains("lite") || lower.contains("8b") {
        tier_score -= 10;
    }
    if lower.contains("preview") || lower.contains("exp") {
        tier_score -= 2;
    }
    (version_score, tier_score)
}

fn is_non_chat_gemini_id(lower_id: &str) -> bool {
    const EXCLUDED_SUBSTRINGS: &[&str] = &[
        "embedding",
        "imagen",
        "veo",
        "tts",
        "native-audio",
        "live",
        "aqa",
        "bisheng",
        "robotics",
        "computer-use",
    ];
    EXCLUDED_SUBSTRINGS.iter().any(|s| lower_id.contains(s))
}

pub async fn list_models(
    api_key: Option<&str>,
    origin_override: Option<&str>,
    forbidden_ports: &[u16],
) -> Result<CopilotModelListReport, StructuredError> {
    let key = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Enter and save your Gemini API key first.".to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        })?;
    let origin_str = origin_override.unwrap_or(GEMINI_FIXED_ORIGIN);
    let base_parsed = parse_and_validate_url(origin_str, false, forbidden_ports)?;
    let endpoint = base_parsed.join_path("/v1beta/models?pageSize=100")?;
    let headers = vec![("x-goog-api-key".to_string(), key.to_string())];

    let cancel_flag = std::sync::atomic::AtomicBool::new(false);
    let cancel_notify = tokio::sync::Notify::new();
    let resp = get_json(
        &endpoint,
        &headers,
        GEMINI_TEST_TIMEOUT,
        &cancel_flag,
        &cancel_notify,
    )
    .await?;

    if !(200..300).contains(&resp.status) {
        return Err(extract_http_error_message(resp.status, &resp.body, Some(key)));
    }

    let parsed: Value = serde_json::from_slice(&resp.body).map_err(|e| StructuredError {
        code: KiteErrorCode::ParseError,
        message: format!("Invalid JSON from Gemini /v1beta/models: {e}"),
        field: None,
        detail: None,
    })?;

    let items = parsed
        .get("models")
        .and_then(|v| v.as_array())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::ParseError,
            message: "Gemini /v1beta/models response missing models array.".to_string(),
            field: None,
            detail: None,
        })?;

    let mut seen = HashSet::new();
    let mut ranked: Vec<(u32, i32, usize, CopilotModelOption)> = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let Some(raw_name) = item.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Ok(id) = normalize_gemini_model_id(raw_name) else {
            continue;
        };
        let lower_id = id.to_ascii_lowercase();
        if !lower_id.starts_with("gemini-") || is_non_chat_gemini_id(&lower_id) {
            continue;
        }
        if let Some(methods) = item
            .get("supportedGenerationMethods")
            .and_then(|v| v.as_array())
        {
            let supports_generate = methods
                .iter()
                .any(|m| m.as_str() == Some("generateContent"));
            if !supports_generate {
                continue;
            }
        }
        if !seen.insert(id.clone()) {
            continue;
        }
        let display_name = item
            .get("displayName")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let label = match display_name {
            Some(dn) if dn != id => format!("{dn} ({id})"),
            _ => id.clone(),
        };
        let (ver_score, tier_score) = gemini_rank_key(&id);
        ranked.push((
            ver_score,
            tier_score,
            idx,
            CopilotModelOption {
                id,
                label,
                created_hint: item
                    .get("version")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            },
        ));
    }

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let models: Vec<CopilotModelOption> = ranked.into_iter().map(|(_, _, _, m)| m).collect();

    let recommended_model = models
        .iter()
        .find(|m| {
            let l = m.id.to_ascii_lowercase();
            l.contains("flash") && !l.contains("lite")
        })
        .or_else(|| {
            models
                .iter()
                .find(|m| m.id.to_ascii_lowercase().contains("pro"))
        })
        .or_else(|| models.first())
        .map(|m| m.id.clone());

    Ok(CopilotModelListReport {
        provider: CopilotProviderKind::Gemini,
        models,
        recommended_model,
        source: "Google Gemini /v1beta/models".to_string(),
    })
}
