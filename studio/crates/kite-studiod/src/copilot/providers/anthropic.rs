//! Anthropic Claude `/v1/messages` provider (`x-api-key`, `anthropic-version: 2023-06-01`, native `tool_use`).

use std::collections::HashSet;
use std::time::Duration;

use kite_proto::{
    AnthropicProviderSettings, CopilotChatMessage, CopilotModelListReport, CopilotModelOption,
    CopilotProviderKind, CopilotProviderTestReport, CopilotRole, CopilotStreamEvent,
    KiteErrorCode, StructuredError,
};
use serde_json::{json, Value};

use super::super::credentials::ANTHROPIC_FIXED_ORIGIN;
use super::super::http_client::{get_json, parse_and_validate_url, post_json};
use super::super::prompt::{anthropic_tools_payload, build_system_prompt};
use super::{
    execute_copilot_tool, extract_http_error_message, sanitize_preview, CopilotTurnRuntime,
    MAX_TOOL_ITERATIONS,
};

const ANTHROPIC_TIMEOUT: Duration = Duration::from_secs(120);
const ANTHROPIC_TEST_TIMEOUT: Duration = Duration::from_secs(20);
const ANTHROPIC_VERSION: &str = "2023-06-01";

pub async fn run_turn(
    settings: &AnthropicProviderSettings,
    api_key: Option<&str>,
    forbidden_ports: &[u16],
    history: &[CopilotChatMessage],
    user_prompt: &str,
    runtime: &CopilotTurnRuntime<'_>,
) -> Result<String, StructuredError> {
    let model = settings.model.trim();
    if model.is_empty() {
        return Err(StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: "Anthropic model name must not be empty.".to_string(),
            field: Some("model".to_string()),
            detail: None,
        });
    }
    let key = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Anthropic Claude requires an API key saved in AI Chat settings.".to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        })?;

    let origin_str = runtime
        .overrides
        .anthropic_origin
        .as_deref()
        .unwrap_or(ANTHROPIC_FIXED_ORIGIN);
    let base_parsed = parse_and_validate_url(origin_str, false, forbidden_ports)?;
    let endpoint = base_parsed.join_path("/v1/messages")?;

    let headers = vec![
        ("x-api-key".to_string(), key.to_string()),
        ("anthropic-version".to_string(), ANTHROPIC_VERSION.to_string()),
    ];

    let mut messages = Vec::new();
    for item in history {
        let role = match item.role {
            CopilotRole::User => "user",
            CopilotRole::Assistant => "assistant",
        };
        messages.push(json!({
            "role": role,
            "content": item.content,
        }));
    }
    messages.push(json!({
        "role": "user",
        "content": user_prompt,
    }));

    let system_prompt = build_system_prompt(runtime.broker, runtime.granted_paths);
    let tools = anthropic_tools_payload();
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
            "model": model,
            "max_tokens": 4096,
            "system": system_prompt,
            "tools": tools,
            "messages": messages,
        }))
        .map_err(|e| StructuredError {
            code: KiteErrorCode::InternalError,
            message: format!("Failed serializing Anthropic request: {e}"),
            field: None,
            detail: None,
        })?;

        let resp = post_json(
            &endpoint,
            &headers,
            &req_body,
            ANTHROPIC_TIMEOUT,
            runtime.cancelled,
            runtime.cancel_notify,
        )
        .await?;

        if !(200..300).contains(&resp.status) {
            return Err(extract_http_error_message(resp.status, &resp.body, Some(key)));
        }

        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|e| StructuredError {
            code: KiteErrorCode::ParseError,
            message: format!("Invalid JSON from Anthropic API: {e}"),
            field: None,
            detail: None,
        })?;

        let blocks = parsed
            .get("content")
            .and_then(|c| c.as_array())
            .cloned()
            .ok_or_else(|| StructuredError {
                code: KiteErrorCode::ParseError,
                message: "Anthropic response missing content array.".to_string(),
                field: None,
                detail: None,
            })?;

        let mut text_parts = Vec::new();
        let mut tool_uses: Vec<(String, String, Value)> = Vec::new();
        for blk in &blocks {
            match blk.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(txt) = blk.get("text").and_then(|v| v.as_str()) {
                        if !txt.trim().is_empty() {
                            text_parts.push(txt.trim().to_string());
                        }
                    }
                }
                Some("tool_use") => {
                    let id = blk
                        .get("id")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("anth_{iter}_{}", tool_uses.len()));
                    let name = blk
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let input = blk.get("input").cloned().unwrap_or_else(|| json!({}));
                    tool_uses.push((id, name, input));
                }
                _ => {}
            }
        }

        let joined_text = text_parts.join("\n").trim().to_string();
        if tool_uses.is_empty() {
            if !joined_text.is_empty() {
                final_text = joined_text.clone();
                runtime.emit_event(CopilotStreamEvent::AssistantMessage {
                    turn_id: runtime.turn_id.to_string(),
                    text: joined_text,
                });
            }
            return Ok(if final_text.is_empty() {
                "(Empty response from Claude.)".to_string()
            } else {
                final_text
            });
        }

        if !joined_text.is_empty() {
            final_text = joined_text;
        }

        messages.push(json!({
            "role": "assistant",
            "content": blocks,
        }));

        let mut result_blocks = Vec::with_capacity(tool_uses.len());
        for (call_id, tool_name, input) in tool_uses {
            let (tool_out, is_err) =
                execute_copilot_tool(runtime, &call_id, &tool_name, input).await?;
            let content_str = serde_json::to_string(&tool_out).unwrap_or_else(|_| "{}".to_string());
            result_blocks.push(json!({
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": content_str,
                "is_error": is_err,
            }));
        }

        messages.push(json!({
            "role": "user",
            "content": result_blocks,
        }));
    }

    Ok(format!(
        "{}\n\n(Stopped after reaching max {MAX_TOOL_ITERATIONS} tool iterations.)",
        if final_text.is_empty() {
            "Completed requested Claude tool calls."
        } else {
            &final_text
        }
    ))
}

pub async fn test_connection(
    settings: &AnthropicProviderSettings,
    api_key: Option<&str>,
    origin_override: Option<&str>,
    forbidden_ports: &[u16],
) -> Result<CopilotProviderTestReport, StructuredError> {
    let model = settings.model.trim();
    if model.is_empty() {
        return Err(StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: "Anthropic model name must not be empty.".to_string(),
            field: Some("model".to_string()),
            detail: None,
        });
    }
    let key = api_key
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Enter and save your Anthropic API key first.".to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        })?;
    let origin_str = origin_override.unwrap_or(ANTHROPIC_FIXED_ORIGIN);
    let base_parsed = parse_and_validate_url(origin_str, false, forbidden_ports)?;
    let endpoint = base_parsed.join_path("/v1/messages")?;
    let headers = vec![
        ("x-api-key".to_string(), key.to_string()),
        ("anthropic-version".to_string(), ANTHROPIC_VERSION.to_string()),
    ];
    let body = serde_json::to_string(&json!({
        "model": model,
        "max_tokens": 24,
        "messages": [{ "role": "user", "content": "Reply with OK." }]
    }))
    .unwrap_or_default();

    let started = std::time::Instant::now();
    let cancel_flag = std::sync::atomic::AtomicBool::new(false);
    let cancel_notify = tokio::sync::Notify::new();
    let resp = post_json(
        &endpoint,
        &headers,
        &body,
        ANTHROPIC_TEST_TIMEOUT,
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
            v.get("content")?
                .as_array()?
                .iter()
                .find_map(|b| b.get("text").and_then(|t| t.as_str()).map(str::to_string))
        })
        .unwrap_or_default();

    Ok(CopilotProviderTestReport {
        ok: true,
        provider: CopilotProviderKind::Anthropic,
        model: model.to_string(),
        latency_ms,
        message: format!(
            "Anthropic API ready ({})",
            if preview.trim().is_empty() {
                "HTTP 200".to_string()
            } else {
                sanitize_preview(preview.trim(), 80)
            }
        ),
    })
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
            message: "Enter and save your Anthropic API key first.".to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        })?;
    let origin_str = origin_override.unwrap_or(ANTHROPIC_FIXED_ORIGIN);
    let base_parsed = parse_and_validate_url(origin_str, false, forbidden_ports)?;
    let endpoint = base_parsed.join_path("/v1/models?limit=100")?;
    let headers = vec![
        ("x-api-key".to_string(), key.to_string()),
        ("anthropic-version".to_string(), ANTHROPIC_VERSION.to_string()),
    ];

    let cancel_flag = std::sync::atomic::AtomicBool::new(false);
    let cancel_notify = tokio::sync::Notify::new();
    let resp = get_json(
        &endpoint,
        &headers,
        ANTHROPIC_TEST_TIMEOUT,
        &cancel_flag,
        &cancel_notify,
    )
    .await?;

    if !(200..300).contains(&resp.status) {
        return Err(extract_http_error_message(resp.status, &resp.body, Some(key)));
    }

    let parsed: Value = serde_json::from_slice(&resp.body).map_err(|e| StructuredError {
        code: KiteErrorCode::ParseError,
        message: format!("Invalid JSON from Anthropic /v1/models: {e}"),
        field: None,
        detail: None,
    })?;

    let items = parsed
        .get("data")
        .and_then(|v| v.as_array())
        .ok_or_else(|| StructuredError {
            code: KiteErrorCode::ParseError,
            message: "Anthropic /v1/models response missing data array.".to_string(),
            field: None,
            detail: None,
        })?;

    let mut seen = HashSet::new();
    let mut models = Vec::new();
    for item in items {
        let Some(id) = item
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        else {
            continue;
        };
        if !seen.insert(id.clone()) {
            continue;
        }
        let display_name = item
            .get("display_name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let label = match display_name {
            Some(dn) if dn != id => format!("{dn} ({id})"),
            _ => id.clone(),
        };
        let created_hint = item
            .get("created_at")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().chars().take(10).collect::<String>())
            .filter(|s| !s.is_empty());
        models.push(CopilotModelOption {
            id,
            label,
            created_hint,
        });
    }

    let recommended_model = models
        .iter()
        .find(|m| m.id.to_ascii_lowercase().contains("sonnet"))
        .or_else(|| {
            models
                .iter()
                .find(|m| m.id.to_ascii_lowercase().contains("opus"))
        })
        .or_else(|| models.first())
        .map(|m| m.id.clone());

    Ok(CopilotModelListReport {
        provider: CopilotProviderKind::Anthropic,
        models,
        recommended_model,
        source: "Anthropic /v1/models".to_string(),
    })
}
