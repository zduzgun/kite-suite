//! OpenAI-compatible Chat Completions provider (OpenAI, OpenRouter, DeepSeek, Groq, Ollama, LM Studio).

use std::collections::HashSet;
use std::time::Duration;

use kite_proto::{
    CopilotChatMessage, CopilotModelListReport, CopilotModelOption, CopilotProviderKind,
    CopilotProviderTestReport, CopilotRole, CopilotStreamEvent, KiteErrorCode,
    OpenAiCompatProviderSettings, StructuredError,
};
use serde_json::{json, Value};

use super::super::http_client::{get_json, parse_and_validate_url, post_json};
use super::super::prompt::{build_system_prompt, openai_tools_payload};
use super::{
    execute_copilot_tool, extract_http_error_message, sanitize_preview, CopilotTurnRuntime,
    MAX_TOOL_ITERATIONS,
};

const OPENAI_TIMEOUT: Duration = Duration::from_secs(120);
const OPENAI_TEST_TIMEOUT: Duration = Duration::from_secs(20);

pub async fn run_turn(
    settings: &OpenAiCompatProviderSettings,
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
            message: "OpenAI-compatible model name must not be empty.".to_string(),
            field: Some("model".to_string()),
            detail: None,
        });
    }

    let base_parsed = parse_and_validate_url(&settings.base_url, false, forbidden_ports)?;
    let chat_url = base_parsed.join_path("/chat/completions")?;
    let auth_key = api_key.map(str::trim).filter(|s| !s.is_empty());
    if !chat_url.is_loopback && auth_key.is_none() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Remote OpenAI-compatible endpoints require an API key saved in AI Chat settings."
                .to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        });
    }

    let mut headers = Vec::new();
    if let Some(key) = auth_key {
        headers.push(("Authorization".to_string(), format!("Bearer {key}")));
    }

    let mut messages = Vec::new();
    messages.push(json!({
        "role": "system",
        "content": build_system_prompt(runtime.broker, runtime.granted_paths),
    }));
    for item in history {
        let role_str = match item.role {
            CopilotRole::User => "user",
            CopilotRole::Assistant => "assistant",
        };
        messages.push(json!({
            "role": role_str,
            "content": item.content,
        }));
    }
    messages.push(json!({
        "role": "user",
        "content": user_prompt,
    }));

    let tools = openai_tools_payload();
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
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto"
        }))
        .map_err(|e| StructuredError {
            code: KiteErrorCode::InternalError,
            message: format!("Failed serializing OpenAI request: {e}"),
            field: None,
            detail: None,
        })?;

        let resp = post_json(
            &chat_url,
            &headers,
            &req_body,
            OPENAI_TIMEOUT,
            runtime.cancelled,
            runtime.cancel_notify,
        )
        .await?;

        if !(200..300).contains(&resp.status) {
            return Err(extract_http_error_message(resp.status, &resp.body, auth_key));
        }

        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|e| StructuredError {
            code: KiteErrorCode::ParseError,
            message: format!("Invalid JSON from OpenAI-compatible endpoint: {e}"),
            field: None,
            detail: None,
        })?;

        let msg_val = parsed
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .cloned()
            .ok_or_else(|| StructuredError {
                code: KiteErrorCode::ParseError,
                message: "OpenAI response missing choices[0].message.".to_string(),
                field: None,
                detail: None,
            })?;

        let text_part = extract_openai_text(msg_val.get("content"));
        let tool_calls = msg_val
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        if tool_calls.is_empty() {
            if !text_part.is_empty() {
                final_text = text_part.clone();
                runtime.emit_event(CopilotStreamEvent::AssistantMessage {
                    turn_id: runtime.turn_id.to_string(),
                    text: text_part,
                });
            }
            return Ok(if final_text.is_empty() {
                "(Empty response from model.)".to_string()
            } else {
                final_text
            });
        }

        if !text_part.is_empty() {
            final_text = text_part;
        }
        messages.push(msg_val.clone());

        for (tc_idx, tc) in tool_calls.iter().enumerate() {
            let call_id = tc
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("call_{iter}_{tc_idx}"));

            let func = tc.get("function").unwrap_or(&Value::Null);
            let tool_name = func
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();

            let raw_args = func.get("arguments");
            let args_val = match raw_args {
                Some(Value::String(s)) => {
                    let t = s.trim();
                    if t.is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str::<Value>(t).unwrap_or_else(|_| json!({}))
                    }
                }
                Some(Value::Object(m)) => Value::Object(m.clone()),
                _ => json!({}),
            };

            let (tool_out, _is_err) =
                execute_copilot_tool(runtime, &call_id, tool_name, args_val).await?;
            let content_str = serde_json::to_string(&tool_out).unwrap_or_else(|_| "{}".to_string());
            messages.push(json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": content_str,
            }));
        }
    }

    Ok(format!(
        "{}\n\n(Stopped after reaching max {MAX_TOOL_ITERATIONS} tool iterations.)",
        if final_text.is_empty() {
            "Completed requested tool calls."
        } else {
            &final_text
        }
    ))
}

fn extract_openai_text(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| item.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string(),
        _ => String::new(),
    }
}

pub async fn test_connection(
    settings: &OpenAiCompatProviderSettings,
    api_key: Option<&str>,
    forbidden_ports: &[u16],
) -> Result<CopilotProviderTestReport, StructuredError> {
    let model = settings.model.trim();
    if model.is_empty() {
        return Err(StructuredError {
            code: KiteErrorCode::InvalidDockingConfig,
            message: "Model name must not be empty.".to_string(),
            field: Some("model".to_string()),
            detail: None,
        });
    }
    let base_parsed = parse_and_validate_url(&settings.base_url, false, forbidden_ports)?;
    let chat_url = base_parsed.join_path("/chat/completions")?;
    let auth_key = api_key.map(str::trim).filter(|s| !s.is_empty());
    if !chat_url.is_loopback && auth_key.is_none() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Enter and save an API key for remote HTTPS OpenAI-compatible providers."
                .to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        });
    }
    let mut headers = Vec::new();
    if let Some(key) = auth_key {
        headers.push(("Authorization".to_string(), format!("Bearer {key}")));
    }
    let req_body = serde_json::to_string(&json!({
        "model": model,
        "messages": [{ "role": "user", "content": "Reply with OK." }]
    }))
    .unwrap_or_default();

    let started = std::time::Instant::now();
    let cancel_flag = std::sync::atomic::AtomicBool::new(false);
    let cancel_notify = tokio::sync::Notify::new();
    let resp = post_json(
        &chat_url,
        &headers,
        &req_body,
        OPENAI_TEST_TIMEOUT,
        &cancel_flag,
        &cancel_notify,
    )
    .await?;
    let latency_ms = started.elapsed().as_millis() as u64;

    if !(200..300).contains(&resp.status) {
        return Err(extract_http_error_message(resp.status, &resp.body, auth_key));
    }

    let reply_preview = serde_json::from_slice::<Value>(&resp.body)
        .ok()
        .and_then(|v| v.get("choices")?.get(0)?.get("message")?.get("content").cloned())
        .map(|c| extract_openai_text(Some(&c)))
        .unwrap_or_default();

    Ok(CopilotProviderTestReport {
        ok: true,
        provider: CopilotProviderKind::OpenAiCompat,
        model: model.to_string(),
        latency_ms,
        message: format!(
            "Connected to {} ({})",
            base_parsed.origin_key,
            if reply_preview.is_empty() {
                "HTTP 200".to_string()
            } else {
                sanitize_preview(&reply_preview, 80)
            }
        ),
    })
}

fn is_non_chat_openai_id(lower_id: &str) -> bool {
    lower_id.starts_with("whisper")
        || lower_id.starts_with("tts-")
        || lower_id.starts_with("dall-e")
        || lower_id.contains("embedding")
        || lower_id.contains("moderation")
        || lower_id.starts_with("babbage")
        || lower_id.starts_with("davinci")
        || lower_id.starts_with("sora")
        || lower_id.starts_with("gpt-image")
        || lower_id.contains("-realtime")
        || lower_id.contains("-audio")
        || lower_id.contains("-transcribe")
        || lower_id.contains("-tts")
}

fn parse_openai_or_ollama_models(
    parsed: &Value,
) -> Option<Vec<(Option<i64>, usize, CopilotModelOption)>> {
    if let Some(arr) = parsed.get("data").and_then(|v| v.as_array()) {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (idx, item) in arr.iter().enumerate() {
            let Some(id) = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                continue;
            };
            if is_non_chat_openai_id(&id.to_ascii_lowercase()) || !seen.insert(id.clone()) {
                continue;
            }
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let label = match name {
                Some(n) if n != id => format!("{n} ({id})"),
                _ => id.clone(),
            };
            let created = item.get("created").and_then(|v| v.as_i64());
            out.push((
                created,
                idx,
                CopilotModelOption {
                    id,
                    label,
                    created_hint: created.map(|c| c.to_string()),
                },
            ));
        }
        return Some(out);
    }

    if let Some(arr) = parsed.get("models").and_then(|v| v.as_array()) {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (idx, item) in arr.iter().enumerate() {
            let Some(id) = item
                .get("name")
                .or_else(|| item.get("model"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
            else {
                continue;
            };
            if is_non_chat_openai_id(&id.to_ascii_lowercase()) || !seen.insert(id.clone()) {
                continue;
            }
            let size_hint = item
                .get("details")
                .and_then(|d| d.get("parameter_size"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let label = match &size_hint {
                Some(sz) => format!("{id} ({sz})"),
                None => id.clone(),
            };
            out.push((
                None,
                idx,
                CopilotModelOption {
                    id,
                    label,
                    created_hint: size_hint,
                },
            ));
        }
        return Some(out);
    }

    None
}

pub async fn list_models(
    base_url: &str,
    api_key: Option<&str>,
    forbidden_ports: &[u16],
) -> Result<CopilotModelListReport, StructuredError> {
    let base_parsed = parse_and_validate_url(base_url, false, forbidden_ports)?;
    let models_url = base_parsed.join_path("/models")?;
    let auth_key = api_key.map(str::trim).filter(|s| !s.is_empty());
    if !models_url.is_loopback && auth_key.is_none() {
        return Err(StructuredError {
            code: KiteErrorCode::AccessDenied,
            message: "Enter and save an API key first to scan remote OpenAI-compatible models."
                .to_string(),
            field: Some("api_key".to_string()),
            detail: None,
        });
    }

    let mut headers = Vec::new();
    if let Some(key) = auth_key {
        headers.push(("Authorization".to_string(), format!("Bearer {key}")));
    }

    let cancel_flag = std::sync::atomic::AtomicBool::new(false);
    let cancel_notify = tokio::sync::Notify::new();
    let mut resp = get_json(
        &models_url,
        &headers,
        OPENAI_TEST_TIMEOUT,
        &cancel_flag,
        &cancel_notify,
    )
    .await?;
    let mut used_ollama_tags = false;

    if !(200..300).contains(&resp.status) && base_parsed.is_loopback {
        if let Ok(tags_url) = base_parsed.with_root_path("/api/tags") {
            if let Ok(tags_resp) = get_json(
                &tags_url,
                &headers,
                OPENAI_TEST_TIMEOUT,
                &cancel_flag,
                &cancel_notify,
            )
            .await
            {
                if (200..300).contains(&tags_resp.status) {
                    resp = tags_resp;
                    used_ollama_tags = true;
                }
            }
        }
    }

    if !(200..300).contains(&resp.status) {
        return Err(extract_http_error_message(resp.status, &resp.body, auth_key));
    }

    let parsed: Value = serde_json::from_slice(&resp.body).map_err(|e| StructuredError {
        code: KiteErrorCode::ParseError,
        message: format!("Invalid JSON from /models endpoint: {e}"),
        field: None,
        detail: None,
    })?;

    let mut items = parse_openai_or_ollama_models(&parsed).ok_or_else(|| StructuredError {
        code: KiteErrorCode::ParseError,
        message: "Endpoint response missing expected data[] or models[] array.".to_string(),
        field: None,
        detail: None,
    })?;

    items.sort_by(|a, b| match (b.0, a.0) {
        (Some(cb), Some(ca)) => cb.cmp(&ca).then_with(|| a.1.cmp(&b.1)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.1.cmp(&b.1),
    });

    let models: Vec<CopilotModelOption> = items.into_iter().take(120).map(|(_, _, m)| m).collect();

    let recommended_model = if base_parsed.is_loopback {
        models.first().map(|m| m.id.clone())
    } else {
        models
            .iter()
            .find(|m| {
                let l = m.id.to_ascii_lowercase();
                (l.starts_with("gpt-5") || l.starts_with("gpt-4.1") || l.starts_with("gpt-4o"))
                    && !l.contains("mini")
                    && !l.contains("nano")
            })
            .or_else(|| {
                models.iter().find(|m| {
                    let l = m.id.to_ascii_lowercase();
                    l.starts_with("gpt-5") || l.starts_with("gpt-4.1") || l.starts_with("gpt-4o")
                })
            })
            .or_else(|| models.first())
            .map(|m| m.id.clone())
    };

    let source = if used_ollama_tags {
        "Ollama /api/tags".to_string()
    } else if base_parsed.is_loopback {
        "Local Endpoint /models".to_string()
    } else {
        "OpenAI-Compatible /models".to_string()
    };

    Ok(CopilotModelListReport {
        provider: CopilotProviderKind::OpenAiCompat,
        models,
        recommended_model,
        source,
    })
}
