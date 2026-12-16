use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::routing::{get, post};
use axum::{Json, Router};
use kite_proto::{
    AnthropicProviderSettings, CopilotAttachment, CopilotConfig, CopilotProviderKind, CopilotRole,
    CopilotStreamEvent, GeminiProviderSettings, KiteErrorCode, OpenAiCompatProviderSettings,
    UiRelayClientMsg, UiRelayServerMsg, WorkbenchUiState,
};
use kite_studio_core::StudioCore;
use serde_json::{json, Value};
use tokio::net::TcpListener;

use crate::agent::{AgentBroker, MAX_AGENT_REPLY_BYTES};

use super::credentials::{mask_key_hint, redact_secret, CredentialStore, GEMINI_FIXED_ORIGIN};
use super::http_client::parse_and_validate_url;
use super::prompt::{gemini_tools_payload, parse_local_cli_envelope, LocalCliAction};
use super::providers::local_cli::enforce_recursion_guard;
use super::providers::CopilotEndpointOverrides;
use super::{extract_and_grant_user_paths, CopilotBroker};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "kite_copilot_test_{tag}_{}_{}",
        std::process::id(),
        &crate::agent::generate_csprng_token_hex()[..8]
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

struct TempDirCleanup(PathBuf);
impl Drop for TempDirCleanup {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

#[test]
fn ssrf_and_origin_bound_credential_guards() {
    let tmp = TempDirCleanup(temp_test_dir("creds"));
    let store = CredentialStore::with_dir(tmp.0.clone());

    // Remote http:// MUST be denied
    let remote_http = parse_and_validate_url("http://api.openai.com/v1", false, &[]).unwrap_err();
    assert_eq!(remote_http.code, KiteErrorCode::AccessDenied);

    // Link-local metadata 169.254.169.254 MUST be denied even over https
    let metadata = parse_and_validate_url("https://169.254.169.254/v1", false, &[]).unwrap_err();
    assert_eq!(metadata.code, KiteErrorCode::AccessDenied);

    // Loopback daemon port MUST be denied
    let own_port = parse_and_validate_url("http://127.0.0.1:41920/v1", false, &[41920]).unwrap_err();
    assert_eq!(own_port.code, KiteErrorCode::AccessDenied);

    // Embedded credentials in URL MUST be denied
    let creds_url =
        parse_and_validate_url("https://user:pass@api.openai.com/v1", false, &[]).unwrap_err();
    assert_eq!(creds_url.code, KiteErrorCode::AccessDenied);

    // Store secret key bound to Origin A
    assert_eq!(mask_key_hint("sk-proj-secret1234abcd"), "••••abcd");
    let view = store
        .set_api_key(
            CopilotProviderKind::OpenAiCompat,
            "sk-live-secret-9988",
            Some("https://api.openai.com/v1"),
            &[],
        )
        .expect("set openai key");
    assert!(view.openai_compat_auth.has_api_key);
    assert_eq!(
        view.openai_compat_auth.key_hint.as_deref(),
        Some("••••9988")
    );
    let raw_json = serde_json::to_string(&view).unwrap();
    assert!(!raw_json.contains("sk-live-secret-9988"));
    assert_eq!(
        redact_secret("err sk-live-secret-9988 boom", Some("sk-live-secret-9988")),
        "err [REDACTED] boom"
    );

    // Same origin resolves key cleanly
    let dec = store
        .resolve_api_key(
            CopilotProviderKind::OpenAiCompat,
            "https://api.openai.com:443",
        )
        .unwrap();
    assert_eq!(dec.as_deref(), Some("sk-live-secret-9988"));

    // Changing OpenAI base_url origin clears stored credential automatically (`SEC-01`)
    let next_cfg = CopilotConfig {
        enabled: true,
        active_provider: CopilotProviderKind::OpenAiCompat,
        openai_compat: OpenAiCompatProviderSettings {
            base_url: "https://openrouter.ai/api/v1".to_string(),
            model: "openai/gpt-4.1".to_string(),
        },
        ..Default::default()
    };
    let after = store.save_config(next_cfg, &[]).expect("save changed origin");
    assert!(!after.openai_compat_auth.has_api_key);
    assert!(store
        .resolve_api_key(
            CopilotProviderKind::OpenAiCompat,
            "https://openrouter.ai:443"
        )
        .unwrap()
        .is_none());
}

#[test]
fn gemini_schema_sanitizer_handles_all_24_tools() {
    let payload = gemini_tools_payload();
    let decls = payload[0]["functionDeclarations"]
        .as_array()
        .expect("functionDeclarations array");
    assert_eq!(decls.len(), 24);
    let serialized = serde_json::to_string(&payload).unwrap();
    assert!(!serialized.contains("additionalProperties"));
    assert!(!serialized.contains("\"default\""));
    assert!(!serialized.contains("minItems"));
}

#[test]
fn local_cli_envelope_and_recursion_guard() {
    let action_call = parse_local_cli_envelope(
        "```json\n{\"action\":\"call_tools\",\"calls\":[{\"tool\":\"kite_status\",\"arguments\":{}}]}\n```",
    );
    match action_call {
        LocalCliAction::CallTools(calls) => {
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].tool, "kite_status");
        }
        other => panic!("expected CallTools, got {other:?}"),
    }

    let action_final = parse_local_cli_envelope(
        r#"{"action":"final","reply":"2HYY pocket inspection complete."}"#,
    );
    assert_eq!(
        action_final,
        LocalCliAction::FinalReply("2HYY pocket inspection complete.".to_string())
    );

    // Recursion guard checks `KITE_COPILOT_DEPTH` without mutating global env in parallel tests unless isolated
    if std::env::var("KITE_COPILOT_DEPTH")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0)
        == 0
    {
        assert!(enforce_recursion_guard().is_ok());
    }
}

#[tokio::test]
async fn openai_compat_keyless_loopback_multi_step_tool_turn() {
    #[derive(Clone, Default)]
    struct MockOpenAi {
        calls: Arc<Mutex<Vec<Value>>>,
    }

    async fn handler(
        State(st): State<MockOpenAi>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        // Keyless Ollama mode MUST NOT emit Authorization header
        assert!(headers.get("authorization").is_none());
        let mut guard = st.calls.lock().unwrap();
        guard.push(body.clone());
        let step = guard.len();
        if step == 1 {
            Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "tc_1",
                            "type": "function",
                            "function": {
                                "name": "kite_status",
                                "arguments": "{}"
                            }
                        }]
                    }
                }]
            }))
        } else {
            let msgs = body["messages"].as_array().unwrap();
            let tool_msg = msgs.last().unwrap();
            assert_eq!(tool_msg["role"], "tool");
            assert_eq!(tool_msg["tool_call_id"], "tc_1");
            assert!(tool_msg["content"].as_str().unwrap().len() <= MAX_AGENT_REPLY_BYTES);
            Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Status inspected via keyless local Ollama."
                    }
                }]
            }))
        }
    }

    let state = MockOpenAi::default();
    let app = Router::new()
        .route("/v1/chat/completions", post(handler))
        .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = TempDirCleanup(temp_test_dir("openai"));
    let agent = Arc::new(AgentBroker::new(Arc::new(StudioCore::new(fixtures_dir()))));
    let copilot = CopilotBroker::with_store_dir(agent, tmp.0.clone());
    let cfg = CopilotConfig {
        enabled: true,
        active_provider: CopilotProviderKind::OpenAiCompat,
        openai_compat: OpenAiCompatProviderSettings {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            model: "qwen2.5:14b".to_string(),
        },
        ..Default::default()
    };
    let view = copilot.save_config(cfg, &[]).expect("save ollama cfg");
    assert!(view.configured);

    let events = Arc::new(Mutex::new(Vec::<CopilotStreamEvent>::new()));
    let ev_sink = Arc::clone(&events);
    let reply = copilot
        .run_turn("Check status", &[], move |e| {
            ev_sink.lock().unwrap().push(e);
        })
        .await
        .expect("run openai keyless turn");
    server.abort();

    assert_eq!(reply.content, "Status inspected via keyless local Ollama.");
    assert_eq!(reply.tool_steps.len(), 1);
    assert_eq!(reply.tool_steps[0].tool, "kite_status");
    assert_eq!(reply.tool_steps[0].status, "ok");
    assert_eq!(state.calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn gemini_header_auth_and_thought_signature_round_trip() {
    type GeminiCallLog = Arc<Mutex<Vec<(Option<String>, Value)>>>;

    #[derive(Clone, Default)]
    struct MockGemini {
        calls: GeminiCallLog,
    }

    async fn handler(
        State(st): State<MockGemini>,
        uri: Uri,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        let key_hdr = headers
            .get("x-goog-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        assert_eq!(key_hdr.as_deref(), Some("AIza-test-header-only-1234"));
        assert_eq!(uri.query(), None, "API key MUST NOT be sent in query string");

        let mut guard = st.calls.lock().unwrap();
        guard.push((uri.query().map(str::to_string), body.clone()));
        let step = guard.len();
        if step == 1 {
            Json(json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "thought": true, "text": "Checking complex status first." },
                            {
                                "functionCall": {
                                    "name": "kite_load_structure",
                                    "args": { "fixture_id": "2HYY", "select_in_ui": false }
                                },
                                "thoughtSignature": "sig_v3_opaque_token_xyz"
                            }
                        ]
                    }
                }]
            }))
        } else {
            // Verify Gemini 3 thoughtSignature was preserved verbatim on turn 2!
            let contents = body["contents"].as_array().unwrap();
            let model_turn = &contents[1];
            assert_eq!(
                model_turn["parts"][1]["thoughtSignature"],
                "sig_v3_opaque_token_xyz"
            );
            let fn_resp = &contents[2]["parts"][0]["functionResponse"];
            assert_eq!(fn_resp["name"], "kite_load_structure");
            assert_eq!(fn_resp["response"]["complex_id"], "2HYY");

            Json(json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{ "text": "Loaded 2HYY successfully." }]
                    }
                }]
            }))
        }
    }

    let state = MockGemini::default();
    let app = Router::new()
        .route("/v1beta/models/{model_action}", post(handler))
        .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = TempDirCleanup(temp_test_dir("gemini"));
    let agent = Arc::new(AgentBroker::new(Arc::new(StudioCore::new(fixtures_dir()))));
    let copilot = CopilotBroker::with_store_dir(agent, tmp.0.clone()).with_test_overrides(
        CopilotEndpointOverrides {
            gemini_origin: Some(format!("http://127.0.0.1:{port}")),
            anthropic_origin: None,
        },
    );
    copilot
        .save_config(
            CopilotConfig {
                enabled: true,
                active_provider: CopilotProviderKind::Gemini,
                gemini: GeminiProviderSettings {
                    model: "gemini-2.5-flash".to_string(),
                },
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    copilot
        .set_api_key(
            CopilotProviderKind::Gemini,
            "AIza-test-header-only-1234",
            None,
            &[],
        )
        .unwrap();

    // Ensure key persists safely even when bound to GEMINI_FIXED_ORIGIN
    assert!(copilot
        .store
        .resolve_api_key(CopilotProviderKind::Gemini, GEMINI_FIXED_ORIGIN)
        .unwrap()
        .is_some());

    let msg = copilot
        .run_turn("Load 2HYY", &[], |_| {})
        .await
        .expect("run gemini turn");
    server.abort();

    assert_eq!(msg.content, "Loaded 2HYY successfully.");
    assert_eq!(msg.tool_steps.len(), 1);
    assert_eq!(msg.tool_steps[0].tool, "kite_load_structure");
    assert_eq!(state.calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn anthropic_tool_use_and_interactive_approval_resume() {
    #[derive(Clone, Default)]
    struct MockAnthropic {
        step: Arc<Mutex<usize>>,
    }

    async fn handler(
        State(st): State<MockAnthropic>,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        assert_eq!(
            headers.get("x-api-key").and_then(|v| v.to_str().ok()),
            Some("sk-ant-test-secret-0001")
        );
        assert_eq!(
            headers.get("anthropic-version").and_then(|v| v.to_str().ok()),
            Some("2023-06-01")
        );
        let mut s = st.step.lock().unwrap();
        *s += 1;
        if *s == 1 {
            Json(json!({
                "content": [
                    { "type": "text", "text": "Saving project bundle first." },
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "kite_project_save",
                        "input": { "title": "Approved Bundle", "name": "copilot_bundle" }
                    }
                ]
            }))
        } else if *s == 2 {
            // Confirm first tool result was injected cleanly, then invoke approval-gated `kite_project_load`!
            let msgs = body["messages"].as_array().unwrap();
            let last = msgs.last().unwrap();
            assert_eq!(last["role"], "user");
            assert_eq!(last["content"][0]["type"], "tool_result");
            let saved_str = last["content"][0]["content"].as_str().unwrap();
            let saved_json: Value = serde_json::from_str(saved_str).unwrap();
            let saved_path = saved_json["artifact"]["path"].as_str().unwrap().to_string();
            Json(json!({
                "content": [{
                    "type": "tool_use",
                    "id": "toolu_2",
                    "name": "kite_project_load",
                    "input": { "path": saved_path }
                }]
            }))
        } else {
            let msgs = body["messages"].as_array().unwrap();
            let last = msgs.last().unwrap();
            assert_eq!(last["content"][0]["is_error"], false);
            Json(json!({
                "content": [
                    { "type": "text", "text": "Project loaded after user confirmation." }
                ]
            }))
        }
    }

    let state = MockAnthropic::default();
    let app = Router::new()
        .route("/v1/messages", post(handler))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = TempDirCleanup(temp_test_dir("anthropic"));
    let agent = Arc::new(AgentBroker::new(Arc::new(StudioCore::new(fixtures_dir()))));
    let _ = agent.enable("http://127.0.0.1:0", "desktop-copilot", Some(tmp.0.clone()), &[]);

    let copilot = Arc::new(
        CopilotBroker::with_store_dir(Arc::clone(&agent), tmp.0.join("cfg")).with_test_overrides(
            CopilotEndpointOverrides {
                gemini_origin: None,
                anthropic_origin: Some(format!("http://127.0.0.1:{port}")),
            },
        ),
    );
    copilot
        .save_config(
            CopilotConfig {
                enabled: true,
                active_provider: CopilotProviderKind::Anthropic,
                anthropic: AnthropicProviderSettings {
                    model: "claude-sonnet-4-5".to_string(),
                },
                ..Default::default()
            },
            &[],
        )
        .unwrap();
    copilot
        .set_api_key(
            CopilotProviderKind::Anthropic,
            "sk-ant-test-secret-0001",
            None,
            &[],
        )
        .unwrap();

    // Verify `kite_project_save` requires interactive approval (`PendingApproval`) and automatically
    // resumes once the UI calls `resolve_approval_from_ui(..., true)`.
    let agent_approver = Arc::clone(&agent);
    let seen_approval = Arc::new(Mutex::new(false));
    let seen_clone = Arc::clone(&seen_approval);
    let msg = copilot
        .run_turn("Export box and save project", &[], move |evt| {
            if let CopilotStreamEvent::ApprovalRequired { approval, .. } = evt {
                *seen_clone.lock().unwrap() = true;
                let ag = Arc::clone(&agent_approver);
                let id = approval.approval_id;
                tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                    let _ = ag.resolve_approval_from_ui(&id, true);
                });
            }
        })
        .await
        .expect("anthropic approval-resumed turn");
    server.abort();

    assert!(*seen_approval.lock().unwrap());
    assert_eq!(msg.content, "Project loaded after user confirmation.");
    assert_eq!(msg.tool_steps.len(), 2);
}

#[tokio::test]
async fn list_models_discovers_anthropic_gemini_and_openai_models() {
    async fn anth_models(headers: HeaderMap) -> Json<Value> {
        assert_eq!(
            headers.get("x-api-key").and_then(|v| v.to_str().ok()),
            Some("sk-ant-models-check")
        );
        assert_eq!(
            headers.get("anthropic-version").and_then(|v| v.to_str().ok()),
            Some("2023-06-01")
        );
        Json(json!({
            "data": [
                { "id": "claude-opus-4-6", "display_name": "Claude Opus 4.6", "created_at": "2026-02-05T00:00:00Z" },
                { "id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6", "created_at": "2026-02-17T00:00:00Z" }
            ]
        }))
    }

    async fn gem_models(uri: Uri, headers: HeaderMap) -> Json<Value> {
        assert_eq!(
            headers.get("x-goog-api-key").and_then(|v| v.to_str().ok()),
            Some("AIza-models-check")
        );
        assert!(
            !uri.query().unwrap_or("").contains("AIza"),
            "Gemini API key must never appear in query string"
        );
        Json(json!({
            "models": [
                {
                    "name": "models/text-embedding-004",
                    "displayName": "Text Embedding",
                    "supportedGenerationMethods": ["embedContent"]
                },
                {
                    "name": "models/gemini-2.0-flash",
                    "displayName": "Gemini 2.0 Flash",
                    "supportedGenerationMethods": ["generateContent"]
                },
                {
                    "name": "models/gemini-2.5-flash",
                    "displayName": "Gemini 2.5 Flash",
                    "supportedGenerationMethods": ["generateContent"]
                }
            ]
        }))
    }

    async fn openai_models() -> Json<Value> {
        Json(json!({
            "data": [
                { "id": "whisper-1", "created": 1700000000 },
                { "id": "text-embedding-3-small", "created": 1700000100 },
                { "id": "qwen2.5:7b", "created": 1710000000 },
                { "id": "llama3.3:70b", "created": 1720000000 }
            ]
        }))
    }

    let app = Router::new()
        .route("/v1/models", get(anth_models))
        .route("/v1beta/models", get(gem_models))
        .route("/models", get(openai_models));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = TempDirCleanup(temp_test_dir("list_models"));
    let agent = Arc::new(AgentBroker::new(Arc::new(StudioCore::new(fixtures_dir()))));
    let copilot = CopilotBroker::with_store_dir(agent, tmp.0.clone()).with_test_overrides(
        CopilotEndpointOverrides {
            gemini_origin: Some(format!("http://127.0.0.1:{port}")),
            anthropic_origin: Some(format!("http://127.0.0.1:{port}")),
        },
    );

    // Saving Anthropic key when initial default Gemini is unconfigured automatically switches active_provider
    let anth_view = copilot
        .set_api_key(
            CopilotProviderKind::Anthropic,
            "sk-ant-models-check",
            None,
            &[],
        )
        .unwrap();
    assert!(anth_view.configured);
    assert_eq!(anth_view.config.active_provider, CopilotProviderKind::Anthropic);

    let anth_report = copilot
        .list_models(CopilotProviderKind::Anthropic, None, None, &[])
        .await
        .expect("anthropic list_models");
    assert_eq!(anth_report.models.len(), 2);
    assert_eq!(
        anth_report.recommended_model.as_deref(),
        Some("claude-sonnet-4-6")
    );

    copilot
        .set_api_key(CopilotProviderKind::Gemini, "AIza-models-check", None, &[])
        .unwrap();
    let gem_report = copilot
        .list_models(CopilotProviderKind::Gemini, None, None, &[])
        .await
        .expect("gemini list_models");
    assert_eq!(gem_report.models.len(), 2);
    assert_eq!(gem_report.models[0].id, "gemini-2.5-flash");
    assert_eq!(
        gem_report.recommended_model.as_deref(),
        Some("gemini-2.5-flash")
    );

    let oa_base = format!("http://127.0.0.1:{port}");
    let oa_report = copilot
        .list_models(CopilotProviderKind::OpenAiCompat, Some(&oa_base), None, &[])
        .await
        .expect("loopback openai list_models");
    assert_eq!(oa_report.models.len(), 2);
    assert_eq!(oa_report.models[0].id, "llama3.3:70b");
    assert_eq!(oa_report.models[1].id, "qwen2.5:7b");

    server.abort();
}

#[tokio::test]
async fn conversational_folder_paste_ingests_directory_exports_figure_and_blocks_sensitive_paths() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const SDF_ONE: &str = "\
lig_alpha\n\
  KITE      3D\n\
\n\
  2  1  0  0  0  0  0  0  0  0999 V2000\n\
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n\
    1.5200    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n\
  1  2  1  0  0  0  0\n\
M  END\n\
$$$$\n";

    const SDF_TWO: &str = "\
lig_beta\n\
  KITE      3D\n\
\n\
  2  1  0  0  0  0  0  0  0  0999 V2000\n\
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n\
    1.4600    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n\
  1  2  1  0  0  0  0\n\
M  END\n\
$$$$\n";

    let tmp = TempDirCleanup(temp_test_dir("conv_folder"));
    let cfg_dir = tmp.0.join("cfg");
    let art_dir = tmp.0.join("artifacts");
    let ext_folder = tmp.0.join("dis ligand klasoru");
    let sensitive_ssh = tmp.0.join(".ssh");
    std::fs::create_dir_all(&cfg_dir).unwrap();
    std::fs::create_dir_all(&art_dir).unwrap();
    std::fs::create_dir_all(&ext_folder).unwrap();
    std::fs::create_dir_all(&sensitive_ssh).unwrap();
    std::fs::write(ext_folder.join("lig1.sdf"), SDF_ONE).unwrap();
    std::fs::write(ext_folder.join("lig2.sdf"), SDF_TWO).unwrap();
    std::fs::write(ext_folder.join("activities.csv"), "id,pk\nlig_alpha,8.1\n").unwrap();

    #[derive(Clone, Default)]
    struct MockConvState {
        calls: Arc<AtomicUsize>,
        ext_dir_str: String,
    }

    async fn mock_openai_handler(
        State(st): State<MockConvState>,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        let step = st.calls.fetch_add(1, Ordering::SeqCst);
        let full_body = body.to_string();
        match step {
            0 => {
                // Turn 1: User didn't specify a folder yet -> assistant asks conversationally
                assert!(full_body.contains("2HYY"));
                Json(json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Hangi klasördeki ligandları taramak istersiniz? Klasör yolunu yapıştırabilir veya 📁 ile seçebilirsiniz."
                        }
                    }]
                }))
            }
            1 => {
                // Turn 2: User pasted external directory path (with spaces + Turkish trailing prose)
                assert!(full_body.contains("User-granted local directories"));
                Json(json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_add",
                                    "type": "function",
                                    "function": {
                                        "name": "kite_add_ligands",
                                        "arguments": json!({
                                            "directory": st.ext_dir_str,
                                            "clear_existing": true
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "call_load",
                                    "type": "function",
                                    "function": {
                                        "name": "kite_load_structure",
                                        "arguments": json!({ "fixture_id": "2HYY" }).to_string()
                                    }
                                },
                                {
                                    "id": "call_box",
                                    "type": "function",
                                    "function": {
                                        "name": "kite_set_box",
                                        "arguments": json!({ "complex_id": "2HYY", "mode": "auto" }).to_string()
                                    }
                                }
                            ]
                        }
                    }]
                }))
            }
            2 => {
                // Verify directory ingestion result returned both ligands and detected companion activities.csv
                assert!(full_body.contains("activities.csv"));
                assert!(full_body.contains("lig_alpha"));
                Json(json!({
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_svg",
                                    "type": "function",
                                    "function": {
                                        "name": "kite_export",
                                        "arguments": json!({
                                            "kind": "diagram_2d_svg",
                                            "complex_id": "2HYY"
                                        }).to_string()
                                    }
                                },
                                {
                                    "id": "call_png",
                                    "type": "function",
                                    "function": {
                                        "name": "kite_render",
                                        "arguments": json!({
                                            "backend": "workbench_capture",
                                            "complex_id": "2HYY",
                                            "samples": 8
                                        }).to_string()
                                    }
                                }
                            ]
                        }
                    }]
                }))
            }
            _ => Json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Klasördeki 2 ligand eklendi ve 2B/3B görsel figürler üretildi."
                    }
                }]
            })),
        }
    }

    let ext_canonical = std::fs::canonicalize(&ext_folder).unwrap();
    let ext_display = super::super::agent::strip_windows_verbatim_local_drive(&ext_canonical.to_string_lossy());
    let state = MockConvState {
        calls: Arc::new(AtomicUsize::new(0)),
        ext_dir_str: ext_display.clone(),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_openai_handler))
        .with_state(state);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let agent = Arc::new(AgentBroker::new(Arc::new(StudioCore::new(fixtures_dir()))));
    let _ = agent.enable(
        "http://127.0.0.1:0",
        "desktop-copilot",
        Some(art_dir.clone()),
        &[],
    );

    // Sensitive paths (.ssh and credential store dir) MUST NEVER be auto-granted from user text
    let denied_grants = extract_and_grant_user_paths(
        &format!("Tara: {} ve {}", sensitive_ssh.display(), cfg_dir.display()),
        &cfg_dir,
        &agent,
    );
    assert!(
        denied_grants.is_empty(),
        "sensitive paths unexpectedly granted: {denied_grants:?}"
    );

    let init_state = WorkbenchUiState {
        window_id: "main".to_string(),
        active_tab: "docking".to_string(),
        ..Default::default()
    };
    let (epoch, mut rx) = agent
        .ui_relay
        .enroll_direct_window("main", init_state)
        .await;
    let agent_responder = Arc::clone(&agent);
    let saw_sync_ligands = Arc::new(Mutex::new(false));
    let saw_lig_clone = Arc::clone(&saw_sync_ligands);
    let responder = tokio::spawn(async move {
        let mut rev = 1u64;
        let mut cur_state = WorkbenchUiState {
            window_id: "main".to_string(),
            active_tab: "docking".to_string(),
            ..Default::default()
        };
        while let Some(msg) = rx.recv().await {
            if let UiRelayServerMsg::Command {
                request_id,
                action,
                ..
            } = msg
            {
                if action == "sync_ligands" {
                    *saw_lig_clone.lock().unwrap() = true;
                }
                rev += 1;
                cur_state.ui_revision = rev;
                let data = match action.as_str() {
                    "export_diagram_2d_svg" => Some(json!({
                        "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"320\" height=\"240\"><rect width=\"10\" height=\"10\"/></svg>"
                    })),
                    "render_figure" => Some(json!({
                        "png_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                        "width": 1280,
                        "height": 720
                    })),
                    _ => None,
                };
                if !request_id.starts_with("notify_") {
                    let ack = UiRelayClientMsg::Ack {
                        request_id,
                        ok: true,
                        ui_revision: rev,
                        data,
                        error: None,
                        state: Some(Box::new(cur_state.clone())),
                    };
                    agent_responder
                        .ui_relay
                        .handle_direct_client_msg(&agent_responder, "main", epoch, ack)
                        .await;
                }
            }
        }
    });

    let copilot = CopilotBroker::with_store_dir(Arc::clone(&agent), cfg_dir);
    let init_cfg = CopilotConfig {
        enabled: true,
        active_provider: CopilotProviderKind::OpenAiCompat,
        openai_compat: OpenAiCompatProviderSettings {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            model: "qwen2.5:14b".to_string(),
        },
        ..Default::default()
    };
    copilot.save_config(init_cfg, &[]).unwrap();

    // Turn 1: AI asks which folder to use
    let reply1 = copilot
        .run_turn("2HYY proteinine çoklu docking yap", &[], |_| {})
        .await
        .expect("turn 1 clarify folder");
    assert!(reply1.content.contains("Hangi klasördeki"));
    assert!(reply1.attachments.is_empty());

    // Turn 2: User pastes folder path with spaces + Turkish suffix -> imports ligands & attaches SVG + PNG figures
    let prompt2 = format!(
        "Şu klasördeki ligandları kullan: {} içindekileri tara ve figür üret",
        ext_display
    );
    let reply2 = copilot
        .run_turn(&prompt2, &[], |_| {})
        .await
        .expect("turn 2 folder ingest and render");

    agent.ui_relay.disconnect_direct_window("main", Some(epoch)).await;
    let _ = responder.await;
    server.abort();

    assert_eq!(reply2.role, CopilotRole::Assistant);
    assert!(reply2.content.contains("2 ligand eklendi"));
    assert_eq!(agent.core.list_ligands().len(), 2);
    assert!(*saw_sync_ligands.lock().unwrap());

    let svg_fig_ok = reply2.attachments.iter().any(|a| {
        matches!(
            a,
            CopilotAttachment::Figure { mime_type, data_url, .. }
                if mime_type == "image/svg+xml" && data_url.starts_with("data:image/svg+xml;base64,")
        )
    });
    let png_fig_ok = reply2.attachments.iter().any(|a| {
        matches!(
            a,
            CopilotAttachment::Figure { mime_type, data_url, .. }
                if mime_type == "image/png" && data_url.starts_with("data:image/png;base64,")
        )
    });
    assert!(svg_fig_ok, "expected inline SVG figure attachment: {:?}", reply2.attachments);
    assert!(png_fig_ok, "expected inline PNG figure attachment: {:?}", reply2.attachments);
}
