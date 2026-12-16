use serde::{Deserialize, Serialize};

use crate::agent::PendingApprovalSummary;
use crate::agent::ApprovalStatus;
use crate::error::StructuredError;

/// Supported LLM / CLI backend families for the in-app KITE Studio AI Co-Pilot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CopilotProviderKind {
    OpenAiCompat,
    Gemini,
    Anthropic,
    LocalCli,
}

/// Supported auto-discovered local coding/AI CLIs invoked in read-only prompt mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalCliFlavor {
    Claude,
    Codex,
}

/// Settings for OpenAI-compatible HTTP endpoints (OpenAI, OpenRouter, DeepSeek, Groq, Ollama, LM Studio).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct OpenAiCompatProviderSettings {
    pub base_url: String,
    pub model: String,
}

impl Default for OpenAiCompatProviderSettings {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".to_string(),
            model: "gpt-4.1".to_string(),
        }
    }
}

/// Settings for Google Gemini (`generativelanguage.googleapis.com` `v1beta`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeminiProviderSettings {
    pub model: String,
}

impl Default for GeminiProviderSettings {
    fn default() -> Self {
        Self {
            model: "gemini-2.5-flash".to_string(),
        }
    }
}

/// Settings for Anthropic Claude (`api.anthropic.com` `/v1/messages`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnthropicProviderSettings {
    pub model: String,
}

impl Default for AnthropicProviderSettings {
    fn default() -> Self {
        Self {
            model: "claude-sonnet-4-6".to_string(),
        }
    }
}

/// Settings for auto-discovered local `claude` / `codex` CLI invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalCliProviderSettings {
    pub flavor: LocalCliFlavor,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl Default for LocalCliProviderSettings {
    fn default() -> Self {
        Self {
            flavor: LocalCliFlavor::Claude,
            model: None,
        }
    }
}

/// Non-secret persisted configuration for the in-app KITE Studio AI Co-Pilot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CopilotConfig {
    pub enabled: bool,
    pub active_provider: CopilotProviderKind,
    pub openai_compat: OpenAiCompatProviderSettings,
    pub gemini: GeminiProviderSettings,
    pub anthropic: AnthropicProviderSettings,
    pub local_cli: LocalCliProviderSettings,
}

impl Default for CopilotConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            active_provider: CopilotProviderKind::Gemini,
            openai_compat: OpenAiCompatProviderSettings::default(),
            gemini: GeminiProviderSettings::default(),
            anthropic: AnthropicProviderSettings::default(),
            local_cli: LocalCliProviderSettings::default(),
        }
    }
}

/// Masked credential state returned to UI (raw API keys are never returned after saving).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCredentialStatus {
    pub has_api_key: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_origin: Option<String>,
}

/// Discovery status for a locally installed CLI binary (`claude` or `codex`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredCliBinary {
    pub flavor: LocalCliFlavor,
    pub available: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version_hint: Option<String>,
}

/// Safe public configuration + auth readiness snapshot exposed to frontend UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotConfigView {
    pub config: CopilotConfig,
    pub configured: bool,
    pub openai_compat_auth: ProviderCredentialStatus,
    pub gemini_auth: ProviderCredentialStatus,
    pub anthropic_auth: ProviderCredentialStatus,
    pub discovered_clis: Vec<DiscoveredCliBinary>,
}

/// Health-check / connectivity test result for the selected AI Co-Pilot provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotProviderTestReport {
    pub ok: bool,
    pub provider: CopilotProviderKind,
    pub model: String,
    pub latency_ms: u64,
    pub message: String,
}

/// Single selectable model entry discovered from a provider API or local CLI cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotModelOption {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_hint: Option<String>,
}

/// Result of scanning available models for a Co-Pilot provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotModelListReport {
    pub provider: CopilotProviderKind,
    pub models: Vec<CopilotModelOption>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_model: Option<String>,
    pub source: String,
}

/// Transcript author role inside the Co-Pilot drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CopilotRole {
    User,
    Assistant,
}

/// Single tool invocation record displayed inside a Co-Pilot turn card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotToolCallStep {
    pub call_id: String,
    pub tool: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default)]
    pub is_error: bool,
}

/// Single ranked row inside an inline Co-Pilot docking / virtual screening result card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopilotRankingRow {
    pub rank: usize,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_id: Option<u32>,
    pub score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmsd_a: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hbonds: Option<u32>,
}

/// Rich scientific visual/table/file attachment automatically attached to [`CopilotChatMessage`] from tool outputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CopilotAttachment {
    Figure {
        title: String,
        filename: String,
        path: String,
        mime_type: String,
        data_url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        width: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        height: Option<u32>,
        sha256: String,
    },
    RankingTable {
        title: String,
        subtitle: String,
        metric_label: String,
        unit: String,
        complex_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        run_id: Option<u32>,
        #[serde(default)]
        rows: Vec<CopilotRankingRow>,
    },
    ArtifactFile {
        label: String,
        file_kind: String,
        filename: String,
        path: String,
        bytes: usize,
        sha256: String,
    },
}

/// Persisted-in-memory chat message entry rendered by the Co-Pilot drawer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopilotChatMessage {
    pub id: String,
    pub role: CopilotRole,
    pub content: String,
    #[serde(default)]
    pub tool_steps: Vec<CopilotToolCallStep>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<CopilotAttachment>,
    pub created_at_ms: u64,
}

/// Real-time Co-Pilot turn stream events pushed from Rust to the desktop UI over Tauri Channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CopilotStreamEvent {
    TurnStarted {
        turn_id: String,
        provider: CopilotProviderKind,
        model: String,
    },
    AssistantMessage {
        turn_id: String,
        text: String,
    },
    ToolCallStarted {
        turn_id: String,
        call_id: String,
        tool: String,
        args_preview: String,
    },
    ToolCallFinished {
        turn_id: String,
        call_id: String,
        tool: String,
        ok: bool,
        duration_ms: u64,
        summary: String,
    },
    ApprovalRequired {
        turn_id: String,
        approval: PendingApprovalSummary,
    },
    ApprovalResolved {
        turn_id: String,
        approval_id: String,
        status: ApprovalStatus,
    },
    TurnFinished {
        turn_id: String,
        message: CopilotChatMessage,
    },
    TurnCancelled {
        turn_id: String,
    },
    TurnError {
        turn_id: String,
        error: StructuredError,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::KiteErrorCode;

    #[test]
    fn copilot_proto_types_round_trip_serde() {
        let view = CopilotConfigView {
            config: CopilotConfig {
                enabled: true,
                active_provider: CopilotProviderKind::OpenAiCompat,
                openai_compat: OpenAiCompatProviderSettings {
                    base_url: "http://127.0.0.1:11434/v1".to_string(),
                    model: "qwen2.5:14b".to_string(),
                },
                gemini: GeminiProviderSettings::default(),
                anthropic: AnthropicProviderSettings::default(),
                local_cli: LocalCliProviderSettings {
                    flavor: LocalCliFlavor::Codex,
                    model: Some("gpt-5.4".to_string()),
                },
            },
            configured: true,
            openai_compat_auth: ProviderCredentialStatus {
                has_api_key: false,
                key_hint: None,
                bound_origin: Some("http://127.0.0.1:11434".to_string()),
            },
            gemini_auth: ProviderCredentialStatus {
                has_api_key: true,
                key_hint: Some("••••9a1b".to_string()),
                bound_origin: Some("https://generativelanguage.googleapis.com:443".to_string()),
            },
            anthropic_auth: ProviderCredentialStatus::default(),
            discovered_clis: vec![DiscoveredCliBinary {
                flavor: LocalCliFlavor::Claude,
                available: true,
                resolved_path: Some("C:\\Users\\Demo\\.local\\bin\\claude.exe".to_string()),
                version_hint: Some("claude-code".to_string()),
            }],
        };
        let enc = serde_json::to_string(&view).expect("serialize CopilotConfigView");
        let dec: CopilotConfigView = serde_json::from_str(&enc).expect("deserialize view");
        assert_eq!(dec, view);

        let evt = CopilotStreamEvent::ApprovalRequired {
            turn_id: "turn_1".to_string(),
            approval: PendingApprovalSummary {
                approval_id: "appr_1234".to_string(),
                session_epoch: 2,
                tool: "kite_dock".to_string(),
                category: "docking".to_string(),
                summary: "Run docking on 2HYY".to_string(),
                action_sha256: "deadbeef".to_string(),
                details: serde_json::json!({ "complex_id": "2HYY" }),
                status: ApprovalStatus::Pending,
                created_at_ms: 1700000000000,
                expires_at_ms: 1700000120000,
            },
        };
        let evt_json = serde_json::to_string(&evt).expect("serialize CopilotStreamEvent");
        let evt_dec: CopilotStreamEvent =
            serde_json::from_str(&evt_json).expect("deserialize CopilotStreamEvent");
        assert_eq!(evt_dec, evt);

        let err_evt = CopilotStreamEvent::TurnError {
            turn_id: "turn_2".to_string(),
            error: StructuredError {
                code: KiteErrorCode::PolicyDenied,
                message: "Recursion forbidden".to_string(),
                field: None,
                detail: None,
            },
        };
        let err_dec: CopilotStreamEvent =
            serde_json::from_str(&serde_json::to_string(&err_evt).unwrap()).unwrap();
        assert_eq!(err_dec, err_evt);

        let model_report = CopilotModelListReport {
            provider: CopilotProviderKind::Anthropic,
            models: vec![CopilotModelOption {
                id: "claude-sonnet-4-6".to_string(),
                label: "Claude Sonnet 4.6 (claude-sonnet-4-6)".to_string(),
                created_hint: Some("2026-02-17".to_string()),
            }],
            recommended_model: Some("claude-sonnet-4-6".to_string()),
            source: "Anthropic /v1/models".to_string(),
        };
        let mr_dec: CopilotModelListReport =
            serde_json::from_str(&serde_json::to_string(&model_report).unwrap()).unwrap();
        assert_eq!(mr_dec, model_report);

        let chat_msg = CopilotChatMessage {
            id: "msg_1".to_string(),
            role: CopilotRole::Assistant,
            content: "Tarama tamamlandı.".to_string(),
            tool_steps: vec![],
            attachments: vec![
                CopilotAttachment::Figure {
                    title: "2B Etkileşim Diyagramı".to_string(),
                    filename: "diagram.svg".to_string(),
                    path: "C:\\temp\\diagram.svg".to_string(),
                    mime_type: "image/svg+xml".to_string(),
                    data_url: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=".to_string(),
                    width: None,
                    height: None,
                    sha256: "abc123".to_string(),
                },
                CopilotAttachment::RankingTable {
                    title: "Toplu Tarama Sıralaması (2HYY)".to_string(),
                    subtitle: "2 ligand · Vina".to_string(),
                    metric_label: "Bağlanma Enerjisi".to_string(),
                    unit: "kcal/mol".to_string(),
                    complex_id: "2HYY".to_string(),
                    batch_id: Some("batch_1".to_string()),
                    run_id: None,
                    rows: vec![CopilotRankingRow {
                        rank: 1,
                        label: "imatinib".to_string(),
                        ligand_id: Some("lig_1".to_string()),
                        pose_id: Some(1),
                        score: -10.8,
                        secondary: Some("CNN 0.91".to_string()),
                        rmsd_a: Some(0.84),
                        hbonds: Some(4),
                    }],
                },
                CopilotAttachment::ArtifactFile {
                    label: "Toplu Tarama CSV".to_string(),
                    file_kind: "batch_csv".to_string(),
                    filename: "batch.csv".to_string(),
                    path: "C:\\temp\\batch.csv".to_string(),
                    bytes: 512,
                    sha256: "def456".to_string(),
                },
            ],
            created_at_ms: 1700000000500,
        };
        let chat_dec: CopilotChatMessage =
            serde_json::from_str(&serde_json::to_string(&chat_msg).unwrap()).unwrap();
        assert_eq!(chat_dec, chat_msg);
    }
}
