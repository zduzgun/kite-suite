use serde::{Deserialize, Serialize};

use crate::docking::GridBox;
use crate::error::StructuredError;

/// Human- or agent-selected residue context synchronized from the 3D/sequence/2D UI.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiResidueSelection {
    pub chain: String,
    pub res_seq: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub res_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atom_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Lightweight live workbench UI state pushed from an enrolled window to `kite-studiod`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WorkbenchUiState {
    pub window_id: String,
    pub ui_revision: u64,
    pub active_tab: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_complex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_pose_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyze_ligand_target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crystal_overlay_visible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_residue: Option<UiResidueSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_box: Option<GridBox>,
    #[serde(default)]
    pub measurements_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_frame_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub studio_preset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_optics: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_residues: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_overrides: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_appearance: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_label_config: Option<serde_json::Value>,
    #[serde(default)]
    pub updated_at_ms: u64,
}

/// Declarative scene patch applied atomically to a live KITE Studio window (`kite_view`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KiteViewPatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tab: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complex_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_ligand: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_residue: Option<UiResidueSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representations: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub studio_preset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub md_frame: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_optics: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_pocket_slab: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_view: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_residues: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_overrides: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_shortcut: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analyze_ligand_target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crystal_overlay_visible: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_appearance: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_label_config: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_camera_from_molstar: Option<bool>,
}

/// WebSocket message sent by an enrolled KITE Studio frontend window on `/api/agent/ui-ws`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiRelayClientMsg {
    Hello {
        token: String,
        window_id: String,
        state: WorkbenchUiState,
    },
    State {
        window_id: String,
        state: WorkbenchUiState,
    },
    Ack {
        request_id: String,
        ok: bool,
        ui_revision: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        data: Option<serde_json::Value>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<StructuredError>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        state: Option<Box<WorkbenchUiState>>,
    },
    HumanEvent {
        action: String,
        #[serde(default)]
        params: serde_json::Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_sha256: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_sha256: Option<String>,
    },
}

/// WebSocket message pushed by `kite-studiod` to an enrolled KITE Studio frontend window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum UiRelayServerMsg {
    Welcome {
        session_mode: String,
        ui_revision: u64,
        artifact_dir: String,
    },
    Command {
        request_id: String,
        action: String,
        payload: serde_json::Value,
    },
}

/// Actor recorded in unified workflow provenance (`recipe.kite.jsonl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProvenanceActor {
    Human,
    Agent,
}

/// Canonical provenance step recorded across UI, HTTP, CLI, and MCP tool calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProvenanceEntry {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub actor: ProvenanceActor,
    pub action: String,
    #[serde(default)]
    pub params: serde_json::Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<serde_json::Value>,
}

/// Metadata descriptor for an artifact saved safely under `<artifact_dir>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentArtifactInfo {
    pub artifact_id: String,
    pub kind: String,
    pub filename: String,
    pub path: String,
    pub mime_type: String,
    pub bytes: usize,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

/// Local discovery record written atomically for `kite-cli mcp` / `kite-cli ctl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSessionRecord {
    pub pid: u32,
    pub started_at_ms: u64,
    pub mode: String,
    pub base_url: String,
    pub agent_token: String,
    pub artifact_dir: String,
    pub version: String,
}

/// Lifecycle state for a policy-gated user confirmation (`PendingApproval`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalStatus {
    Pending,
    Approved,
    Consumed,
    Denied,
    Expired,
    Cancelled,
}

/// Serialized approval summary surfaced to the trusted desktop UI and Co-Pilot cards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingApprovalSummary {
    pub approval_id: String,
    pub session_epoch: u64,
    pub tool: String,
    pub category: String,
    pub summary: String,
    pub action_sha256: String,
    #[serde(default)]
    pub details: serde_json::Value,
    pub status: ApprovalStatus,
    pub created_at_ms: u64,
    pub expires_at_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::KiteErrorCode;

    #[test]
    fn agent_bridge_proto_types_round_trip_serde() {
        let state = WorkbenchUiState {
            window_id: "main".to_string(),
            ui_revision: 7,
            active_tab: "analyze".to_string(),
            active_complex: Some("2HYY".to_string()),
            active_run_id: Some(3),
            selected_pose_id: Some(1),
            analyze_ligand_target: Some("pose".to_string()),
            crystal_overlay_visible: Some(true),
            selected_residue: Some(UiResidueSelection {
                chain: "B".to_string(),
                res_seq: 25,
                res_name: Some("ASP".to_string()),
                atom_name: Some("OD1".to_string()),
                source: Some("sequence".to_string()),
            }),
            grid_box: None,
            measurements_count: 1,
            md_session_id: None,
            md_frame_index: None,
            studio_preset: Some("chimerax-porcelain".to_string()),
            camera: None,
            view_optics: Some(serde_json::json!({
                "projection": "orthographic",
                "slabEnabled": true,
                "slabNearOffset": -10.0,
                "slabFarOffset": 12.0,
                "fogEnabled": true,
                "fogFrontIntensity": 0.25,
                "fogBackIntensity": 0.65,
                "sliceMode": "view-plane"
            })),
            selected_residues: vec!["B:25".to_string(), "A:50".to_string()],
            residue_overrides: Some(serde_json::json!({
                "hidden": ["A:46"],
                "sticks": ["B:25"],
                "hiddenSticks": [],
                "colors": { "B:25": "#ef4444" }
            })),
            scene_appearance: Some(serde_json::json!({
                "presetId": "active-scene",
                "components": {
                    "cartoon": { "visible": false },
                    "surface": { "visible": true, "material": "satin-studio" }
                }
            })),
            residue_label_config: Some(serde_json::json!({
                "scope": "interacting",
                "showInStudio": true
            })),
            updated_at_ms: 1700000000000,
        };
        let hello = UiRelayClientMsg::Hello {
            token: "tok".to_string(),
            window_id: "main".to_string(),
            state,
        };
        let hello_json = serde_json::to_string(&hello).unwrap();
        let hello_rt: UiRelayClientMsg = serde_json::from_str(&hello_json).unwrap();
        assert_eq!(hello_rt, hello);

        let prov = ProvenanceEntry {
            seq: 1,
            timestamp_ms: 1700000000100,
            actor: ProvenanceActor::Agent,
            action: "kite_dock".to_string(),
            params: serde_json::json!({ "complex_id": "2HYY", "scoring": "vinardo", "seed": 42 }),
            input_sha256: Some("abc".to_string()),
            output_sha256: Some("def".to_string()),
            verification: Some(serde_json::json!({ "top1_affinity_kcal": -9.1 })),
        };
        let prov_rt: ProvenanceEntry =
            serde_json::from_str(&serde_json::to_string(&prov).unwrap()).unwrap();
        assert_eq!(prov_rt, prov);
        assert_eq!(KiteErrorCode::RequiresLiveWindow.as_str(), "REQUIRES_LIVE_WINDOW");
        assert_eq!(KiteErrorCode::AccessDenied.as_str(), "ACCESS_DENIED");
        assert_eq!(KiteErrorCode::SessionLost.as_str(), "SESSION_LOST");
        assert_eq!(KiteErrorCode::RevisionConflict.as_str(), "REVISION_CONFLICT");

        let patch = KiteViewPatch {
            window_id: Some("main".to_string()),
            tab: Some("analyze".to_string()),
            view_optics: Some(serde_json::json!({
                "projection": "orthographic",
                "orthoScale": 36.0,
                "slabEnabled": true,
                "slabNearOffset": -8.0,
                "slabFarOffset": 8.0,
                "fogEnabled": true,
                "fogFrontIntensity": 0.45,
                "fogBackIntensity": 0.65,
                "sliceMode": "view-slab",
                "sliceThickness": 12.0,
            })),
            auto_pocket_slab: Some(true),
            side_view: Some(true),
            selected_residues: Some(vec!["B:25".to_string()]),
            residue_overrides: Some(serde_json::json!({ "hidden": ["A:46"] })),
            ..Default::default()
        };
        let patch_rt: KiteViewPatch =
            serde_json::from_str(&serde_json::to_string(&patch).unwrap()).unwrap();
        assert_eq!(patch_rt, patch);

        let ack = UiRelayClientMsg::Ack {
            request_id: "req_1".to_string(),
            ok: true,
            ui_revision: 8,
            data: Some(serde_json::json!({ "ok": true })),
            error: None,
            state: Some(Box::new(WorkbenchUiState {
                window_id: "main".to_string(),
                ui_revision: 8,
                active_tab: "studio".to_string(),
                active_complex: Some("2HYY".to_string()),
                ..Default::default()
            })),
        };
        let ack_rt: UiRelayClientMsg =
            serde_json::from_str(&serde_json::to_string(&ack).unwrap()).unwrap();
        assert_eq!(ack_rt, ack);

        let ack_legacy: UiRelayClientMsg = serde_json::from_str(
            r#"{"type":"ack","request_id":"req_0","ok":true,"ui_revision":2}"#,
        )
        .unwrap();
        assert!(matches!(ack_legacy, UiRelayClientMsg::Ack { state: None, .. }));

        let appr = PendingApprovalSummary {
            approval_id: "appr_deadbeef".to_string(),
            session_epoch: 1,
            tool: "kite_dock".to_string(),
            category: "batch_docking".to_string(),
            summary: "Batch docking on 2HYY".to_string(),
            action_sha256: "abc123".to_string(),
            details: serde_json::json!({ "complex_id": "2HYY", "ligand_count": 10 }),
            status: ApprovalStatus::Pending,
            created_at_ms: 1700000000000,
            expires_at_ms: 1700000120000,
        };
        let appr_rt: PendingApprovalSummary =
            serde_json::from_str(&serde_json::to_string(&appr).unwrap()).unwrap();
        assert_eq!(appr_rt, appr);
    }
}
