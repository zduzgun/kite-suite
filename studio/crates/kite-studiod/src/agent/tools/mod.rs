//! Tool dispatch router for KITE Studio's 24 MCP / CLI tools.

pub mod affinity;
pub mod analysis;
pub mod docking;
pub mod project;
pub mod render_md;

use axum::http::StatusCode;
use kite_proto::StructuredError;
use serde_json::{json, Value};

use super::{bad_req, AgentBroker};

pub(crate) async fn dispatch_agent_tool(
    broker: &AgentBroker,
    tool: &str,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    match tool.trim() {
        "kite_status" => Ok(broker.status_snapshot()),
        "kite_ui_state" => Ok(match broker.ui_relay.current_state() {
            Some(st) => {
                let mut v = serde_json::to_value(st).unwrap_or_else(|_| json!({}));
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("ui_connected".to_string(), Value::Bool(true));
                }
                v
            }
            None => json!({ "ui_connected": false, "state": Value::Null }),
        }),
        "kite_load_structure" => analysis::tool_load_structure(broker, args).await,
        "kite_add_ligands" => analysis::tool_add_ligands(broker, args).await,
        "kite_inspect_prep" => analysis::tool_inspect_prep(broker, args).await,
        "kite_set_box" => analysis::tool_set_box(broker, args).await,
        "kite_dock" => docking::tool_dock(broker, args).await,
        "kite_rescore" => docking::tool_rescore(broker, args).await,
        "kite_batch_rescore" => docking::tool_batch_rescore(broker, args).await,
        "kite_affinity" => affinity::tool_affinity(broker, args).await,
        "kite_job" => docking::tool_job(broker, args).await,
        "kite_poses" => docking::tool_poses(broker, args).await,
        "kite_compare_poses" => analysis::tool_compare_poses(broker, args).await,
        "kite_interactions" => analysis::tool_interactions(broker, args).await,
        "kite_analyze" => analysis::tool_analyze(broker, args).await,
        "kite_superpose" => analysis::tool_superpose(broker, args).await,
        "kite_surface" => analysis::tool_surface(broker, args).await,
        "kite_md" => render_md::tool_md(broker, args).await,
        "kite_view" => render_md::tool_view(broker, args).await,
        "kite_render" => render_md::tool_render(broker, args).await,
        "kite_export" => render_md::tool_export(broker, args).await,
        "kite_project_save" => project::tool_project_save(broker, args).await,
        "kite_project_inspect" => project::tool_project_inspect(broker, args).await,
        "kite_project_load" => project::tool_project_load(broker, args).await,
        other => Err(bad_req("tool", format!("Unknown agent tool '{other}'"))),
    }
}
