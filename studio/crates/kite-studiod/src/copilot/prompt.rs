//! System prompt builder, live workbench context serializer, and per-provider tool schema adapters.

use serde_json::{json, Map, Value};

use crate::agent::{agent_tool_definitions, AgentBroker};

/// Builds a compact, grounded system prompt injected with current KITE Studio workbench state and user-granted directories.
pub fn build_system_prompt(broker: &AgentBroker, granted_paths: &[String]) -> String {
    let status = broker.status_snapshot();
    let ui_state = broker.ui_relay.current_state();
    let status_compact = serde_json::to_string(&status).unwrap_or_else(|_| "{}".to_string());
    let ui_compact = ui_state
        .and_then(|s| serde_json::to_string(&s).ok())
        .unwrap_or_else(|| "null".to_string());
    let granted_section = if granted_paths.is_empty() {
        String::new()
    } else {
        let joined = serde_json::to_string(granted_paths).unwrap_or_else(|_| "[]".to_string());
        format!("\nUser-granted local directories/paths available to inspect or load this turn: {joined}")
    };

    format!(
        "You are KITE Studio's conversational scientific AI Co-Pilot working interactively inside the user's molecular workbench.\n\
         Tabs: docking (Tab 1: receptor prep, 3D GridBox, Vina/KITE Apex/GNINA docking, batch virtual screening), analyze (Tab 2: sequence strip, distance/angle measurements, 2D diagram, EDT surfaces, superposition, view_optics/slab/fog/slice), studio (Tab 3: WebGPU Path Tracer + Intel OIDN & Blender render), md (Tab 4: streaming MD trajectories), affinity (Tab 5: Boltz-2 GPU Affinity & experimental pK/Ki/Kd/IC50 benchmark validation).\n\
         Conversational Workflow Rules:\n\
         1. Clarify missing inputs naturally before guessing: If the user asks for an operation (e.g. multi-ligand / batch docking, affinity validation, or MD analysis) without specifying required files or targets:\n\
            - Check `loaded_complexes`, `active_complex`, and `loaded_ligands` in the current snapshot first.\n\
            - If no receptor is loaded, ask concisely which protein to use (built-in `2HYY`, `3HTB`, `4DFR`, or a local `.pdb`/`.cif` file).\n\
            - If no ligands are loaded for batch docking/screening, ask directly which folder or `.sdf`/`.mol2` file contains the ligands (remind the user they can paste the folder path directly in chat or click the folder button).\n\
         2. Folder ingestion & batch virtual screening pipeline:\n\
            - Whenever the user supplies or pastes a local folder path, inspect/import it with `kite_add_ligands(directory=\"<path>\", clear_existing=true)` (or `scan_only=true` first if you only want to preview what `.sdf`/`.mol2`, `.pdb`/`.cif`, `.csv`/`.tsv`, `.gro`/`.xtc` files exist in that folder).\n\
            - If the folder also contains a receptor `.pdb`/`.cif` and no receptor is open (or the user asked to load from the folder), call `kite_load_structure(path=\"...\")`.\n\
            - Ensure a pocket GridBox is configured (`kite_set_box(complex_id, mode=\"auto\")` when a bound ligand is present, or `\"blind\"` / ask the user for apo proteins).\n\
            - Run batch docking via `kite_dock(complex_id, batch=true, wait_secs=60, ...)` (default to fast `pipeline=\"vina\"` unless the user specifies KITE `hop`/`cruise`/`apex` or Boltz-2 GPU `apex+` affinity). For multi-protein selectivity matrix docking (docking the same ligand set across multiple proteins, each inside its own pocket), load each receptor with `kite_load_structure`, optionally set pockets via `kite_set_box(complex_id, ...)`, and call `kite_dock(targets=[{{\"complex_id\":\"P1\",\"box_mode\":\"auto\"}}, ...], wait_secs=60)` (or `complex_ids=[\"P1\",\"P2\",...]`), then export with `kite_export(kind=\"matrix_xlsx\", matrix_id=...)` or `matrix_csv`. While `status == \"running\"`, poll `kite_job(job_id, wait_secs=60)` until `\"completed\"`.\n\
         3. Deliver visual & structured scientific deliverables automatically in chat:\n\
            - Right after single or batch docking completes, if `ui_connected` is true, focus the top hit (`kite_view(tab=\"analyze\", view_shortcut=\"pocket-focus\")`) and generate visual artifacts: `kite_export(kind=\"diagram_2d_svg\", complex_id=...)` and `kite_render(backend=\"workbench_capture\", complex_id=...)` (or `backend=\"studio_webgpu\", samples=32` when publication render is requested), plus `kite_export(kind=\"batch_csv\", batch_id=...)` for batch runs.\n\
            - Interactive ranked result charts/tables and generated figures from your tool calls are automatically rendered as inline cards below your reply — briefly highlight top-ranked ligands/poses, binding scores, RMSDs/pK, and key pocket contacts without dumping raw tool JSON.\n\
         4. Grounding & Safety Rules:\n\
            - Always inspect or mutate the live session through the provided KITE tools instead of fabricating docking affinities, RMSDs, contact counts, or metrics.\n\
            - For `kite_analyze` (`action: \"measure\"`), pass 2 atoms (`distance`) or 3 atoms (`angle`), e.g. `{{\"source\":\"receptor\",\"chain\":\"A\",\"res_seq\":25,\"atom_name\":\"OD1\"}}` and `{{\"source\":\"ligand\",\"atom_name\":\"O2\"}}`.\n\
            - `kite_surface` and `kite_superpose` compute metrics by default; pass `apply_to_view: true` or call `kite_view` to update the 3D scene.\n\
            - High-impact jobs (batch docking, Boltz-2 GPU affinity, rendering, project open) trigger a 1-click approval card; if denied/expired, handle gracefully.\n\
            - Match the user's language (Turkish or English) and keep replies clear, concise, and scientifically precise.\n\n\
         Current backend snapshot: {status_compact}\n\
         Current live window UI state: {ui_compact}{granted_section}"
    )
}

/// Returns OpenAI-compatible `tools` array (`[{ "type": "function", "function": { name, description, parameters } }]`).
pub fn openai_tools_payload() -> Value {
    let Value::Array(defs) = agent_tool_definitions() else {
        return Value::Array(Vec::new());
    };
    let out = defs
        .into_iter()
        .filter_map(|def| {
            let name = def.get("name")?.as_str()?.to_string();
            let description = def
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let parameters = def
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                }
            }))
        })
        .collect();
    Value::Array(out)
}

/// Returns Anthropic `/v1/messages` `tools` array (`[{ name, description, input_schema }]`).
pub fn anthropic_tools_payload() -> Value {
    let Value::Array(defs) = agent_tool_definitions() else {
        return Value::Array(Vec::new());
    };
    let out = defs
        .into_iter()
        .filter_map(|def| {
            let name = def.get("name")?.as_str()?.to_string();
            let description = def
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let input_schema = def
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "name": name,
                "description": description,
                "input_schema": input_schema,
            }))
        })
        .collect();
    Value::Array(out)
}

/// Returns Google Gemini `v1beta` `functionDeclarations` wrapped in `[{ "functionDeclarations": [...] }]`.
/// Sanitizes JSON Schema constructs rejected by Gemini's OpenAPI Schema subset.
pub fn gemini_tools_payload() -> Value {
    let Value::Array(defs) = agent_tool_definitions() else {
        return Value::Array(Vec::new());
    };
    let decls: Vec<Value> = defs
        .into_iter()
        .filter_map(|def| {
            let name = def.get("name")?.as_str()?.to_string();
            let description = def
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let mut decl = Map::new();
            decl.insert("name".to_string(), Value::String(name));
            decl.insert("description".to_string(), Value::String(description));
            if let Some(schema) = def.get("inputSchema") {
                let props_empty = schema
                    .get("properties")
                    .and_then(|p| p.as_object())
                    .is_some_and(|m| m.is_empty());
                if !props_empty {
                    decl.insert("parameters".to_string(), sanitize_gemini_schema(schema));
                }
            }
            Some(Value::Object(decl))
        })
        .collect();
    json!([{ "functionDeclarations": decls }])
}

fn gemini_upper_type(raw: &str) -> &'static str {
    match raw.to_ascii_lowercase().as_str() {
        "object" => "OBJECT",
        "array" => "ARRAY",
        "string" => "STRING",
        "integer" => "INTEGER",
        "number" => "NUMBER",
        "boolean" => "BOOLEAN",
        _ => "STRING",
    }
}

/// Recursively converts standard JSON Schema to Gemini `v1beta` OpenAPI Schema.
pub fn sanitize_gemini_schema(node: &Value) -> Value {
    let Some(obj) = node.as_object() else {
        return node.clone();
    };
    let mut out = Map::new();
    let mut detected_type: Option<&'static str> = None;
    let mut is_nullable = false;

    if let Some(ty) = obj.get("type") {
        match ty {
            Value::String(s) => {
                if s.eq_ignore_ascii_case("null") {
                    is_nullable = true;
                } else {
                    detected_type = Some(gemini_upper_type(s));
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if s.eq_ignore_ascii_case("null") {
                            is_nullable = true;
                        } else if detected_type.is_none() {
                            detected_type = Some(gemini_upper_type(s));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(desc) = obj.get("description").and_then(|v| v.as_str()) {
        out.insert("description".to_string(), Value::String(desc.to_string()));
    }
    if let Some(en) = obj.get("enum").and_then(|v| v.as_array()) {
        out.insert("enum".to_string(), Value::Array(en.clone()));
    }
    if is_nullable {
        out.insert("nullable".to_string(), Value::Bool(true));
    }

    if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
        if detected_type.is_none() {
            detected_type = Some("OBJECT");
        }
        let mut next_props = Map::new();
        for (k, v) in props {
            next_props.insert(k.clone(), sanitize_gemini_schema(v));
        }
        if next_props.is_empty() {
            next_props.insert(
                "_entry_hint".to_string(),
                json!({
                    "type": "STRING",
                    "description": "Optional key-value mapping entry"
                }),
            );
        }
        out.insert("properties".to_string(), Value::Object(next_props));
    } else if detected_type == Some("OBJECT") {
        // Ensure nested objects (e.g. `residue_overrides.colors`) always declare >= 1 property for Gemini.
        out.insert(
            "properties".to_string(),
            json!({
                "_entry_hint": {
                    "type": "STRING",
                    "description": "Map Chain:ResSeq keys (e.g. A:25) to #RRGGBB hex strings"
                }
            }),
        );
    }

    if let Some(items) = obj.get("items") {
        if detected_type.is_none() {
            detected_type = Some("ARRAY");
        }
        out.insert("items".to_string(), sanitize_gemini_schema(items));
    }

    if let Some(req) = obj.get("required").and_then(|v| v.as_array()) {
        out.insert("required".to_string(), Value::Array(req.clone()));
    }

    out.insert(
        "type".to_string(),
        Value::String(detected_type.unwrap_or("STRING").to_string()),
    );
    Value::Object(out)
}

#[derive(Debug, Clone, PartialEq)]
pub struct LocalCliToolCall {
    pub tool: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LocalCliAction {
    CallTools(Vec<LocalCliToolCall>),
    FinalReply(String),
}

pub fn build_local_cli_prompt(
    system_prompt: &str,
    history_lines: &str,
    tool_trace: &str,
    user_prompt: &str,
) -> String {
    let Value::Array(defs) = agent_tool_definitions() else {
        return user_prompt.to_string();
    };
    let catalog: Vec<String> = defs
        .iter()
        .filter_map(|d| {
            let name = d.get("name")?.as_str()?;
            let desc = d.get("description").and_then(|v| v.as_str()).unwrap_or("");
            Some(format!("- {name}: {desc}"))
        })
        .collect();

    format!(
        "{system_prompt}\n\n\
         Available KITE Studio Tools (invoke ONLY via JSON envelope, do NOT run shell/file edits yourself):\n{}\n\n\
         Recent conversation:\n{history_lines}\n\n\
         Tool results so far in this turn:\n{tool_trace}\n\n\
         Current user request:\n{user_prompt}\n\n\
         Respond with STRICT JSON ONLY (no markdown outside JSON, max one JSON object):\n\
         Either to invoke one or more KITE tools:\n\
         {{\"action\":\"call_tools\",\"calls\":[{{\"tool\":\"kite_view\",\"arguments\":{{\"tab\":\"analyze\"}}}}]}}\n\
         Or once ready to answer the user:\n\
         {{\"action\":\"final\",\"reply\":\"Your clear scientific response here.\"}}",
        catalog.join("\n")
    )
}

/// Parses a structured JSON envelope returned by local `claude -p` or `codex exec` in text mode.
pub fn parse_local_cli_envelope(raw: &str) -> LocalCliAction {
    let cleaned = strip_markdown_json_fence(raw.trim());
    let candidate = extract_first_json_object(cleaned).unwrap_or(cleaned);
    let Ok(val) = serde_json::from_str::<Value>(candidate) else {
        return LocalCliAction::FinalReply(raw.trim().to_string());
    };

    // Support both raw Claude `--output-format json` wrapper (`{ result: "..." }`) if ever present and direct JSON envelope.
    let obj = if let Some(inner_str) = val.get("result").and_then(|v| v.as_str()) {
        let inner_clean = strip_markdown_json_fence(inner_str.trim());
        let inner_cand = extract_first_json_object(inner_clean).unwrap_or(inner_clean);
        serde_json::from_str::<Value>(inner_cand).unwrap_or(val)
    } else {
        val
    };

    if obj
        .get("action")
        .and_then(|v| v.as_str())
        .is_some_and(|a| a.eq_ignore_ascii_case("call_tools"))
    {
        if let Some(arr) = obj.get("calls").and_then(|v| v.as_array()) {
            let calls: Vec<LocalCliToolCall> = arr
                .iter()
                .filter_map(|item| {
                    let tool = item.get("tool")?.as_str()?.trim().to_string();
                    if tool.is_empty() {
                        return None;
                    }
                    let arguments = item
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| json!({}));
                    Some(LocalCliToolCall { tool, arguments })
                })
                .collect();
            if !calls.is_empty() {
                return LocalCliAction::CallTools(calls);
            }
        }
    }

    if let Some(reply) = obj.get("reply").and_then(|v| v.as_str()) {
        return LocalCliAction::FinalReply(reply.trim().to_string());
    }
    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
        return LocalCliAction::FinalReply(text.trim().to_string());
    }
    LocalCliAction::FinalReply(raw.trim().to_string())
}

fn strip_markdown_json_fence(s: &str) -> &str {
    let trimmed = s.trim();
    if let Some(after_open) = trimmed
        .strip_prefix("```json")
        .or_else(|| trimmed.strip_prefix("```JSON"))
        .or_else(|| trimmed.strip_prefix("```"))
    {
        if let Some(before_close) = after_open.trim_start().strip_suffix("```") {
            return before_close.trim();
        }
    }
    trimmed
}

fn extract_first_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, &b) in bytes[start..].iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
                continue;
            }
            if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[start..=start + idx]);
                }
            }
            _ => {}
        }
    }
    None
}
