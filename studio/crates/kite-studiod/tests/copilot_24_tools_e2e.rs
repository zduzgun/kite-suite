#[path = "../../kite-studio-core/tests/common/mod.rs"]
mod common;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use axum::http::StatusCode;
use kite_proto::{
    DockingJobResult, KiteErrorCode, PendingApprovalSummary, UiRelayClientMsg, UiRelayServerMsg,
    WorkbenchUiState,
};
use kite_studio_core::StudioCore;
use kite_studiod::agent::policy::ToolCallerKind;
use kite_studiod::agent::{cap_reply_json, AgentBroker, MAX_AGENT_REPLY_BYTES};
use kite_studiod::copilot::prompt::{
    anthropic_tools_payload, gemini_tools_payload, openai_tools_payload,
};
use serde_json::{json, Value};

fn fixtures_dir() -> PathBuf {
    let raw = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures");
    let canon = fs::canonicalize(&raw).unwrap_or(raw);
    let s = canon.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        if rest.as_bytes().get(1) == Some(&b':') {
            return PathBuf::from(rest);
        }
    }
    canon
}

struct TempDirGuard(PathBuf);
impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "kite_24tool_{tag}_{}_{}",
            std::process::id(),
            &kite_studiod::agent::generate_csprng_token_hex()[..8]
        ));
        let _ = fs::create_dir_all(&dir);
        Self(dir)
    }
}
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const MOCK_AFFINITY_24_SOURCE: &str = r##"
use std::fs;
use std::path::{Path, PathBuf};

fn extract_str_vals(json: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let mut out = Vec::new();
    let mut rest = json;
    while let Some(pos) = rest.find(&needle) {
        rest = &rest[pos + needle.len()..];
        let Some(colon) = rest.find(':') else { break };
        let after = rest[colon + 1..].trim_start();
        if let Some(inner) = after.strip_prefix('"') {
            if let Some(end) = inner.find('"') {
                out.push(inner[..end].to_string());
                rest = &inner[end + 1..];
                continue;
            }
        }
        break;
    }
    out
}

fn make_summary_json(case_id: &str, mode: &str, hint: &str) -> String {
    let base_s = if hint.contains("ligand_beta") || case_id.contains("beta") {
        1.8150
    } else {
        1.4250
    };
    let y_hat = -(base_s * 0.9);
    format!(
        r#"{{"case_id":"{case_id}","case":"{case_id}","affinity_mode":"{mode}","poses_source_file":"poses.sdf","gpu_device":"NVIDIA GeForce RTX 4070","payload_mb":2120.5,"cold_ready_s":1.2,"vram_used_mib":2500.0,"n_poses_scored":1,"msa_source":"query_only_single_seq","n_tokens":96,"n_msa":1,"hybrid_s_rank":{base_s:.4},"hybrid_pk":{:.4},"hybrid_consensus":{{"anchor_input_rank":1,"anchor_s_rank":{base_s:.4},"anchor_p_bind":0.975,"basin_cutoff_a":2.0,"n_poses_in_basin":1,"basin_max_s_rank":{base_s:.4},"basin_mean_s_rank":{base_s:.4},"hybrid_s_rank":{base_s:.4},"hybrid_pk":{:.4},"decoy_inflation_suppressed":0.0,"distant_rescue_credit":0.0}},"poses":[{{"affinity_rank":1,"pose_rank_input":1,"ranking_score":{base_s:.4},"affinity_pred_value":{y_hat:.4},"binder_probability":0.975,"head1":{base_s:.4},"head2":{base_s:.4},"prob1":0.97,"prob2":0.98,"rmsd_to_anchor_a":0.0,"n_tokens":96,"n_msa":1,"msa_source":"query_only_single_seq","featurize_ms":8.5,"gpu_s":0.12}}]}}"#,
        6.0 - y_hat,
        6.0 - y_hat,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        std::process::exit(1);
    }
    match args[0].as_str() {
        "-V" | "--version" => println!("kite-apex-plus-aff 1.0.0-mock24"),
        "--help" | "-h" => println!("kite-apex-plus-aff --affinity rescore rescore-batch dock profiles apex+"),
        "profiles" => {
            println!("hop     Hop (fast)                                   kite3");
            println!("cruise  Cruise (balanced, default)                   qvina2 + kite_ga");
            println!("apex    Apex (max physical)                          kite3 + qvina2 + gnina + kite_ga");
            println!("apex+   Apex+ (physical physical + Boltz-2 GPU)      kite3 + qvina2 + gnina + kite_ga + kite2");
        }
        "rescore" => {
            let mut case_id = "case".to_string();
            let mut mode = "hybrid".to_string();
            let mut out_json = None::<PathBuf>;
            let mut out_csv = None::<PathBuf>;
            let mut lig_ref = None::<PathBuf>;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--case-id" => { case_id = args[i + 1].clone(); i += 2; }
                    "--affinity-mode" => { mode = args[i + 1].clone(); i += 2; }
                    "--output" => { out_json = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--output-csv" => { out_csv = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--ligand-ref" => { lig_ref = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--receptor" | "--poses" | "--top-k" | "--msa" | "--msa-cache" | "--weights" | "--seed" | "--affinity-seed" | "--ligand-resname" => { i += 2; }
                    _ => { i += 1; }
                }
            }
            let hint = lig_ref
                .and_then(|p| fs::read_to_string(p).ok())
                .unwrap_or_default();
            let summary = make_summary_json(&case_id, &mode, &hint);
            fs::write(out_json.expect("output json"), &summary).expect("write summary json");
            fs::write(out_csv.expect("output csv"), "case_id,affinity_rank,pose_rank_input,ranking_score\n").expect("write csv");
        }
        "rescore-batch" => {
            let mut mode = "hybrid".to_string();
            let mut out_jsonl = None::<PathBuf>;
            let mut manifest = None::<PathBuf>;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--affinity-mode" => { mode = args[i + 1].clone(); i += 2; }
                    "--top-k" | "--weights" | "--seed" | "--affinity-seed" | "--msa-cache" => { i += 2; }
                    "--output-jsonl" => { out_jsonl = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--ignore-hetatm" | "--no-augment" | "--auto-msa" => { i += 1; }
                    other => { manifest = Some(PathBuf::from(other)); i += 1; }
                }
            }
            let mp = manifest.expect("manifest");
            let raw = fs::read_to_string(&mp).expect("read manifest");
            let dock_dirs = extract_str_vals(&raw, "dock_dir");
            let lig_refs = extract_str_vals(&raw, "ligand_ref");
            let mut lines = Vec::new();
            for (idx, dd_str) in dock_dirs.iter().enumerate() {
                let dd = Path::new(dd_str);
                let cid = dd.file_name().and_then(|s| s.to_str()).unwrap_or("case");
                let hint = lig_refs
                    .get(idx)
                    .and_then(|p| fs::read_to_string(p).ok())
                    .unwrap_or_default();
                let summary = make_summary_json(cid, &mode, &hint);
                fs::write(dd.join("affinity_summary.json"), &summary).expect("write affinity_summary.json");
                fs::write(dd.join("affinity_results.csv"), "case_id,affinity_rank,pose_rank_input,ranking_score\n").expect("write csv");
                lines.push(summary);
            }
            if let Some(op) = out_jsonl {
                fs::write(op, lines.join("\n") + "\n").expect("write out.jsonl");
            }
        }
        _ => std::process::exit(1),
    }
}
"##;

fn compile_mock_affinity_bin(dir: &Path) -> PathBuf {
    let src = dir.join("mock_affinity_24.rs");
    let exe = if cfg!(windows) {
        dir.join("kite-apex-plus-aff.exe")
    } else {
        dir.join("kite-apex-plus-aff")
    };
    fs::write(&src, MOCK_AFFINITY_24_SOURCE).expect("write mock affinity source");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let out = Command::new(rustc)
        .arg("--edition=2021")
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("compile mock affinity binary");
    assert!(
        out.status.success(),
        "rustc failed compiling mock affinity bin: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

const LIGAND_ALPHA_SDF: &str = "\
ligand_alpha
  KITE24
V2000 test ligand alpha
  3  2  0     0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    2.8000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
$$$$
";

const LIGAND_BETA_SDF: &str = "\
ligand_beta
  KITE24
V2000 test ligand beta
  3  2  0     0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4000    0.9000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.8000    0.1000    0.0000 S   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
M  END
$$$$
";

const MINI_MD_PDB: &str = "\
MODEL        1
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.450  10.000  10.000  1.00 20.00           C
ATOM      3  C   ALA A   1      12.000  11.420  10.000  1.00 20.00           C
ATOM      4  O   ALA A   1      11.300  12.430  10.000  1.00 20.00           O
ATOM      5  N   GLY A   2      13.320  11.500  10.000  1.00 20.00           N
ATOM      6  CA  GLY A   2      14.010  12.780  10.000  1.00 20.00           C
ATOM      7  C   GLY A   2      15.510  12.600  10.000  1.00 20.00           C
ATOM      8  O   GLY A   2      16.050  11.500  10.000  1.00 20.00           O
HETATM    9  C1  LIG B 900      12.500   9.500  12.000  1.00 10.00           C
ENDMDL
MODEL        2
ATOM      1  N   ALA A   1      10.080  10.050  10.020  1.00 20.00           N
ATOM      2  CA  ALA A   1      11.520  10.040  10.010  1.00 20.00           C
ATOM      3  C   ALA A   1      12.060  11.450  10.030  1.00 20.00           C
ATOM      4  O   ALA A   1      11.340  12.460  10.040  1.00 20.00           O
ATOM      5  N   GLY A   2      13.360  11.530  10.020  1.00 20.00           N
ATOM      6  CA  GLY A   2      14.070  12.810  10.050  1.00 20.00           C
ATOM      7  C   GLY A   2      15.560  12.640  10.020  1.00 20.00           C
ATOM      8  O   GLY A   2      16.100  11.520  10.010  1.00 20.00           O
HETATM    9  C1  LIG B 900      12.650   9.650  12.100  1.00 10.00           C
ENDMDL
";

async fn call_copilot_tool(
    agent: &AgentBroker,
    exercised: &mut BTreeSet<String>,
    tool: &str,
    args: Value,
) -> Value {
    exercised.insert(tool.to_string());
    let first = agent
        .execute_tool_with_caller(ToolCallerKind::InAppCopilot, tool, args.clone())
        .await;
    let raw = match first {
        Ok(v) => v,
        Err((StatusCode::CONFLICT, err)) if err.code == KiteErrorCode::ApprovalRequired => {
            let summary: PendingApprovalSummary = serde_json::from_str(
                err.detail
                    .as_deref()
                    .expect("PendingApprovalSummary in err.detail"),
            )
            .expect("parse PendingApprovalSummary");
            agent
                .resolve_approval_from_ui(&summary.approval_id, true)
                .expect("approve pending action from trusted UI");
            let mut approved_args = match args {
                Value::Object(m) => m,
                _ => serde_json::Map::new(),
            };
            approved_args.insert("_approval_id".to_string(), Value::String(summary.approval_id));
            agent
                .execute_tool_with_caller(
                    ToolCallerKind::InAppCopilot,
                    tool,
                    Value::Object(approved_args),
                )
                .await
                .unwrap_or_else(|(st, e)| panic!("approved {tool} failed ({st}): {e:?}"))
        }
        Err((st, e)) => panic!("tool {tool} failed unexpectedly ({st}): {e:?}"),
    };
    let capped = cap_reply_json(raw, MAX_AGENT_REPLY_BYTES);
    let wire_len = serde_json::to_vec(&capped).expect("serialize capped reply").len();
    assert!(
        wire_len <= MAX_AGENT_REPLY_BYTES,
        "tool {tool} exceeded MAX_AGENT_REPLY_BYTES ({wire_len} > {MAX_AGENT_REPLY_BYTES})"
    );
    capped
}

#[tokio::test]
async fn copilot_full_24_tool_end_to_end_audit() {
    let tmp = TempDirGuard::new("suite");
    let art_dir = tmp.0.join("artifacts");
    let _ = fs::create_dir_all(&art_dir);

    let mock_kite = common::get_or_compile_mock_kite();
    let mock_aff = compile_mock_affinity_bin(&tmp.0);
    std::env::set_var("KITE_BIN_PATH", &mock_kite);
    std::env::set_var("KITE_AFFINITY_BIN_PATH", &mock_aff);

    // 1. Validate OpenAI, Anthropic, and Gemini schemas for all 24 tools
    let openai_tools = openai_tools_payload();
    let anth_tools = anthropic_tools_payload();
    let gem_tools = gemini_tools_payload();

    let oa_arr = openai_tools.as_array().expect("openai tools array");
    let ant_arr = anth_tools.as_array().expect("anthropic tools array");
    let gem_decls = gem_tools[0]["functionDeclarations"]
        .as_array()
        .expect("gemini functionDeclarations");
    assert_eq!(oa_arr.len(), 24);
    assert_eq!(ant_arr.len(), 24);
    assert_eq!(gem_decls.len(), 24);

    let analyze_ant = ant_arr
        .iter()
        .find(|t| t["name"].as_str() == Some("kite_analyze"))
        .expect("kite_analyze schema in anthropic payload");
    let analyze_props = &analyze_ant["input_schema"]["properties"]["atoms"]["items"]["properties"];
    for field in [
        "source",
        "chain",
        "res_seq",
        "res_name",
        "atom_name",
        "residue",
        "atom_index",
        "coords_override",
    ] {
        assert!(
            analyze_props.get(field).is_some(),
            "kite_analyze atom schema missing '{field}'"
        );
    }

    // Check Gemini sanitized declarations carry no forbidden JSON Schema keywords or empty OBJECT properties
    let gem_str = serde_json::to_string(&gem_tools).unwrap();
    assert!(!gem_str.contains("additionalProperties"));
    assert!(!gem_str.contains("minimum"));

    // 2. Enroll mock in-process Tauri UI window (`direct_window`)
    let core = Arc::new(StudioCore::new(fixtures_dir()));
    let agent = Arc::new(AgentBroker::new(core));
    let _session = agent.enable(
        "http://127.0.0.1:0",
        "live-desktop",
        Some(art_dir.clone()),
        std::slice::from_ref(&tmp.0),
    );

    let initial_ui = WorkbenchUiState {
        window_id: "main".to_string(),
        ui_revision: 1,
        active_tab: "docking".to_string(),
        active_complex: Some("2HYY".to_string()),
        ..Default::default()
    };
    let (epoch, mut cmd_rx) = agent
        .ui_relay
        .enroll_direct_window("main", initial_ui)
        .await;

    let seen_ui_actions: Arc<Mutex<Vec<(String, Value)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_ui_actions);
    let agent_relay = Arc::clone(&agent);
    let responder = tokio::spawn(async move {
        let mut rev = 1u64;
        while let Some(msg) = cmd_rx.recv().await {
            let UiRelayServerMsg::Command {
                request_id,
                action,
                payload,
            } = msg
            else {
                continue;
            };
            seen_clone
                .lock()
                .unwrap()
                .push((action.clone(), payload.clone()));
            if request_id.starts_with("notify_") {
                continue;
            }
            let ack = match action.as_str() {
                "apply_view" => {
                    rev += 1;
                    let synced_run: Option<DockingJobResult> = payload
                        .get("docking_result")
                        .and_then(|v| serde_json::from_value(v.clone()).ok());
                    if payload.get("run_id").is_some() {
                        assert!(
                            synced_run.is_some(),
                            "kite_view with run_id must embed docking_result for UI sync"
                        );
                    }
                    let state = WorkbenchUiState {
                        window_id: "main".to_string(),
                        ui_revision: rev,
                        active_tab: payload
                            .get("tab")
                            .and_then(|v| v.as_str())
                            .unwrap_or("analyze")
                            .to_string(),
                        active_complex: payload
                            .get("complex_id")
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                            .or_else(|| Some("2HYY".to_string())),
                        active_run_id: payload
                            .get("run_id")
                            .and_then(|v| v.as_u64())
                            .map(|n| n as u32),
                        selected_pose_id: payload
                            .get("pose_id")
                            .and_then(|v| v.as_u64())
                            .map(|n| n as u32),
                        analyze_ligand_target: payload
                            .get("analyze_ligand_target")
                            .and_then(|v| v.as_str())
                            .map(str::to_string),
                        crystal_overlay_visible: payload
                            .get("crystal_overlay_visible")
                            .and_then(|v| v.as_bool()),
                        selected_residues: payload
                            .get("selected_residues")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|x| x.as_str().map(str::to_string))
                                    .collect()
                            })
                            .unwrap_or_default(),
                        ..Default::default()
                    };
                    UiRelayClientMsg::Ack {
                        request_id,
                        ok: true,
                        ui_revision: rev,
                        data: Some(json!({ "active_tab": state.active_tab })),
                        error: None,
                        state: Some(Box::new(state)),
                    }
                }
                "export_diagram_2d_svg" => {
                    assert!(
                        payload.get("diagram_report").is_some_and(|v| v.is_object()),
                        "diagram_2d_svg must receive precomputed diagram_report from Rust"
                    );
                    UiRelayClientMsg::Ack {
                        request_id,
                        ok: true,
                        ui_revision: rev,
                        data: Some(json!({
                            "svg": "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"480\"><text x=\"10\" y=\"24\">KITE 2D</text></svg>"
                        })),
                        error: None,
                        state: None,
                    }
                }
                "render_figure" => UiRelayClientMsg::Ack {
                    request_id,
                    ok: true,
                    ui_revision: rev,
                    data: Some(json!({
                        "png_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
                        "width": 1440,
                        "height": 1080,
                    })),
                    error: None,
                    state: None,
                },
                _ => UiRelayClientMsg::Ack {
                    request_id,
                    ok: true,
                    ui_revision: rev,
                    data: Some(json!({})),
                    error: None,
                    state: None,
                },
            };
            agent_relay
                .ui_relay
                .handle_direct_client_msg(&agent_relay, "main", epoch, ack)
                .await;
        }
    });

    let mut exercised = BTreeSet::new();

    // Tool 1 & 2: kite_status, kite_ui_state
    let st = call_copilot_tool(&agent, &mut exercised, "kite_status", json!({})).await;
    assert_eq!(st["ui_connected"], true);
    let ui_st = call_copilot_tool(&agent, &mut exercised, "kite_ui_state", json!({})).await;
    assert_eq!(ui_st["ui_connected"], true);

    // Tool 3: kite_load_structure (fixture_id, complex_id alias, path with .cif)
    let load_2hyy = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_load_structure",
        json!({ "fixture_id": "2HYY" }),
    )
    .await;
    assert_eq!(load_2hyy["complex_id"], "2HYY");

    let load_3htb = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_load_structure",
        json!({ "complex_id": "3HTB", "select_in_ui": false }),
    )
    .await;
    assert_eq!(load_3htb["complex_id"], "3HTB");

    let cif_path = fixtures_dir().join("samples").join("mini_metallo.cif");
    let load_met = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_load_structure",
        json!({ "path": cif_path.to_string_lossy(), "id": "METALLO_TEST", "select_in_ui": false }),
    )
    .await;
    assert_eq!(load_met["complex_id"], "METALLO_TEST");

    // Tool 4: kite_add_ligands (paths + inline alpha/beta for batch + benchmark validation)
    let add_res = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_add_ligands",
        json!({
            "clear_existing": true,
            "files": [
                { "filename": "ligand_alpha.sdf", "content": LIGAND_ALPHA_SDF },
                { "filename": "ligand_beta.sdf", "content": LIGAND_BETA_SDF }
            ]
        }),
    )
    .await;
    assert_eq!(add_res["added_count"], 2);
    let first_lig_id = add_res["ligands"][0]["ligand_id"]
        .as_str()
        .unwrap()
        .to_string();
    let second_lig_id = add_res["ligands"][1]["ligand_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Tool 5: kite_inspect_prep
    let prep = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_inspect_prep",
        json!({ "complex_id": "2HYY", "water_retention": "retain_bridging" }),
    )
    .await;
    assert!(prep["protein_atoms"].as_u64().unwrap_or(0) > 100);

    // Tool 6: kite_set_box (auto, blind, and manual nested grid_box)
    let box_auto = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_set_box",
        json!({ "complex_id": "2HYY", "mode": "auto", "padding_angstrom": 4.0 }),
    )
    .await;
    assert!(box_auto["grid_box"]["center"].as_array().unwrap().len() == 3);

    // Tool 7 & 8: kite_dock (single with partial grid_box + batch) and kite_job
    let dock_single = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_dock",
        json!({
            "complex_id": "2HYY",
            "pipeline": "dock",
            "profile": "cruise",
            "grid_box": { "padding_angstrom": 4.5 },
            "num_modes": 3,
            "wait_secs": 20
        }),
    )
    .await;
    let mut single_job_res = dock_single.clone();
    let single_job_id = single_job_res["job_id"].as_str().unwrap().to_string();
    if single_job_res["status"].as_str() != Some("completed") {
        single_job_res = call_copilot_tool(
            &agent,
            &mut exercised,
            "kite_job",
            json!({ "job_id": single_job_id, "wait_secs": 25 }),
        )
        .await;
    } else {
        // Still exercise kite_job explicitly on completed job!
        let polled = call_copilot_tool(
            &agent,
            &mut exercised,
            "kite_job",
            json!({ "job_id": single_job_id, "wait_secs": 0 }),
        )
        .await;
        assert_eq!(polled["status"], "completed");
    }
    assert_eq!(single_job_res["status"], "completed", "single dock failed: {single_job_res}");
    let run_id = single_job_res["run_id"].as_u64().expect("run_id") as u32;

    let dock_batch = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_dock",
        json!({
            "complex_id": "2HYY",
            "batch": true,
            "ligand_ids": [first_lig_id, second_lig_id],
            "pipeline": "dock",
            "profile": "cruise",
            "num_modes": 2,
            "wait_secs": 25
        }),
    )
    .await;
    let mut batch_job_res = dock_batch.clone();
    let batch_job_id = batch_job_res["job_id"].as_str().unwrap().to_string();
    while batch_job_res["status"].as_str() == Some("running") {
        batch_job_res = call_copilot_tool(
            &agent,
            &mut exercised,
            "kite_job",
            json!({ "job_id": batch_job_id, "wait_secs": 20 }),
        )
        .await;
    }
    assert_eq!(batch_job_res["status"], "completed", "batch dock failed: {batch_job_res}");
    let batch_id = batch_job_res["batch_id"]
        .as_str()
        .expect("batch_id")
        .to_string();

    // Tool 9: kite_poses
    let poses = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_poses",
        json!({ "run_id": run_id, "limit": 5 }),
    )
    .await;
    assert!(poses["total"].as_u64().unwrap_or(0) >= 1);

    // Tool 10: kite_compare_poses
    let cmp = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_compare_poses",
        json!({
            "complex_id": "2HYY",
            "run_id": run_id,
            "candidates": [
                { "is_crystal": true, "label": "Crystal" },
                { "pose_id": 1, "label": "Pose 1" }
            ]
        }),
    )
    .await;
    assert_eq!(cmp["cutoff_schema"], "kite-ifp-v2");

    // Tool 11: kite_interactions
    let inter = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_interactions",
        json!({ "complex_id": "2HYY", "run_id": run_id, "pose_id": 1 }),
    )
    .await;
    let rows = inter["interactions"].as_array().expect("interactions array");
    assert!(!rows.is_empty());
    assert!(rows[0].get("chain").is_some());
    assert!(rows[0].get("res_seq").is_some());
    assert!(rows[0].get("res_name").is_some());

    // Tool 12: kite_analyze (sequence + ALL measure cases including exact screenshot failure)
    let seq = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_analyze",
        json!({ "action": "sequence", "complex_id": "2HYY", "chain": "A", "limit": 20 }),
    )
    .await;
    let lig_atoms = seq["ligand_atoms"]
        .as_array()
        .expect("sequence returns ligand_atoms");
    assert!(!lig_atoms.is_empty());
    let first_lig_atom = lig_atoms[0].as_str().unwrap().to_string();

    // Exact screenshot regression: receptor-receptor WITHOUT 'source'
    let meas_rec = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_analyze",
        json!({
            "action": "measure",
            "complex_id": "2HYY",
            "measure_kind": "distance",
            "atoms": [
                { "chain": "A", "res_seq": 318, "atom_name": "N" },
                { "chain": "A", "res_seq": 381, "atom_name": "OD1" }
            ]
        }),
    )
    .await;
    assert_eq!(meas_rec["unit"], "Å");
    assert!(meas_rec["value"].as_f64().unwrap() > 0.1);

    // Receptor + explicit ligand without chain/res_seq
    let meas_lig = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_analyze",
        json!({
            "action": "measure",
            "complex_id": "2HYY",
            "atoms": [
                { "chain": "A", "res_seq": 381, "atom_name": "OD1" },
                { "source": "ligand", "atom_name": first_lig_atom }
            ]
        }),
    )
    .await;
    assert_eq!(meas_lig["atoms"][1]["source"], "ligand");

    // Receptor + ligand WITHOUT 'source' on either + 'residue' shorthand + 'kind' alias
    let meas_auto = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_analyze",
        json!({
            "action": "measure",
            "complex_id": "2HYY",
            "kind": "distance",
            "atoms": [
                { "residue": "ASP A:381", "atom_name": "OD1" },
                { "atom_name": first_lig_atom }
            ]
        }),
    )
    .await;
    assert_eq!(meas_auto["atoms"][0]["source"], "receptor");
    assert_eq!(meas_auto["atoms"][1]["source"], "ligand");

    // 3-atom angle measurement
    let meas_ang = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_analyze",
        json!({
            "action": "measure",
            "complex_id": "2HYY",
            "measure_kind": "angle",
            "atoms": [
                { "source": "receptor", "chain": "A", "res_seq": 381, "atom_name": "OD1" },
                { "source": "receptor", "chain": "A", "res_seq": 381, "atom_name": "CG" },
                { "source": "receptor", "chain": "A", "res_seq": 381, "atom_name": "OD2" }
            ]
        }),
    )
    .await;
    assert_eq!(meas_ang["unit"], "°");

    // Actionable error checks on invalid atom name & homodimer omitted chain
    let err_bad_atom = agent
        .execute_tool_with_caller(
            ToolCallerKind::InAppCopilot,
            "kite_analyze",
            json!({
                "action": "measure",
                "complex_id": "2HYY",
                "atoms": [
                    { "chain": "A", "res_seq": 381, "atom_name": "OD9" },
                    { "chain": "A", "res_seq": 318, "atom_name": "N" }
                ]
            }),
        )
        .await
        .expect_err("invalid atom must return error");
    assert!(
        err_bad_atom.1.message.contains("available atoms on ASP A:381"),
        "expected available atoms hint, got: {}",
        err_bad_atom.1.message
    );

    // Load tiny synthetic homodimer to verify omitted-chain ambiguity check cleanly
    let dimer_pdb = "\
ATOM      1  CA  ASP A  40      10.000  10.000  10.000  1.00 12.00           C  \n\
ATOM      2  OD1 ASP A  40      11.000  10.000  10.000  1.00 12.00           O  \n\
ATOM      3  CA  ASP B  40      15.000  10.000  10.000  1.00 12.00           C  \n\
ATOM      4  OD1 ASP B  40      14.000  10.000  10.000  1.00 12.00           O  \n\
END\n";
    call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_load_structure",
        json!({ "filename": "synth_dimer.pdb", "content": dimer_pdb, "id": "SYNTH_DIMER", "select_in_ui": false }),
    )
    .await;
    let err_ambig = agent
        .execute_tool_with_caller(
            ToolCallerKind::InAppCopilot,
            "kite_analyze",
            json!({
                "action": "measure",
                "complex_id": "SYNTH_DIMER",
                "atoms": [
                    { "res_seq": 40, "atom_name": "OD1" },
                    { "chain": "B", "res_seq": 40, "atom_name": "OD1" }
                ]
            }),
        )
        .await
        .expect_err("omitted chain in homodimer must return ambiguity error");
    assert!(
        err_ambig.1.message.contains("ambiguous receptor atom"),
        "expected ambiguity message, got: {}",
        err_ambig.1.message
    );

    // Tool 13: kite_superpose
    let sup = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_superpose",
        json!({ "reference_id": "2HYY", "mobile_id": "3HTB", "apply_to_view": true }),
    )
    .await;
    assert!(sup["aligned_residues"].as_u64().unwrap_or(0) > 10);

    // Tool 14: kite_surface (receptor + ligand with run_id)
    let surf_rec = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_surface",
        json!({ "complex_id": "2HYY", "mode": "ses", "resolution": 0.6, "smooth_passes": 1, "apply_to_view": true }),
    )
    .await;
    assert!(surf_rec["total_sasa_angstrom2"].as_f64().unwrap_or(0.0) > 0.0);

    let surf_lig = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_surface",
        json!({ "complex_id": "2HYY", "scope": "ligand", "mode": "vdw", "resolution": 0.4, "run_id": run_id, "apply_to_view": true }),
    )
    .await;
    assert!(surf_lig["vertex_count"].as_u64().unwrap_or(0) > 0);

    // Tool 15: kite_rescore (fixed-pose Boltz-2 GPU Affinity on run_id)
    let mut rescore_res = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_rescore",
        json!({ "complex_id": "2HYY", "run_id": run_id, "wait_secs": 20 }),
    )
    .await;
    if rescore_res["status"].as_str() == Some("running") {
        let jid = rescore_res["job_id"].as_str().unwrap().to_string();
        rescore_res = call_copilot_tool(
            &agent,
            &mut exercised,
            "kite_job",
            json!({ "job_id": jid, "wait_secs": 20 }),
        )
        .await;
    }
    assert_eq!(rescore_res["status"], "completed", "rescore failed: {rescore_res}");

    // Tool 16: kite_batch_rescore (Stage B over completed batch_id)
    let mut b_rescore = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_batch_rescore",
        json!({ "batch_id": batch_id, "top_n_ligands": 2, "wait_secs": 20 }),
    )
    .await;
    if b_rescore["status"].as_str() == Some("running") {
        let jid = b_rescore["job_id"].as_str().unwrap().to_string();
        b_rescore = call_copilot_tool(
            &agent,
            &mut exercised,
            "kite_job",
            json!({ "job_id": jid, "wait_secs": 20 }),
        )
        .await;
    }
    assert_eq!(b_rescore["status"], "completed", "batch_rescore failed: {b_rescore}");

    // Tool 17: kite_affinity (doctor + benchmark validate on batch_id)
    let aff_doc = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_affinity",
        json!({ "action": "doctor" }),
    )
    .await;
    assert_eq!(aff_doc["cnn_smoke_passed"], true);

    let aff_val = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_affinity",
        json!({
            "action": "validate",
            "batch_id": batch_id,
            "experimental_csv": "compound_id,pK\nligand_alpha,6.9\nligand_beta,7.8\n"
        }),
    )
    .await;
    assert_eq!(aff_val["matched_count"], 2);

    // Tool 18: kite_md (open, analyze, seek, snapshot, export timeseries, close)
    let md_path = tmp.0.join("mini_md.pdb");
    fs::write(&md_path, MINI_MD_PDB).expect("write mini md pdb");
    let md_open = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_md",
        json!({ "action": "open", "topology_path": md_path.to_string_lossy() }),
    )
    .await;
    let md_session_id = md_open["session_id"].as_str().unwrap().to_string();
    let md_analyze = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_md",
        json!({ "action": "analyze", "session_id": md_session_id, "wait_secs": 20 }),
    )
    .await;
    assert_eq!(md_analyze["status"], "completed");
    call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_md",
        json!({ "action": "seek", "session_id": md_session_id, "frame_index": 1 }),
    )
    .await;
    let md_snap = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_md",
        json!({ "action": "snapshot", "session_id": md_session_id, "frame_index": 1 }),
    )
    .await;
    assert!(md_snap["complex_id"].as_str().is_some());

    // Tool 19: kite_view (run_id + pose_id + view_shortcut + selected_residues + residue_overrides + crystal_overlay_visible + analyze_ligand_target)
    let view_res = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_view",
        json!({
            "tab": "analyze",
            "complex_id": "2HYY",
            "run_id": run_id,
            "pose_id": 1,
            "view_shortcut": "pocket-focus",
            "selected_residues": ["A:MET318", "A:THR315"],
            "residue_overrides": { "sticks": ["A:MET318"], "colors": { "A:MET318": "#ef4444" } },
            "crystal_overlay_visible": true,
            "analyze_ligand_target": "pose",
            "side_view": true
        }),
    )
    .await;
    assert_eq!(view_res["applied"], true);

    // Tool 20: kite_render
    let ren = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_render",
        json!({ "complex_id": "2HYY", "backend": "studio_webgpu", "name": "audit_shot" }),
    )
    .await;
    assert_eq!(ren["status"], "completed");

    // Tool 21: kite_export (including diagram_2d_svg, diagram_2d_json, poses_sdf, batch_csv, box_json, config_txt, md_timeseries_csv, recipe_jsonl)
    for exp_args in [
        json!({ "kind": "diagram_2d_json", "complex_id": "2HYY", "run_id": run_id, "pose_id": 1 }),
        json!({ "kind": "diagram_2d_svg", "complex_id": "2HYY", "run_id": run_id, "pose_id": 1, "theme": "publication" }),
        json!({ "kind": "poses_sdf", "run_id": run_id }),
        json!({ "kind": "batch_csv", "batch_id": batch_id }),
        json!({ "kind": "box_json", "complex_id": "2HYY" }),
        json!({ "kind": "config_txt", "complex_id": "2HYY" }),
        json!({ "kind": "md_timeseries_csv", "session_id": md_session_id }),
        json!({ "kind": "recipe_jsonl" }),
    ] {
        let exp = call_copilot_tool(&agent, &mut exercised, "kite_export", exp_args).await;
        let art_path = PathBuf::from(exp["artifact"]["path"].as_str().unwrap());
        assert!(art_path.is_file(), "exported artifact must exist: {}", art_path.display());
    }

    call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_md",
        json!({ "action": "close", "session_id": md_session_id }),
    )
    .await;

    // Tools 22, 23, 24: kite_project_save -> kite_project_inspect -> kite_project_load
    let saved = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_project_save",
        json!({ "title": "Full 24-Tool Audit" }),
    )
    .await;
    let proj_path = saved["artifact"]["path"].as_str().unwrap().to_string();

    let inspected = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_project_inspect",
        json!({ "path": proj_path }),
    )
    .await;
    assert_eq!(inspected["integrity"]["verified"], true);

    let loaded = call_copilot_tool(
        &agent,
        &mut exercised,
        "kite_project_load",
        json!({ "path": proj_path }),
    )
    .await;
    assert_eq!(loaded["loaded"], true);

    // Every single one of the 24 tools in the canonical catalog must be exercised!
    assert_eq!(
        exercised.len(),
        24,
        "expected all 24 tools exercised, got {:?}",
        exercised
    );

    // Confirm UI notifications reached direct_window
    {
        let actions = seen_ui_actions.lock().unwrap();
        for required_action in [
            "apply_view",
            "render_figure",
            "export_diagram_2d_svg",
            "sync_complex",
            "sync_ligands",
            "sync_grid_box",
            "sync_measurement",
            "apply_superpose",
            "sync_surface",
            "sync_docking_result",
            "sync_md_session",
            "seek_md_frame",
            "sync_affinity_validation",
            "pending_approval",
        ] {
            assert!(
                actions.iter().any(|(a, _)| a == required_action),
                "missing live UI action '{required_action}'"
            );
        }
    }

    agent
        .ui_relay
        .disconnect_direct_window("main", Some(epoch))
        .await;
    drop(agent);
    let _ = responder.await;
}
