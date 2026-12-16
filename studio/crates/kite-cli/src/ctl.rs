//! Ergonomic command-line controller (`kite-cli ctl ...`) over the scoped AI Agent Broker.

use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::Command;

use kite_proto::AgentSessionRecord;
use kite_studiod::agent::{
    agent_tool_definitions, headless_session_file_path, live_session_file_path,
};
use serde_json::{json, Value};

use crate::client::{
    call_with_optional_upload, connect_or_spawn, probe_session_file, read_session_file,
    ClientOptions, SessionPreference,
};

pub fn print_ctl_usage() {
    eprintln!(
        "Usage: kite-cli ctl [global-flags] <command> [args...]\n\
         \n\
         Global flags:\n  \
           --session <auto|live|headless>   Session routing preference (default: auto)\n  \
           --allow-root <dir>               Permit reading local files under <dir> (repeatable)\n  \
           --fixtures <dir>                 Fixtures root when starting daemon-headless\n  \
           --artifact-dir <dir>             Managed output artifact directory override\n  \
           --upload                         Upload local file contents instead of sending path\n\
         \n\
         Commands:\n  \
           daemon status | start | stop\n  \
           tools\n  \
           call <tool_name> [--json <json> | --stdin]\n  \
           status | ui-state\n  \
           load (<fixture_id> | --fixture <id> | --path <file>) [--id <id>] [--no-select]\n  \
           add-ligands <file>...\n  \
           prep <complex_id> [--water ...] [--metal ...] [--cofactor ...]\n  \
           box <complex_id> [--mode auto|blind|manual] [--padding <A>] [--center x,y,z] [--size x,y,z]\n  \
           dock <complex_id> [--ligand <id>] [--ligands a,b] [--batch] [--pipeline ...] [--scoring ...]\n       \
                [--profile ...] [--affinity] [--affinity-mode ...] [--affinity-top-k N|all] [--weights PATH] [--msa-mode ...] [--msa PATH] [--msa-cache DIR]\n       \
                [--exhaustiveness N] [--num-modes N] [--seed N] [--parallel-jobs N] [--wait N] [--key K]\n  \
           rescore <complex_id> [--run-id N] [--ligand <id>] [--poses <file>] [--affinity-mode ...]\n       \
                [--affinity-top-k N|all] [--weights PATH] [--msa-mode ...] [--msa PATH] [--msa-cache DIR] [--ignore-hetatm] [--no-augment] [--wait N]\n  \
           batch-rescore <batch_id> [--top-n N] [--affinity-mode ...] [--affinity-top-k N|all]\n       \
                [--weights PATH] [--msa-mode ...] [--msa PATH] [--msa-cache DIR] [--ignore-hetatm] [--no-augment] [--wait N]\n  \
           affinity <validate|score-batch|apex-support|run-docker|doctor> [...]\n  \
           job <job_id> [--wait N] [--cancel] [--offset N] [--limit N]\n  \
           poses <run_id> [--offset N] [--limit N]\n  \
           compare-poses <complex_id> [--run-id N] [--ligand <id>] [--pose-ids a,b]\n  \
           interactions <complex_id> [--run-id N] [--pose-id N] [--offset N] [--limit N]\n  \
           analyze <complex_id> [--mode sequence|measure] [--chain C] [--measure-kind distance|angle] [--atoms-json <json>]\n  \
           superpose <ref_id> <mob_id> [--mode ca_sequence|backbone|pocket_5a] [--no-prune] [--apply]\n  \
           surface <complex_id> [--mode ses|sas|vdw] [--resolution F] [--probe F] [--smooth N] [--carve none|preset] [--apply]\n  \
           md <open|analyze|seek|snapshot|close> [...]\n  \
           view [--tab ...] [--complex <id>] [--run-id N] [--pose-id N] [--preset ...] [--focus-ligand] [--select-residues <specs>] [--hide-residues <specs>] [--show-sticks <specs>] [--hide-sticks <specs>] [--color-residues <specs=#HEX>] [--show-all-residues] [--residue-overrides-json <json>] [--projection perspective|orthographic] [--fov F] [--ortho-scale F] [--slab on|off] [--slab-near F] [--slab-far F] [--lock-slab on|off] [--fog on|off] [--fog-front F] [--fog-back F] [--fog-clear-width F] [--focus-offset F] [--dof on|off] [--fstop F] [--slice-mode ...] [--slice-offset F] [--slice-thickness F] [--slice-invert on|off] [--slice-atoms on|off] [--auto-pocket-slab] [--side-view on|off]\n  \
           render [--backend ...] [--preset ...] [--width N] [--height N] [--samples N] [--name S]\n  \
           export <kind> [--complex <id>] [--run-id N] [--batch-id ID] [--session-id ID] [--name S] [--theme T]\n  \
           project save [--title T] [--notes N] [--md-policy auto|embed|external] [--name STEM]\n  \
           project inspect|load <file.kiteproj>"
    );
}

pub async fn run_ctl(raw_args: &[String]) -> Result<(), String> {
    let mut opts = ClientOptions::default();
    let mut force_upload = false;
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0usize;
    while i < raw_args.len() {
        let a = raw_args[i].as_str();
        match a {
            "--help" | "-h" if positional.is_empty() => {
                print_ctl_usage();
                return Ok(());
            }
            "--session" => {
                i += 1;
                let v = raw_args
                    .get(i)
                    .ok_or_else(|| "--session requires auto|live|headless".to_string())?;
                opts.session_pref = SessionPreference::from_str_opt(Some(v))?;
            }
            _ if a.starts_with("--session=") => {
                let v = &a["--session=".len()..];
                opts.session_pref = SessionPreference::from_str_opt(Some(v))?;
            }
            "--allow-root" => {
                i += 1;
                let dir = raw_args
                    .get(i)
                    .ok_or_else(|| "--allow-root requires a directory path".to_string())?;
                add_root(&mut opts.allow_roots, dir)?;
            }
            "--fixtures" => {
                i += 1;
                let dir = raw_args
                    .get(i)
                    .ok_or_else(|| "--fixtures requires a directory path".to_string())?;
                opts.fixtures_dir = Some(PathBuf::from(dir));
            }
            "--artifact-dir" => {
                i += 1;
                let dir = raw_args
                    .get(i)
                    .ok_or_else(|| "--artifact-dir requires a directory path".to_string())?;
                opts.artifact_dir = Some(PathBuf::from(dir));
            }
            "--upload" => {
                force_upload = true;
            }
            _ => positional.push(raw_args[i].clone()),
        }
        i += 1;
    }

    if positional.is_empty() {
        print_ctl_usage();
        return Err("missing ctl command".to_string());
    }

    let verb = positional[0].as_str();
    let rest = &positional[1..];

    match verb {
        "daemon" => return cmd_daemon(rest, &opts).await,
        "tools" => {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({ "tools": agent_tool_definitions() }))
                    .unwrap_or_else(|_| "{}".to_string())
            );
            return Ok(());
        }
        _ => {}
    }

    let (tool_name, arguments) = match verb {
        "call" => parse_raw_call(rest)?,
        "status" => ("kite_status", json!({})),
        "ui-state" => ("kite_ui_state", json!({})),
        "load" => ("kite_load_structure", parse_load_args(rest)?),
        "add-ligands" => ("kite_add_ligands", parse_add_ligands_args(rest)?),
        "prep" => ("kite_inspect_prep", parse_prep_args(rest)?),
        "box" => ("kite_set_box", parse_box_args(rest)?),
        "dock" => ("kite_dock", parse_dock_args(rest)?),
        "rescore" => ("kite_rescore", parse_rescore_args(rest)?),
        "batch-rescore" => ("kite_batch_rescore", parse_batch_rescore_args(rest)?),
        "affinity" => ("kite_affinity", parse_affinity_args(rest)?),
        "job" => ("kite_job", parse_job_args(rest)?),
        "poses" => ("kite_poses", parse_poses_args(rest)?),
        "compare-poses" => ("kite_compare_poses", parse_compare_poses_args(rest)?),
        "interactions" => ("kite_interactions", parse_interactions_args(rest)?),
        "analyze" => ("kite_analyze", parse_analyze_args(rest)?),
        "superpose" => ("kite_superpose", parse_superpose_args(rest)?),
        "surface" => ("kite_surface", parse_surface_args(rest)?),
        "md" => ("kite_md", parse_md_args(rest)?),
        "view" => ("kite_view", parse_view_args(rest)?),
        "render" => ("kite_render", parse_render_args(rest)?),
        "export" => ("kite_export", parse_export_args(rest)?),
        "project" => parse_project_args(rest)?,
        other => return Err(format!("unknown ctl command '{other}' (run `kite-cli ctl --help`)")),
    };

    let conn = connect_or_spawn(&opts).await?;
    let (status, val) =
        call_with_optional_upload(&conn, tool_name, arguments, &opts.allow_roots, force_upload)
            .await?;

    println!(
        "{}",
        serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string())
    );

    if status >= 400 || val.get("error").is_some() {
        return Err(format!("tool '{tool_name}' failed (HTTP {status})"));
    }
    Ok(())
}

fn add_root(roots: &mut Vec<PathBuf>, raw: &str) -> Result<(), String> {
    let p = PathBuf::from(raw);
    let canon = fs::canonicalize(&p)
        .map_err(|e| format!("cannot canonicalize --allow-root '{}': {e}", p.display()))?;
    if !roots.contains(&canon) {
        roots.push(canon);
    }
    Ok(())
}

async fn cmd_daemon(args: &[String], opts: &ClientOptions) -> Result<(), String> {
    let action = args
        .first()
        .map(|s| s.as_str())
        .ok_or_else(|| "usage: kite-cli ctl daemon <status|start|stop>".to_string())?;
    let live_path = live_session_file_path();
    let headless_path = headless_session_file_path();

    match action {
        "status" => {
            let live_conn = probe_session_file(&live_path).await;
            let headless_conn = probe_session_file(&headless_path).await;
            let live_json = match live_conn {
                Some(c) => json!({
                    "active": true,
                    "pid": c.record.pid,
                    "mode": c.record.mode,
                    "base_url": c.record.base_url,
                    "artifact_dir": c.record.artifact_dir,
                    "ping": c.ping().await.ok(),
                }),
                None => json!({ "active": false }),
            };
            let headless_json = match headless_conn {
                Some(c) => json!({
                    "active": true,
                    "pid": c.record.pid,
                    "mode": c.record.mode,
                    "base_url": c.record.base_url,
                    "artifact_dir": c.record.artifact_dir,
                    "ping": c.ping().await.ok(),
                }),
                None => json!({ "active": false }),
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "live": live_json,
                    "headless": headless_json,
                }))
                .unwrap_or_default()
            );
            Ok(())
        }
        "start" => {
            let mut headless_opts = opts.clone();
            headless_opts.session_pref = SessionPreference::Headless;
            let conn = connect_or_spawn(&headless_opts).await?;
            let ping = conn.ping().await.ok();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "started": true,
                    "pid": conn.record.pid,
                    "mode": conn.record.mode,
                    "base_url": conn.record.base_url,
                    "artifact_dir": conn.record.artifact_dir,
                    "ping": ping,
                }))
                .unwrap_or_default()
            );
            Ok(())
        }
        "stop" => {
            let Some(rec) = read_session_file(&headless_path) else {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "stopped": false,
                        "reason": "no headless-session.json present",
                    }))
                    .unwrap_or_default()
                );
                return Ok(());
            };
            let verified_alive = verify_headless_owner(&headless_path, &rec).await;
            if verified_alive && rec.pid > 0 {
                terminate_pid(rec.pid)?;
            }
            let _ = fs::remove_file(&headless_path);
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "stopped": true,
                    "pid": rec.pid,
                    "was_running": verified_alive,
                }))
                .unwrap_or_default()
            );
            Ok(())
        }
        other => Err(format!("unknown daemon action '{other}' (expected status|start|stop)")),
    }
}

async fn verify_headless_owner(path: &std::path::Path, rec: &AgentSessionRecord) -> bool {
    let Some(conn) = probe_session_file(path).await else {
        return false;
    };
    let Ok(ping) = conn.ping().await else {
        return false;
    };
    let mode_ok = ping.get("session_mode").and_then(|v| v.as_str()) == Some("headless-daemon");
    let pid_ok = ping.get("pid").and_then(|v| v.as_u64()) == Some(u64::from(rec.pid));
    mode_ok && pid_ok
}

fn terminate_pid(pid: u32) -> Result<(), String> {
    #[cfg(windows)]
    {
        let status = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status()
            .map_err(|e| format!("taskkill failed: {e}"))?;
        if !status.success() {
            return Err(format!("taskkill exited with status {status}"));
        }
    }
    #[cfg(not(windows))]
    {
        let status = Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status()
            .map_err(|e| format!("kill -TERM failed: {e}"))?;
        if !status.success() {
            return Err(format!("kill exited with status {status}"));
        }
    }
    Ok(())
}

fn parse_raw_call(args: &[String]) -> Result<(&'static str, Value), String> {
    let name = args
        .first()
        .ok_or_else(|| "usage: kite-cli ctl call <tool_name> [--json '<json>' | --stdin]".to_string())?;
    let static_name: &'static str = match name.as_str() {
        "kite_status" => "kite_status",
        "kite_ui_state" => "kite_ui_state",
        "kite_load_structure" => "kite_load_structure",
        "kite_add_ligands" => "kite_add_ligands",
        "kite_inspect_prep" => "kite_inspect_prep",
        "kite_set_box" => "kite_set_box",
        "kite_dock" => "kite_dock",
        "kite_rescore" => "kite_rescore",
        "kite_batch_rescore" => "kite_batch_rescore",
        "kite_affinity" => "kite_affinity",
        "kite_job" => "kite_job",
        "kite_poses" => "kite_poses",
        "kite_compare_poses" => "kite_compare_poses",
        "kite_interactions" => "kite_interactions",
        "kite_analyze" => "kite_analyze",
        "kite_superpose" => "kite_superpose",
        "kite_surface" => "kite_surface",
        "kite_md" => "kite_md",
        "kite_view" => "kite_view",
        "kite_render" => "kite_render",
        "kite_export" => "kite_export",
        "kite_project_save" => "kite_project_save",
        "kite_project_inspect" => "kite_project_inspect",
        "kite_project_load" => "kite_project_load",
        other => return Err(format!("unknown tool name '{other}'")),
    };

    let mut json_arg: Option<String> = None;
    let mut use_stdin = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                i += 1;
                json_arg = Some(
                    args.get(i)
                        .ok_or_else(|| "--json requires a JSON payload".to_string())?
                        .clone(),
                );
            }
            "--stdin" => use_stdin = true,
            other => return Err(format!("unexpected flag '{other}' for ctl call")),
        }
        i += 1;
    }

    let val: Value = if use_stdin {
        let mut raw = String::new();
        io::stdin()
            .read_to_string(&mut raw)
            .map_err(|e| format!("failed reading --stdin JSON: {e}"))?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            json!({})
        } else {
            serde_json::from_str(trimmed).map_err(|e| format!("invalid stdin JSON: {e}"))?
        }
    } else if let Some(raw) = json_arg {
        serde_json::from_str(&raw).map_err(|e| format!("invalid --json payload: {e}"))?
    } else {
        json!({})
    };

    Ok((static_name, val))
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_vec3(raw: &str, flag: &str) -> Result<[f64; 3], String> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(format!("{flag} expects x,y,z"));
    }
    let mut out = [0.0f64; 3];
    for (idx, p) in parts.iter().enumerate() {
        out[idx] = p
            .parse::<f64>()
            .map_err(|e| format!("invalid coordinate in {flag}: {e}"))?;
    }
    Ok(out)
}

fn parse_load_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--fixture" => {
                map.insert("fixture_id".into(), json!(next_val(args, &mut i, "--fixture")?));
            }
            "--path" => {
                map.insert("path".into(), json!(next_val(args, &mut i, "--path")?));
            }
            "--id" => {
                map.insert("id".into(), json!(next_val(args, &mut i, "--id")?));
            }
            "--no-select" => {
                map.insert("select_in_ui".into(), json!(false));
            }
            other if !other.starts_with('-') => {
                if other.contains('/') || other.contains('\\') || other.contains('.') {
                    map.insert("path".into(), json!(other));
                } else {
                    map.insert("fixture_id".into(), json!(other));
                }
            }
            other => return Err(format!("unknown load argument '{other}'")),
        }
        i += 1;
    }
    Ok(Value::Object(map))
}

fn parse_add_ligands_args(args: &[String]) -> Result<Value, String> {
    let mut paths = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--path" => paths.push(next_val(args, &mut i, "--path")?.to_string()),
            other if !other.starts_with('-') => paths.push(other.to_string()),
            other => return Err(format!("unknown add-ligands flag '{other}'")),
        }
        i += 1;
    }
    if paths.is_empty() {
        return Err("add-ligands requires at least one .sdf/.mol2 path".to_string());
    }
    Ok(json!({ "paths": paths }))
}

fn parse_prep_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--water" => {
                map.insert("water_retention".into(), json!(next_val(args, &mut i, "--water")?));
            }
            "--metal" => {
                map.insert("metal_retention".into(), json!(next_val(args, &mut i, "--metal")?));
            }
            "--cofactor" => {
                map.insert("cofactor_retention".into(), json!(next_val(args, &mut i, "--cofactor")?));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown prep argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("prep requires <complex_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_box_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                map.insert("mode".into(), json!(next_val(args, &mut i, "--mode")?));
            }
            "--padding" => {
                let p: f64 = next_val(args, &mut i, "--padding")?
                    .parse()
                    .map_err(|e| format!("invalid --padding: {e}"))?;
                map.insert("padding_angstrom".into(), json!(p));
            }
            "--center" => {
                map.insert(
                    "center".into(),
                    json!(parse_vec3(next_val(args, &mut i, "--center")?, "--center")?),
                );
            }
            "--size" => {
                map.insert(
                    "size".into(),
                    json!(parse_vec3(next_val(args, &mut i, "--size")?, "--size")?),
                );
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown box argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("box requires <complex_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn apply_affinity_flag(
    aff_map: &mut serde_json::Map<String, Value>,
    flag: &str,
    args: &[String],
    i: &mut usize,
) -> Result<bool, String> {
    match flag {
        "--affinity" => {
            aff_map.insert("enabled".into(), json!(true));
            Ok(true)
        }
        "--affinity-mode" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("mode".into(), json!(next_val(args, i, "--affinity-mode")?));
            Ok(true)
        }
        "--affinity-top-k" => {
            aff_map.insert("enabled".into(), json!(true));
            let raw = next_val(args, i, "--affinity-top-k")?;
            if raw.eq_ignore_ascii_case("all") {
                aff_map.insert("top_k".into(), Value::Null);
            } else {
                let k: u64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --affinity-top-k: {e}"))?;
                aff_map.insert("top_k".into(), json!(k));
            }
            Ok(true)
        }
        "--msa-mode" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("msa_mode".into(), json!(next_val(args, i, "--msa-mode")?));
            Ok(true)
        }
        "--msa" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.entry("msa_mode").or_insert_with(|| json!("local_a3m"));
            let path = next_val(args, i, "--msa")?.to_string();
            let entry = aff_map
                .entry("msa_paths")
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Some(arr) = entry.as_array_mut() {
                arr.push(json!(path));
            }
            Ok(true)
        }
        "--ignore-hetatm" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("ignore_hetatm".into(), json!(true));
            Ok(true)
        }
        "--no-augment" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("no_augment".into(), json!(true));
            Ok(true)
        }
        "--weights" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("weights_path".into(), json!(next_val(args, i, "--weights")?));
            Ok(true)
        }
        "--affinity-seed" => {
            aff_map.insert("enabled".into(), json!(true));
            let s: u64 = next_val(args, i, "--affinity-seed")?
                .parse()
                .map_err(|e| format!("invalid --affinity-seed: {e}"))?;
            aff_map.insert("affinity_seed".into(), json!(s));
            Ok(true)
        }
        "--msa-cache" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("msa_cache_dir".into(), json!(next_val(args, i, "--msa-cache")?));
            Ok(true)
        }
        "--max-msa-seqs" => {
            aff_map.insert("enabled".into(), json!(true));
            let m: u64 = next_val(args, i, "--max-msa-seqs")?
                .parse()
                .map_err(|e| format!("invalid --max-msa-seqs: {e}"))?;
            aff_map.insert("max_msa_seqs".into(), json!(m));
            Ok(true)
        }
        "--ligand-resname" => {
            aff_map.insert("enabled".into(), json!(true));
            aff_map.insert("ligand_resname".into(), json!(next_val(args, i, "--ligand-resname")?));
            Ok(true)
        }
        "--top-n-ligands" => {
            aff_map.insert("enabled".into(), json!(true));
            let raw = next_val(args, i, "--top-n-ligands")?;
            if raw.eq_ignore_ascii_case("all") {
                aff_map.insert("top_n_ligands".into(), Value::Null);
            } else {
                let n: u64 = raw
                    .parse()
                    .map_err(|e| format!("invalid --top-n-ligands: {e}"))?;
                aff_map.insert("top_n_ligands".into(), json!(n));
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn parse_dock_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut aff_map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        let cur = args[i].as_str();
        if apply_affinity_flag(&mut aff_map, cur, args, &mut i)? {
            i += 1;
            continue;
        }
        match cur {
            "--ligand" => {
                map.insert("ligand_id".into(), json!(next_val(args, &mut i, "--ligand")?));
            }
            "--ligands" => {
                let list: Vec<String> = next_val(args, &mut i, "--ligands")?
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                map.insert("ligand_ids".into(), json!(list));
            }
            "--batch" => {
                map.insert("batch".into(), json!(true));
            }
            "--pipeline" => {
                map.insert("pipeline".into(), json!(next_val(args, &mut i, "--pipeline")?));
            }
            "--scoring" => {
                map.insert("scoring".into(), json!(next_val(args, &mut i, "--scoring")?));
            }
            "--profile" => {
                map.insert("profile".into(), json!(next_val(args, &mut i, "--profile")?));
            }
            "--exhaustiveness" => {
                let n: u64 = next_val(args, &mut i, "--exhaustiveness")?
                    .parse()
                    .map_err(|e| format!("invalid --exhaustiveness: {e}"))?;
                map.insert("exhaustiveness".into(), json!(n));
            }
            "--num-modes" => {
                let n: u64 = next_val(args, &mut i, "--num-modes")?
                    .parse()
                    .map_err(|e| format!("invalid --num-modes: {e}"))?;
                map.insert("num_modes".into(), json!(n));
            }
            "--seed" => {
                let n: u64 = next_val(args, &mut i, "--seed")?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
                map.insert("seed".into(), json!(n));
            }
            "--parallel-jobs" => {
                let n: u64 = next_val(args, &mut i, "--parallel-jobs")?
                    .parse()
                    .map_err(|e| format!("invalid --parallel-jobs: {e}"))?;
                map.insert("parallel_jobs".into(), json!(n));
            }
            "--wait" => {
                let n: u64 = next_val(args, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(n));
            }
            "--key" | "--idempotency-key" => {
                map.insert("idempotency_key".into(), json!(next_val(args, &mut i, "--key")?));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown dock argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("dock requires <complex_id>".to_string());
    }
    if !aff_map.is_empty() {
        map.insert("affinity".into(), Value::Object(aff_map));
    }
    Ok(Value::Object(map))
}

fn parse_rescore_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut aff_map = serde_json::Map::new();
    aff_map.insert("enabled".into(), json!(true));
    let mut i = 0usize;
    while i < args.len() {
        let cur = args[i].as_str();
        if apply_affinity_flag(&mut aff_map, cur, args, &mut i)? {
            i += 1;
            continue;
        }
        match cur {
            "--run-id" => {
                let n: u64 = next_val(args, &mut i, "--run-id")?
                    .parse()
                    .map_err(|e| format!("invalid --run-id: {e}"))?;
                map.insert("run_id".into(), json!(n));
            }
            "--ligand" => {
                map.insert("ligand_id".into(), json!(next_val(args, &mut i, "--ligand")?));
            }
            "--poses" => {
                map.insert("poses_path".into(), json!(next_val(args, &mut i, "--poses")?));
            }
            "--wait" => {
                let n: u64 = next_val(args, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown rescore argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("rescore requires <complex_id>".to_string());
    }
    map.insert("affinity".into(), Value::Object(aff_map));
    Ok(Value::Object(map))
}

fn parse_batch_rescore_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut aff_map = serde_json::Map::new();
    aff_map.insert("enabled".into(), json!(true));
    let mut i = 0usize;
    while i < args.len() {
        let cur = args[i].as_str();
        if apply_affinity_flag(&mut aff_map, cur, args, &mut i)? {
            i += 1;
            continue;
        }
        match cur {
            "--top-n" => {
                let n: u64 = next_val(args, &mut i, "--top-n")?
                    .parse()
                    .map_err(|e| format!("invalid --top-n: {e}"))?;
                map.insert("top_n_ligands".into(), json!(n));
            }
            "--wait" => {
                let n: u64 = next_val(args, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("batch_id") => {
                map.insert("batch_id".into(), json!(other));
            }
            other => return Err(format!("unknown batch-rescore argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("batch_id") {
        return Err("batch-rescore requires <batch_id>".to_string());
    }
    map.insert("affinity".into(), Value::Object(aff_map));
    Ok(Value::Object(map))
}

fn parse_compare_poses_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--run-id" => {
                let n: u64 = next_val(args, &mut i, "--run-id")?
                    .parse()
                    .map_err(|e| format!("invalid --run-id: {e}"))?;
                map.insert("run_id".into(), json!(n));
            }
            "--ligand" => {
                map.insert("ligand_id".into(), json!(next_val(args, &mut i, "--ligand")?));
            }
            "--pose-ids" => {
                let cands: Vec<Value> = next_val(args, &mut i, "--pose-ids")?
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u64>().ok())
                    .map(|pid| json!({ "pose_id": pid }))
                    .collect();
                map.insert("candidates".into(), json!(cands));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown compare-poses argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("compare-poses requires <complex_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_job_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--wait" => {
                let n: u64 = next_val(args, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(n));
            }
            "--cancel" => {
                map.insert("cancel".into(), json!(true));
            }
            "--offset" => {
                let n: u64 = next_val(args, &mut i, "--offset")?
                    .parse()
                    .map_err(|e| format!("invalid --offset: {e}"))?;
                map.insert("offset".into(), json!(n));
            }
            "--limit" => {
                let n: u64 = next_val(args, &mut i, "--limit")?
                    .parse()
                    .map_err(|e| format!("invalid --limit: {e}"))?;
                map.insert("limit".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("job_id") => {
                map.insert("job_id".into(), json!(other));
            }
            other => return Err(format!("unknown job argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("job_id") {
        return Err("job requires <job_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_poses_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--offset" => {
                let n: u64 = next_val(args, &mut i, "--offset")?
                    .parse()
                    .map_err(|e| format!("invalid --offset: {e}"))?;
                map.insert("offset".into(), json!(n));
            }
            "--limit" => {
                let n: u64 = next_val(args, &mut i, "--limit")?
                    .parse()
                    .map_err(|e| format!("invalid --limit: {e}"))?;
                map.insert("limit".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("run_id") => {
                let rid: u64 = other
                    .parse()
                    .map_err(|e| format!("invalid run_id '{other}': {e}"))?;
                map.insert("run_id".into(), json!(rid));
            }
            other => return Err(format!("unknown poses argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("run_id") {
        return Err("poses requires <run_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_interactions_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--run-id" => {
                let n: u64 = next_val(args, &mut i, "--run-id")?
                    .parse()
                    .map_err(|e| format!("invalid --run-id: {e}"))?;
                map.insert("run_id".into(), json!(n));
            }
            "--pose-id" => {
                let n: u64 = next_val(args, &mut i, "--pose-id")?
                    .parse()
                    .map_err(|e| format!("invalid --pose-id: {e}"))?;
                map.insert("pose_id".into(), json!(n));
            }
            "--offset" => {
                let n: u64 = next_val(args, &mut i, "--offset")?
                    .parse()
                    .map_err(|e| format!("invalid --offset: {e}"))?;
                map.insert("offset".into(), json!(n));
            }
            "--limit" => {
                let n: u64 = next_val(args, &mut i, "--limit")?
                    .parse()
                    .map_err(|e| format!("invalid --limit: {e}"))?;
                map.insert("limit".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown interactions argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("interactions requires <complex_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_analyze_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    map.insert("action".into(), json!("sequence"));
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" | "--action" => {
                map.insert("action".into(), json!(next_val(args, &mut i, "--mode")?));
            }
            "--chain" => {
                map.insert("chain".into(), json!(next_val(args, &mut i, "--chain")?));
            }
            "--offset" => {
                let n: u64 = next_val(args, &mut i, "--offset")?
                    .parse()
                    .map_err(|e| format!("invalid --offset: {e}"))?;
                map.insert("offset".into(), json!(n));
            }
            "--limit" => {
                let n: u64 = next_val(args, &mut i, "--limit")?
                    .parse()
                    .map_err(|e| format!("invalid --limit: {e}"))?;
                map.insert("limit".into(), json!(n));
            }
            "--measure-kind" => {
                map.insert(
                    "measure_kind".into(),
                    json!(next_val(args, &mut i, "--measure-kind")?),
                );
            }
            "--atoms-json" => {
                let raw = next_val(args, &mut i, "--atoms-json")?;
                let atoms: Value = serde_json::from_str(raw)
                    .map_err(|e| format!("invalid --atoms-json: {e}"))?;
                map.insert("atoms".into(), atoms);
            }
            "--run-id" => {
                let n: u64 = next_val(args, &mut i, "--run-id")?
                    .parse()
                    .map_err(|e| format!("invalid --run-id: {e}"))?;
                map.insert("run_id".into(), json!(n));
            }
            "--pose-id" => {
                let n: u64 = next_val(args, &mut i, "--pose-id")?
                    .parse()
                    .map_err(|e| format!("invalid --pose-id: {e}"))?;
                map.insert("pose_id".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown analyze argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("analyze requires <complex_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_superpose_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                map.insert("mode".into(), json!(next_val(args, &mut i, "--mode")?));
            }
            "--ref-chain" => {
                map.insert(
                    "reference_chain".into(),
                    json!(next_val(args, &mut i, "--ref-chain")?),
                );
            }
            "--mob-chain" => {
                map.insert(
                    "mobile_chain".into(),
                    json!(next_val(args, &mut i, "--mob-chain")?),
                );
            }
            "--no-prune" => {
                map.insert("iterative_prune".into(), json!(false));
            }
            "--cutoff" => {
                let v: f64 = next_val(args, &mut i, "--cutoff")?
                    .parse()
                    .map_err(|e| format!("invalid --cutoff: {e}"))?;
                map.insert("prune_cutoff_angstrom".into(), json!(v));
            }
            "--apply" => {
                map.insert("apply_to_view".into(), json!(true));
            }
            other if !other.starts_with('-') => {
                if !map.contains_key("reference_id") {
                    map.insert("reference_id".into(), json!(other));
                } else if !map.contains_key("mobile_id") {
                    map.insert("mobile_id".into(), json!(other));
                } else {
                    return Err(format!("unexpected positional arg '{other}' for superpose"));
                }
            }
            other => return Err(format!("unknown superpose argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("reference_id") || !map.contains_key("mobile_id") {
        return Err("superpose requires <reference_id> <mobile_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_surface_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                map.insert("mode".into(), json!(next_val(args, &mut i, "--mode")?));
            }
            "--resolution" => {
                let v: f64 = next_val(args, &mut i, "--resolution")?
                    .parse()
                    .map_err(|e| format!("invalid --resolution: {e}"))?;
                map.insert("resolution".into(), json!(v));
            }
            "--probe" => {
                let v: f64 = next_val(args, &mut i, "--probe")?
                    .parse()
                    .map_err(|e| format!("invalid --probe: {e}"))?;
                map.insert("probe_radius".into(), json!(v));
            }
            "--smooth" => {
                let v: u64 = next_val(args, &mut i, "--smooth")?
                    .parse()
                    .map_err(|e| format!("invalid --smooth: {e}"))?;
                map.insert("smooth_passes".into(), json!(v));
            }
            "--carve" => {
                map.insert("carve_mode".into(), json!(next_val(args, &mut i, "--carve")?));
            }
            "--apply" => {
                map.insert("apply_to_view".into(), json!(true));
            }
            other if !other.starts_with('-') && !map.contains_key("complex_id") => {
                map.insert("complex_id".into(), json!(other));
            }
            other => return Err(format!("unknown surface argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("complex_id") {
        return Err("surface requires <complex_id>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_md_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let action = args
        .first()
        .map(|s| s.as_str())
        .ok_or_else(|| "md requires action <open|analyze|seek|snapshot|close>".to_string())?;
    map.insert("action".into(), json!(action));

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--session-id" | "--id" => {
                map.insert("session_id".into(), json!(next_val(args, &mut i, "--session-id")?));
            }
            "--topology" | "--top" => {
                map.insert(
                    "topology_path".into(),
                    json!(next_val(args, &mut i, "--topology")?),
                );
            }
            "--trajectory" | "--traj" => {
                map.insert(
                    "trajectory_path".into(),
                    json!(next_val(args, &mut i, "--traj")?),
                );
            }
            "--ligand-res" => {
                map.insert("ligand_res".into(), json!(next_val(args, &mut i, "--ligand-res")?));
            }
            "--keep-solvent" => {
                map.insert("strip_solvent".into(), json!(false));
            }
            "--align" => {
                map.insert("align_mode".into(), json!(next_val(args, &mut i, "--align")?));
            }
            "--stride" => {
                let n: u64 = next_val(args, &mut i, "--stride")?
                    .parse()
                    .map_err(|e| format!("invalid --stride: {e}"))?;
                map.insert("stride".into(), json!(n));
            }
            "--frame" => {
                let n: u64 = next_val(args, &mut i, "--frame")?
                    .parse()
                    .map_err(|e| format!("invalid --frame: {e}"))?;
                map.insert("frame_index".into(), json!(n));
            }
            "--no-sasa" => {
                map.insert("compute_sasa".into(), json!(false));
            }
            "--wait" => {
                let n: u64 = next_val(args, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(n));
            }
            other if !other.starts_with('-') && !map.contains_key("session_id") => {
                map.insert("session_id".into(), json!(other));
            }
            other => return Err(format!("unknown md argument '{other}'")),
        }
        i += 1;
    }
    Ok(Value::Object(map))
}

fn parse_bool_flag(raw: &str, flag: &str) -> Result<bool, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => Ok(true),
        "0" | "false" | "off" | "no" => Ok(false),
        other => Err(format!("invalid {flag} value '{other}' (expected on|off|true|false)")),
    }
}

fn expand_residue_specs(raw: &str) -> Result<Vec<String>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for token in trimmed.split(',') {
        let item = token.trim();
        if item.is_empty() {
            continue;
        }
        let Some((chain_raw, rest_raw)) = item.split_once(':') else {
            return Err(format!(
                "invalid residue spec '{item}' (expected CHAIN:RES or CHAIN:START-END)"
            ));
        };
        let chain = chain_raw.trim().to_ascii_uppercase();
        if chain.is_empty() {
            return Err(format!("missing chain in residue spec '{item}'"));
        }
        let rest = rest_raw.trim();
        // Check range syntax `A:46-54` without mistaking a negative residue index for a range separator
        if let Some((start_s, end_s)) = rest.split_once('-').filter(|(s, _)| !s.is_empty()) {
            let start: i32 = start_s
                .trim()
                .parse()
                .map_err(|e| format!("invalid residue range start in '{item}': {e}"))?;
            let end: i32 = end_s
                .trim()
                .parse()
                .map_err(|e| format!("invalid residue range end in '{item}': {e}"))?;
            if (start - end).abs() > 5000 {
                return Err(format!("residue range '{item}' exceeds 5000 residues"));
            }
            if start <= end {
                for n in start..=end {
                    out.push(format!("{chain}:{n}"));
                }
            } else {
                for n in (end..=start).rev() {
                    out.push(format!("{chain}:{n}"));
                }
            }
        } else {
            let num: i32 = rest
                .parse()
                .map_err(|e| format!("invalid residue number in '{item}': {e}"))?;
            out.push(format!("{chain}:{num}"));
        }
    }
    Ok(out)
}

fn parse_view_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut vo_map = serde_json::Map::new();
    let mut ro_map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--window" => {
                map.insert("window_id".into(), json!(next_val(args, &mut i, "--window")?));
            }
            "--expected-revision" => {
                let n: u64 = next_val(args, &mut i, "--expected-revision")?
                    .parse()
                    .map_err(|e| format!("invalid --expected-revision: {e}"))?;
                map.insert("expected_revision".into(), json!(n));
            }
            "--tab" => {
                map.insert("tab".into(), json!(next_val(args, &mut i, "--tab")?));
            }
            "--complex" => {
                map.insert("complex_id".into(), json!(next_val(args, &mut i, "--complex")?));
            }
            "--run-id" => {
                let n: u64 = next_val(args, &mut i, "--run-id")?
                    .parse()
                    .map_err(|e| format!("invalid --run-id: {e}"))?;
                map.insert("run_id".into(), json!(n));
            }
            "--pose-id" => {
                let n: u64 = next_val(args, &mut i, "--pose-id")?
                    .parse()
                    .map_err(|e| format!("invalid --pose-id: {e}"))?;
                map.insert("pose_id".into(), json!(n));
            }
            "--focus-ligand" => {
                map.insert("focus_ligand".into(), json!(true));
            }
            "--preset" => {
                map.insert("studio_preset".into(), json!(next_val(args, &mut i, "--preset")?));
            }
            "--md-frame" => {
                let n: u64 = next_val(args, &mut i, "--md-frame")?
                    .parse()
                    .map_err(|e| format!("invalid --md-frame: {e}"))?;
                map.insert("md_frame".into(), json!(n));
            }
            "--reps-json" => {
                let raw = next_val(args, &mut i, "--reps-json")?;
                let v: Value = serde_json::from_str(raw)
                    .map_err(|e| format!("invalid --reps-json: {e}"))?;
                map.insert("representations".into(), v);
            }
            "--view-optics-json" => {
                let raw = next_val(args, &mut i, "--view-optics-json")?;
                let v: Value = serde_json::from_str(raw)
                    .map_err(|e| format!("invalid --view-optics-json: {e}"))?;
                if let Some(obj) = v.as_object() {
                    for (k, val) in obj {
                        vo_map.insert(k.clone(), val.clone());
                    }
                }
            }
            "--auto-pocket-slab" => {
                map.insert("auto_pocket_slab".into(), json!(true));
            }
            "--side-view" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--side-view")?, "--side-view")?;
                map.insert("side_view".into(), json!(b));
            }
            "--projection" => {
                vo_map.insert("projection".into(), json!(next_val(args, &mut i, "--projection")?));
            }
            "--fov" => {
                let v: f64 = next_val(args, &mut i, "--fov")?
                    .parse()
                    .map_err(|e| format!("invalid --fov: {e}"))?;
                vo_map.insert("fovDeg".into(), json!(v));
            }
            "--ortho-scale" => {
                let v: f64 = next_val(args, &mut i, "--ortho-scale")?
                    .parse()
                    .map_err(|e| format!("invalid --ortho-scale: {e}"))?;
                vo_map.insert("orthoScale".into(), json!(v));
            }
            "--slab" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--slab")?, "--slab")?;
                vo_map.insert("slabEnabled".into(), json!(b));
            }
            "--slab-near" => {
                let v: f64 = next_val(args, &mut i, "--slab-near")?
                    .parse()
                    .map_err(|e| format!("invalid --slab-near: {e}"))?;
                vo_map.insert("slabNearOffset".into(), json!(v));
                vo_map.insert("slabEnabled".into(), json!(true));
            }
            "--slab-far" => {
                let v: f64 = next_val(args, &mut i, "--slab-far")?
                    .parse()
                    .map_err(|e| format!("invalid --slab-far: {e}"))?;
                vo_map.insert("slabFarOffset".into(), json!(v));
                vo_map.insert("slabEnabled".into(), json!(true));
            }
            "--lock-slab" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--lock-slab")?, "--lock-slab")?;
                vo_map.insert("slabLockThickness".into(), json!(b));
            }
            "--fog" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--fog")?, "--fog")?;
                vo_map.insert("fogEnabled".into(), json!(b));
            }
            "--fog-front" => {
                let v: f64 = next_val(args, &mut i, "--fog-front")?
                    .parse()
                    .map_err(|e| format!("invalid --fog-front: {e}"))?;
                vo_map.insert("fogFrontIntensity".into(), json!(v));
                vo_map.insert("fogEnabled".into(), json!(true));
            }
            "--fog-back" => {
                let v: f64 = next_val(args, &mut i, "--fog-back")?
                    .parse()
                    .map_err(|e| format!("invalid --fog-back: {e}"))?;
                vo_map.insert("fogBackIntensity".into(), json!(v));
                vo_map.insert("fogEnabled".into(), json!(true));
            }
            "--fog-clear-width" => {
                let v: f64 = next_val(args, &mut i, "--fog-clear-width")?
                    .parse()
                    .map_err(|e| format!("invalid --fog-clear-width: {e}"))?;
                vo_map.insert("fogClearHalfWidth".into(), json!(v));
            }
            "--focus-offset" => {
                let v: f64 = next_val(args, &mut i, "--focus-offset")?
                    .parse()
                    .map_err(|e| format!("invalid --focus-offset: {e}"))?;
                vo_map.insert("focusOffset".into(), json!(v));
            }
            "--dof" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--dof")?, "--dof")?;
                vo_map.insert("dofEnabled".into(), json!(b));
            }
            "--fstop" => {
                let v: f64 = next_val(args, &mut i, "--fstop")?
                    .parse()
                    .map_err(|e| format!("invalid --fstop: {e}"))?;
                vo_map.insert("dofFStop".into(), json!(v));
                vo_map.insert("dofEnabled".into(), json!(true));
            }
            "--slice-mode" => {
                vo_map.insert("sliceMode".into(), json!(next_val(args, &mut i, "--slice-mode")?));
            }
            "--slice-offset" => {
                let v: f64 = next_val(args, &mut i, "--slice-offset")?
                    .parse()
                    .map_err(|e| format!("invalid --slice-offset: {e}"))?;
                vo_map.insert("sliceOffset".into(), json!(v));
            }
            "--slice-thickness" => {
                let v: f64 = next_val(args, &mut i, "--slice-thickness")?
                    .parse()
                    .map_err(|e| format!("invalid --slice-thickness: {e}"))?;
                vo_map.insert("sliceThickness".into(), json!(v));
            }
            "--slice-invert" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--slice-invert")?, "--slice-invert")?;
                vo_map.insert("sliceInvert".into(), json!(b));
            }
            "--slice-atoms" => {
                let b = parse_bool_flag(next_val(args, &mut i, "--slice-atoms")?, "--slice-atoms")?;
                vo_map.insert("sliceAffectAtoms".into(), json!(b));
            }
            "--select-residues" => {
                let keys = expand_residue_specs(next_val(args, &mut i, "--select-residues")?)?;
                map.insert("selected_residues".into(), json!(keys));
            }
            "--hide-residues" => {
                let keys = expand_residue_specs(next_val(args, &mut i, "--hide-residues")?)?;
                ro_map.insert("hidden".into(), json!(keys));
            }
            "--show-sticks" => {
                let keys = expand_residue_specs(next_val(args, &mut i, "--show-sticks")?)?;
                ro_map.insert("sticks".into(), json!(keys));
            }
            "--hide-sticks" => {
                let keys = expand_residue_specs(next_val(args, &mut i, "--hide-sticks")?)?;
                ro_map.insert("hidden_sticks".into(), json!(keys));
            }
            "--color-residues" => {
                let spec = next_val(args, &mut i, "--color-residues")?;
                let Some((keys_raw, hex_raw)) = spec.split_once('=') else {
                    return Err(format!(
                        "invalid --color-residues '{spec}' (expected CHAIN:RES[,...]=#HEX)"
                    ));
                };
                let hex = hex_raw.trim().to_ascii_lowercase();
                let hex_norm = if hex.starts_with('#') { hex } else { format!("#{hex}") };
                if hex_norm.len() != 7 || !hex_norm[1..].chars().all(|c| c.is_ascii_hexdigit()) {
                    return Err(format!("invalid hex color '{hex_raw}' in --color-residues"));
                }
                let keys = expand_residue_specs(keys_raw)?;
                let colors_entry = ro_map
                    .entry("colors")
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if let Some(colors_obj) = colors_entry.as_object_mut() {
                    for k in keys {
                        colors_obj.insert(k, json!(hex_norm));
                    }
                }
            }
            "--show-all-residues" => {
                ro_map.insert("hidden".into(), json!([]));
            }
            "--residue-overrides-json" => {
                let raw = next_val(args, &mut i, "--residue-overrides-json")?;
                let v: Value = serde_json::from_str(raw)
                    .map_err(|e| format!("invalid --residue-overrides-json: {e}"))?;
                if let Some(obj) = v.as_object() {
                    for (k, val) in obj {
                        ro_map.insert(k.clone(), val.clone());
                    }
                } else {
                    return Err("--residue-overrides-json must decode to a JSON object".into());
                }
            }
            other => return Err(format!("unknown view argument '{other}'")),
        }
        i += 1;
    }
    if !vo_map.is_empty() {
        map.insert("view_optics".into(), Value::Object(vo_map));
    }
    if !ro_map.is_empty() {
        map.insert("residue_overrides".into(), Value::Object(ro_map));
    }
    Ok(Value::Object(map))
}

fn parse_render_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" => {
                map.insert("backend".into(), json!(next_val(args, &mut i, "--backend")?));
            }
            "--preset" => {
                map.insert("preset".into(), json!(next_val(args, &mut i, "--preset")?));
            }
            "--width" => {
                let n: u64 = next_val(args, &mut i, "--width")?
                    .parse()
                    .map_err(|e| format!("invalid --width: {e}"))?;
                map.insert("width".into(), json!(n));
            }
            "--height" => {
                let n: u64 = next_val(args, &mut i, "--height")?
                    .parse()
                    .map_err(|e| format!("invalid --height: {e}"))?;
                map.insert("height".into(), json!(n));
            }
            "--samples" => {
                let n: u64 = next_val(args, &mut i, "--samples")?
                    .parse()
                    .map_err(|e| format!("invalid --samples: {e}"))?;
                map.insert("samples".into(), json!(n));
            }
            "--name" => {
                map.insert("name".into(), json!(next_val(args, &mut i, "--name")?));
            }
            "--wait" => {
                let n: u64 = next_val(args, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(n));
            }
            other => return Err(format!("unknown render argument '{other}'")),
        }
        i += 1;
    }
    Ok(Value::Object(map))
}

fn parse_export_args(args: &[String]) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--complex" => {
                map.insert("complex_id".into(), json!(next_val(args, &mut i, "--complex")?));
            }
            "--run-id" => {
                let n: u64 = next_val(args, &mut i, "--run-id")?
                    .parse()
                    .map_err(|e| format!("invalid --run-id: {e}"))?;
                map.insert("run_id".into(), json!(n));
            }
            "--pose-id" => {
                let n: u64 = next_val(args, &mut i, "--pose-id")?
                    .parse()
                    .map_err(|e| format!("invalid --pose-id: {e}"))?;
                map.insert("pose_id".into(), json!(n));
            }
            "--batch-id" => {
                map.insert("batch_id".into(), json!(next_val(args, &mut i, "--batch-id")?));
            }
            "--session-id" => {
                map.insert("session_id".into(), json!(next_val(args, &mut i, "--session-id")?));
            }
            "--name" => {
                map.insert("name".into(), json!(next_val(args, &mut i, "--name")?));
            }
            "--theme" => {
                map.insert("theme".into(), json!(next_val(args, &mut i, "--theme")?));
            }
            other if !other.starts_with('-') && !map.contains_key("kind") => {
                map.insert("kind".into(), json!(other));
            }
            other => return Err(format!("unknown export argument '{other}'")),
        }
        i += 1;
    }
    if !map.contains_key("kind") {
        return Err("export requires <kind>".to_string());
    }
    Ok(Value::Object(map))
}

fn parse_project_args(args: &[String]) -> Result<(&'static str, Value), String> {
    let sub = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| "usage: kite-cli ctl project <save|inspect|load> [...]".to_string())?;
    let rest = &args[1..];
    match sub {
        "save" => {
            let mut map = serde_json::Map::new();
            let mut i = 0usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--title" => {
                        map.insert("title".into(), json!(next_val(rest, &mut i, "--title")?));
                    }
                    "--notes" => {
                        map.insert("notes".into(), json!(next_val(rest, &mut i, "--notes")?));
                    }
                    "--md-policy" => {
                        let raw = next_val(rest, &mut i, "--md-policy")?;
                        let mapped = match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "auto_threshold" => "auto_threshold",
                            "embed" | "always_embed" => "always_embed",
                            "external" | "external_ref_only" => "external_ref_only",
                            other => {
                                return Err(format!(
                                    "invalid --md-policy '{other}' (expected auto, embed, or external)"
                                ))
                            }
                        };
                        map.insert("md_policy".into(), json!(mapped));
                    }
                    "--name" => {
                        map.insert("name".into(), json!(next_val(rest, &mut i, "--name")?));
                    }
                    other => return Err(format!("unknown project save argument '{other}'")),
                }
                i += 1;
            }
            Ok(("kite_project_save", Value::Object(map)))
        }
        "inspect" | "load" => {
            let mut path_opt: Option<String> = None;
            let mut i = 0usize;
            while i < rest.len() {
                match rest[i].as_str() {
                    "--path" => {
                        path_opt = Some(next_val(rest, &mut i, "--path")?.to_string());
                    }
                    other if !other.starts_with('-') && path_opt.is_none() => {
                        path_opt = Some(other.to_string());
                    }
                    other => return Err(format!("unknown project {sub} argument '{other}'")),
                }
                i += 1;
            }
            let path = path_opt
                .ok_or_else(|| format!("usage: kite-cli ctl project {sub} <file.kiteproj>"))?;
            let tool = if sub == "inspect" {
                "kite_project_inspect"
            } else {
                "kite_project_load"
            };
            Ok((tool, json!({ "path": path })))
        }
        other => Err(format!(
            "unknown project subcommand '{other}' (expected save, inspect, or load)"
        )),
    }
}

fn parse_affinity_args(args: &[String]) -> Result<Value, String> {
    let sub = args
        .first()
        .map(String::as_str)
        .ok_or_else(|| "usage: kite-cli ctl affinity <validate|score-batch|apex-support|run-docker|doctor> [...]".to_string())?;
    let action = match sub {
        "validate" => "validate",
        "score-batch" | "score_batch" => "score_batch",
        "apex-support" | "apex_support" => "apex_support",
        "run-docker" | "run_docker" => "run_docker",
        "doctor" => "doctor",
        other => {
            return Err(format!(
                "unknown affinity subcommand '{other}' (expected validate, score-batch, apex-support, run-docker, or doctor)"
            ))
        }
    };

    let mut map = serde_json::Map::new();
    let mut aff_map = serde_json::Map::new();
    map.insert("action".into(), json!(action));

    let rest = &args[1..];
    let mut poses_paths: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < rest.len() {
        let cur = rest[i].as_str();
        if apply_affinity_flag(&mut aff_map, cur, rest, &mut i)? {
            i += 1;
            continue;
        }
        match cur {
            "--complex" => {
                map.insert("complex_id".into(), json!(next_val(rest, &mut i, "--complex")?));
            }
            "--batch-id" => {
                map.insert("batch_id".into(), json!(next_val(rest, &mut i, "--batch-id")?));
            }
            "--run-ids" => {
                let ids: Vec<u64> = next_val(rest, &mut i, "--run-ids")?
                    .split(',')
                    .filter_map(|s| s.trim().parse::<u64>().ok())
                    .collect();
                map.insert("run_ids".into(), json!(ids));
            }
            "--ligand" => {
                map.insert("ligand_id".into(), json!(next_val(rest, &mut i, "--ligand")?));
            }
            "--poses" => {
                poses_paths.push(next_val(rest, &mut i, "--poses")?.to_string());
            }
            "--exp-csv" => {
                map.insert("experimental_csv_path".into(), json!(next_val(rest, &mut i, "--exp-csv")?));
            }
            "--exp-sdf" => {
                map.insert("experimental_sdf_path".into(), json!(next_val(rest, &mut i, "--exp-sdf")?));
            }
            "--unit" => {
                map.insert("default_unit".into(), json!(next_val(rest, &mut i, "--unit")?));
            }
            "--cutoff-pk" => {
                let c: f64 = next_val(rest, &mut i, "--cutoff-pk")?
                    .parse()
                    .map_err(|e| format!("invalid --cutoff-pk: {e}"))?;
                map.insert("active_cutoff_pk".into(), json!(c));
            }
            "--driver" => {
                map.insert("driver".into(), json!(next_val(rest, &mut i, "--driver")?));
            }
            "--seed" => {
                let s: u64 = next_val(rest, &mut i, "--seed")?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?;
                map.insert("seed".into(), json!(s));
            }
            "--no-rescore" => {
                map.insert("rescore_with_affinity".into(), json!(false));
            }
            "--wait" => {
                let w: u64 = next_val(rest, &mut i, "--wait")?
                    .parse()
                    .map_err(|e| format!("invalid --wait: {e}"))?;
                map.insert("wait_secs".into(), json!(w));
            }
            other if !other.starts_with('-') => {
                if action == "validate" && !map.contains_key("batch_id") {
                    map.insert("batch_id".into(), json!(other));
                } else if action == "score_batch" && !map.contains_key("complex_id") {
                    map.insert("complex_id".into(), json!(other));
                } else if action == "score_batch" {
                    poses_paths.push(other.to_string());
                } else if (action == "apex_support" || action == "run_docker") && !map.contains_key("complex_id") {
                    map.insert("complex_id".into(), json!(other));
                } else if action == "doctor" && !map.contains_key("weights_path") {
                    map.insert("weights_path".into(), json!(other));
                } else {
                    return Err(format!("unexpected positional arg '{other}' for affinity {sub}"));
                }
            }
            other => return Err(format!("unknown affinity {sub} argument '{other}'")),
        }
        i += 1;
    }

    if !poses_paths.is_empty() {
        map.insert("poses_paths".into(), json!(poses_paths));
    }
    if !aff_map.is_empty() {
        map.insert("affinity".into(), Value::Object(aff_map));
    }
    Ok(Value::Object(map))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_view_args_expands_ranges_colors_and_show_all_residues() {
        let args: Vec<String> = [
            "--select-residues",
            "a:25,B:46-48",
            "--hide-residues",
            "A:49-50",
            "--show-sticks",
            "A:25",
            "--color-residues",
            "A:25,B:25=e11d48",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = parse_view_args(&args).expect("parse_view_args should succeed");
        assert_eq!(
            parsed["selected_residues"],
            json!(["A:25", "B:46", "B:47", "B:48"])
        );
        assert_eq!(
            parsed["residue_overrides"]["hidden"],
            json!(["A:49", "A:50"])
        );
        assert_eq!(parsed["residue_overrides"]["sticks"], json!(["A:25"]));
        assert_eq!(
            parsed["residue_overrides"]["colors"],
            json!({ "A:25": "#e11d48", "B:25": "#e11d48" })
        );

        let clear_args: Vec<String> = ["--select-residues", "none", "--show-all-residues"]
            .into_iter()
            .map(String::from)
            .collect();
        let cleared = parse_view_args(&clear_args).expect("show-all-residues parse");
        assert_eq!(cleared["selected_residues"], json!([]));
        assert_eq!(cleared["residue_overrides"]["hidden"], json!([]));
    }
}
