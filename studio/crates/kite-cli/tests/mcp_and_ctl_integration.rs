use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use kite_studio_core::StudioCore;
use kite_studiod::bind_and_serve;
use serde_json::{json, Value};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), stamp));
        let _ = fs::create_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_stdio_and_replay_verify_round_trip() {
    let art_guard = TempDirGuard::new("kite_cli_mcp_test");
    let fdir = fixtures_dir();
    let daemon = bind_and_serve(StudioCore::new(fdir.clone()), 0)
        .await
        .expect("bind daemon");
    let rec = daemon.enable_agent_bridge("headless-daemon", Some(art_guard.0.clone()), &[]);

    let cli_bin = PathBuf::from(env!("CARGO_BIN_EXE_kite-cli"));
    let base_url = rec.base_url.clone();
    let agent_token = rec.agent_token.clone();
    let art_dir_env = art_guard.0.clone();

    let replies = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(&cli_bin)
            .arg("mcp")
            .env("KITE_STUDIO_URL", &base_url)
            .env("KITE_STUDIO_TOKEN", &agent_token)
            .env("KITE_AGENT_ARTIFACT_DIR", &art_dir_env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn kite-cli mcp");

        {
            let mut stdin = child.stdin.take().expect("mcp stdin");
            let lines = [
                json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2024-11-05" } }),
                json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
                json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
                json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": { "name": "kite_load_structure", "arguments": { "fixture_id": "2HYY" } } }),
                json!({ "jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": { "name": "kite_set_box", "arguments": { "complex_id": "2HYY", "mode": "auto", "padding_angstrom": 4.0 } } }),
                json!({ "jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": { "name": "kite_export", "arguments": { "kind": "box_json", "complex_id": "2HYY", "name": "mcp_box" } } }),
                json!({ "jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": { "name": "kite_export", "arguments": { "kind": "recipe_jsonl", "name": "mcp_recipe" } } }),
            ];
            for line in lines {
                writeln!(stdin, "{line}").expect("write mcp rpc line");
            }
            stdin.flush().expect("flush mcp stdin");
        }

        let stdout = child.stdout.take().expect("mcp stdout");
        let reader = BufReader::new(stdout);
        let mut replies = Vec::<Value>::new();
        for line_res in reader.lines() {
            let line = line_res.expect("read stdout line");
            assert!(!line.trim().is_empty());
            let val: Value = serde_json::from_str(&line)
                .unwrap_or_else(|e| panic!("non-JSON line written to MCP stdout: '{line}' ({e})"));
            replies.push(val);
        }

        let status = child.wait().expect("wait kite-cli mcp");
        assert!(status.success(), "kite-cli mcp exited with non-zero status");
        replies
    })
    .await
    .expect("mcp subprocess task join");
    assert_eq!(replies.len(), 6, "notification must produce zero replies");

    assert_eq!(replies[0]["id"], 1);
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "kite-studio");

    assert_eq!(replies[1]["id"], 2);
    let tools = replies[1]["result"]["tools"].as_array().expect("tools list");
    assert!(tools.len() >= 16);

    for reply in &replies[2..6] {
        assert_eq!(
            reply["result"]["isError"],
            false,
            "tool call failed: {}",
            reply
        );
    }

    let recipe_payload: Value = serde_json::from_str(
        replies[5]["result"]["content"][0]["text"].as_str().unwrap(),
    )
    .unwrap();
    let recipe_path = PathBuf::from(recipe_payload["artifact"]["path"].as_str().unwrap());
    assert!(recipe_path.is_file(), "recipe file missing at {}", recipe_path.display());

    // Verify unmodified recipe passes `kite-cli replay --verify`
    let cli_bin2 = PathBuf::from(env!("CARGO_BIN_EXE_kite-cli"));
    let replay_ok = Command::new(&cli_bin2)
        .arg("replay")
        .arg(&recipe_path)
        .arg("--verify")
        .arg("--fixtures")
        .arg(&fdir)
        .output()
        .expect("run kite-cli replay");
    assert!(
        replay_ok.status.success(),
        "replay --verify should succeed: stderr={} stdout={}",
        String::from_utf8_lossy(&replay_ok.stderr),
        String::from_utf8_lossy(&replay_ok.stdout)
    );
    let replay_json: Value = serde_json::from_slice(&replay_ok.stdout).expect("replay JSON");
    assert_eq!(replay_json["ok"], true);
    assert!(replay_json["matched_digests"].as_u64().unwrap_or(0) >= 1);

    // Tamper one digit of output_sha256 in the recipe -> `replay --verify` MUST fail cleanly
    let raw_recipe = fs::read_to_string(&recipe_path).unwrap();
    let mut tampered_lines = Vec::new();
    let mut tampered = false;
    for line in raw_recipe.lines() {
        let mut entry: Value = serde_json::from_str(line).unwrap();
        if let Some(sha) = entry.get("output_sha256").and_then(|v| v.as_str()).map(|s| s.to_string()) {
            let replacement = if let Some(rest) = sha.strip_prefix('0') {
                format!("1{rest}")
            } else {
                format!("0{}", &sha[1..])
            };
            entry["output_sha256"] = Value::String(replacement);
            tampered = true;
        }
        tampered_lines.push(entry.to_string());
    }
    assert!(tampered, "expected output_sha256 entry in exported recipe");
    let tampered_path = art_guard.0.join("tampered.jsonl");
    fs::write(&tampered_path, tampered_lines.join("\n")).unwrap();

    let replay_bad = Command::new(&cli_bin2)
        .arg("replay")
        .arg(&tampered_path)
        .arg("--verify")
        .arg("--fixtures")
        .arg(&fdir)
        .output()
        .expect("run kite-cli replay on tampered recipe");
    assert!(
        !replay_bad.status.success(),
        "tampered recipe must fail replay --verify"
    );

    // Recipe containing an external docking step -> PARTIALLY_VERIFIED (exit 0 without --strict, fail with --strict)
    let partial_path = art_guard.0.join("partial_external.jsonl");
    let external_step = serde_json::json!({
        "seq": 99,
        "timestamp_ms": 1_700_000_000_000_u64,
        "actor": "agent",
        "action": "kite_dock",
        "params": { "complex_id": "2HYY" },
        "output_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
    });
    fs::write(
        &partial_path,
        format!("{}\n{}\n", raw_recipe.trim_end(), external_step),
    )
    .unwrap();

    let replay_partial = Command::new(&cli_bin2)
        .arg("replay")
        .arg(&partial_path)
        .arg("--verify")
        .arg("--fixtures")
        .arg(&fdir)
        .output()
        .expect("run replay --verify on partial recipe");
    assert!(
        replay_partial.status.success(),
        "non-strict replay with skipped external tool should exit 0: stderr={} stdout={}",
        String::from_utf8_lossy(&replay_partial.stderr),
        String::from_utf8_lossy(&replay_partial.stdout)
    );
    let partial_json: Value = serde_json::from_slice(&replay_partial.stdout).expect("partial JSON");
    assert_eq!(partial_json["status"], "PARTIALLY_VERIFIED");

    let replay_strict = Command::new(&cli_bin2)
        .arg("replay")
        .arg(&partial_path)
        .arg("--verify")
        .arg("--strict")
        .arg("--fixtures")
        .arg(&fdir)
        .output()
        .expect("run replay --verify --strict on partial recipe");
    assert!(
        !replay_strict.status.success(),
        "strict replay must fail when any external tool is skipped"
    );
    let strict_json: Value = serde_json::from_slice(&replay_strict.stdout).expect("strict JSON");
    assert_eq!(strict_json["status"], "FAILED");
    assert_eq!(strict_json["ok"], false);

    let _ = daemon.shutdown().await;
}
