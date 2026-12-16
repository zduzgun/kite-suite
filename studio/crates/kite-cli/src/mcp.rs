//! MCP (`stdio`) JSON-RPC 2.0 server (`kite-cli mcp`).
//!
//! Uses newline-delimited UTF-8 JSON-RPC 2.0 on `stdin`/`stdout` (zero `stdout` pollution).

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use kite_studiod::agent::agent_tool_definitions;
use serde_json::{json, Value};
use tokio::sync::Mutex;

use crate::client::{call_with_optional_upload, connect_or_spawn, ClientOptions};

pub async fn run_mcp_server(opts: ClientOptions) -> Result<(), String> {
    let stdout_lock = Arc::new(Mutex::new(()));
    let opts = Arc::new(opts);

    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let reader_handle = std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut locked = stdin.lock();
        let mut buf = String::new();
        let mut first = true;
        loop {
            buf.clear();
            match locked.read_line(&mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    let trimmed_bom = if first {
                        first = false;
                        buf.trim_start_matches('\u{feff}')
                    } else {
                        buf.as_str()
                    };
                    let trimmed = trimmed_bom.trim();
                    if !trimmed.is_empty() && line_tx.send(trimmed.to_string()).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    eprintln!("kite-cli mcp stdin read error: {err}");
                    break;
                }
            }
        }
    });

    while let Some(line) = line_rx.recv().await {
        let parsed: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(err) => {
                let err_resp = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": {
                        "code": -32700,
                        "message": format!("Parse error: {err}"),
                    }
                });
                write_stdout_json_line(&stdout_lock, &err_resp).await;
                continue;
            }
        };

        if let Some(arr) = parsed.as_array() {
            let mut batch_replies = Vec::new();
            for item in arr {
                if let Some(resp) = handle_single_rpc(item, &opts).await {
                    batch_replies.push(resp);
                }
            }
            if !batch_replies.is_empty() {
                write_stdout_json_line(&stdout_lock, &Value::Array(batch_replies)).await;
            }
        } else if let Some(resp) = handle_single_rpc(&parsed, &opts).await {
            write_stdout_json_line(&stdout_lock, &resp).await;
        }
    }

    let _ = reader_handle.join();
    Ok(())
}

async fn write_stdout_json_line(lock: &Mutex<()>, payload: &Value) {
    let _guard = lock.lock().await;
    if let Ok(line) = serde_json::to_string(payload) {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

async fn handle_single_rpc(msg: &Value, opts: &ClientOptions) -> Option<Value> {
    let id = msg.get("id").cloned();
    let method = match msg.get("method").and_then(|v| v.as_str()) {
        Some(m) => m,
        None => {
            return id.map(|req_id| {
                json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: missing string 'method'",
                    }
                })
            });
        }
    };

    // Notifications (no 'id') produce no JSON-RPC response.
    let req_id = id?;
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    let reply = match method {
        "initialize" => {
            let requested = params
                .get("protocolVersion")
                .and_then(|v| v.as_str())
                .unwrap_or("2024-11-05");
            let protocol_version = match requested {
                "2024-11-05" | "2025-03-26" | "2025-06-18" => requested,
                _ => "2024-11-05",
            };
            json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": protocol_version,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "kite-studio",
                        "version": env!("CARGO_PKG_VERSION"),
                    },
                    "instructions": "KITE Studio scientific docking, structure analysis, WebGPU/Blender figure rendering, and MD trajectory workspace bridge. Replies are strictly compact; use kite_export for bulk CSV/SDF/PDBQT/SVG/recipe outputs."
                }
            })
        }
        "ping" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {}
        }),
        "tools/list" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "tools": agent_tool_definitions(),
            }
        }),
        "resources/list" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": { "resources": [] }
        }),
        "prompts/list" => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": { "prompts": [] }
        }),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) else {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: tools/call requires non-empty string 'name'",
                    }
                }));
            };
            let arguments = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return Some(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "Invalid params: 'arguments' must be a JSON object",
                    }
                }));
            }

            let conn = match connect_or_spawn(opts).await {
                Ok(c) => c,
                Err(err) => {
                    let payload = json!({
                        "error": {
                            "code": "SESSION_LOST",
                            "message": err,
                        }
                    });
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": payload.to_string() }],
                            "isError": true,
                        }
                    }));
                }
            };

            match call_with_optional_upload(&conn, name, arguments, &opts.allow_roots, false).await {
                Ok((status, val)) => {
                    let is_err = status >= 400 || val.get("error").is_some();
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": val.to_string() }],
                            "structuredContent": val,
                            "isError": is_err,
                        }
                    })
                }
                Err(err) => {
                    let payload = json!({
                        "error": {
                            "code": "INTERNAL_ERROR",
                            "message": err,
                        }
                    });
                    json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{ "type": "text", "text": payload.to_string() }],
                            "isError": true,
                        }
                    })
                }
            }
        }
        other => json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {other}"),
            }
        }),
    };

    Some(reply)
}
