// SPDX-License-Identifier: Apache-2.0
//! Command-line interface for inspecting KITE Studio fixtures, benchmarking `kite-proto`, and running `kite-studiod`.

mod client;
mod ctl;
mod mcp;
mod replay;

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use kite_proto::{decode_frame, encode_frame, FrameKind};
use kite_studio_core::{current_epoch_ms, StudioCore};
use kite_studiod::agent::{
    headless_session_file_path, live_session_file_path, remove_agent_session_file_if_owned,
    write_agent_session_file,
};
use kite_studiod::{bind_and_serve, bind_and_serve_with_assets, dir_asset_resolver};

use crate::client::{resolve_fixtures_dir, ClientOptions, SessionPreference};

const DEFAULT_SERVE_PORT: u16 = 47821;
const BENCH_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

fn print_usage() {
    eprintln!(
        "Usage:\n  \
         kite-cli inspect <fixtures_dir>\n  \
         kite-cli diagram-2d <fixtures_dir> <complex_id>\n  \
         kite-cli bench-proto\n  \
         kite-cli serve <fixtures_dir> [port] [--web-dir <dist_dir>] [--enable-ai-bridge] [--allow-root <dir>...]\n  \
         kite-cli daemon-headless [--fixtures <dir>] [--allow-root <dir>...] [--artifact-dir <dir>] [--idle-mins N]\n  \
         kite-cli mcp [--session auto|live|headless] [--allow-root <dir>...] [--fixtures <dir>] [--artifact-dir <dir>]\n  \
         kite-cli ctl [global-flags] <command> [args...]\n  \
         kite-cli replay <recipe.kite.jsonl> [--verify] [--strict] [--fixtures <dir>]"
    );
}

fn cmd_inspect(fixtures_dir: PathBuf) -> Result<(), String> {
    if !fixtures_dir.is_dir() {
        return Err(format!(
            "fixtures directory does not exist: {}",
            fixtures_dir.display()
        ));
    }
    let core = StudioCore::new(fixtures_dir);
    let json = core
        .inspect_json()
        .map_err(|err| format!("failed to inspect fixtures: {err}"))?;
    println!("{json}");
    Ok(())
}

fn cmd_diagram_2d(fixtures_dir: PathBuf, complex_id: String) -> Result<(), String> {
    if !fixtures_dir.is_dir() {
        return Err(format!(
            "fixtures directory does not exist: {}",
            fixtures_dir.display()
        ));
    }
    let core = StudioCore::new(fixtures_dir);
    let json = core
        .interaction_diagram_2d_json(&complex_id)
        .map_err(|err| format!("failed to build 2D diagram for {complex_id}: {err}"))?;
    println!("{json}");
    Ok(())
}

fn cmd_bench_proto() -> Result<(), String> {
    let mut payload = vec![0u8; BENCH_PAYLOAD_BYTES];
    for (i, slot) in payload.iter_mut().enumerate() {
        *slot = ((i.wrapping_mul(31) ^ (i >> 7)).wrapping_add(0xA5)) as u8;
    }

    // Warmup iteration
    let warm_frame = encode_frame(FrameKind::BenchBlob, 0, BENCH_PAYLOAD_BYTES as u32, &payload);
    let (warm_hdr, warm_body) =
        decode_frame(&warm_frame).map_err(|e| format!("warmup decode failed: {e}"))?;
    black_box((warm_hdr, warm_body.len()));

    // Measured single-shot 4 MiB encode + decode
    let t_enc_start = Instant::now();
    let frame = encode_frame(
        FrameKind::BenchBlob,
        1,
        BENCH_PAYLOAD_BYTES as u32,
        black_box(&payload),
    );
    let encode_us = t_enc_start.elapsed().as_micros();

    let t_dec_start = Instant::now();
    let (header, decoded) =
        decode_frame(black_box(&frame)).map_err(|e| format!("decode failed: {e}"))?;
    let decode_us = t_dec_start.elapsed().as_micros();
    black_box((header.checksum, decoded.len()));

    // 10-iteration steady-state average
    const ITERS: u128 = 10;
    let mut total_enc_ns: u128 = 0;
    let mut total_dec_ns: u128 = 0;
    for iter in 0..ITERS {
        let t0 = Instant::now();
        let f = encode_frame(
            FrameKind::BenchBlob,
            iter as u64 + 2,
            BENCH_PAYLOAD_BYTES as u32,
            black_box(&payload),
        );
        total_enc_ns += t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let (h, body) = decode_frame(black_box(&f)).map_err(|e| format!("decode failed: {e}"))?;
        total_dec_ns += t1.elapsed().as_nanos();
        black_box((h.request_id, body.len()));
    }

    let avg_encode_us = (total_enc_ns / ITERS) as f64 / 1000.0;
    let avg_decode_us = (total_dec_ns / ITERS) as f64 / 1000.0;
    let total_us = encode_us + decode_us;

    println!(
        "{{\n  \
         \"payload_bytes\": {BENCH_PAYLOAD_BYTES},\n  \
         \"frame_bytes\": {},\n  \
         \"checksum_hex\": \"{:#010x}\",\n  \
         \"single_encode_us\": {encode_us},\n  \
         \"single_decode_us\": {decode_us},\n  \
         \"single_total_us\": {total_us},\n  \
         \"avg_10_encode_us\": {avg_encode_us:.2},\n  \
         \"avg_10_decode_us\": {avg_decode_us:.2},\n  \
         \"avg_10_total_us\": {:.2}\n\
         }}",
        frame.len(),
        header.checksum,
        avg_encode_us + avg_decode_us
    );
    Ok(())
}

async fn cmd_serve(
    fixtures_dir: PathBuf,
    port: u16,
    web_dir: Option<PathBuf>,
    enable_ai_bridge: bool,
    allow_roots: Vec<PathBuf>,
) -> Result<(), String> {
    if !fixtures_dir.is_dir() {
        return Err(format!(
            "fixtures directory does not exist: {}",
            fixtures_dir.display()
        ));
    }
    let static_assets = if let Some(dir) = web_dir {
        if !dir.is_dir() {
            return Err(format!(
                "web frontend directory does not exist: {}",
                dir.display()
            ));
        }
        Some(dir_asset_resolver(dir))
    } else {
        None
    };

    let core = StudioCore::new(fixtures_dir);
    let has_web = static_assets.is_some();
    let daemon = if let Some(resolver) = static_assets {
        bind_and_serve_with_assets(core, port, Some(resolver)).await
    } else {
        bind_and_serve(core, port).await
    }
    .map_err(|e| format!("failed to bind kite-studiod on 127.0.0.1:{port}: {e}"))?;

    let _session_guard = if enable_ai_bridge {
        let record = daemon.enable_agent_bridge("live-browser", None, &allow_roots);
        let sess_path = live_session_file_path();
        write_agent_session_file(&sess_path, &record)?;
        println!("AGENT_TOKEN={}", record.agent_token);
        println!("SESSION_FILE={}", sess_path.display());
        println!("AI_BRIDGE=enabled");
        Some(OwnedSessionFileCleanup(sess_path))
    } else {
        println!("AI_BRIDGE=disabled");
        None
    };

    println!("URL={}", daemon.base_url());
    println!("WS_URL={}", daemon.ws_url());
    println!("TOKEN={}", daemon.token);
    if has_web {
        println!("BROWSER_URL={}", daemon.browser_studio_url(None, false));
    }
    let _ = io::stdout().flush();

    daemon
        .wait()
        .await
        .map_err(|e| format!("daemon exited with error: {e}"))
}

struct OwnedSessionFileCleanup(PathBuf);

impl Drop for OwnedSessionFileCleanup {
    fn drop(&mut self) {
        remove_agent_session_file_if_owned(&self.0);
    }
}

async fn cmd_daemon_headless(raw_args: &[String]) -> Result<(), String> {
    let mut fixtures_arg: Option<PathBuf> = None;
    let mut allow_roots = crate::client::default_cli_roots();
    let mut artifact_dir: Option<PathBuf> = None;
    let mut idle_mins: u64 = env::var("KITE_HEADLESS_IDLE_MINS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(30)
        .max(1);

    let mut idx = 0usize;
    while idx < raw_args.len() {
        match raw_args[idx].as_str() {
            "--fixtures" => {
                idx += 1;
                let dir = raw_args
                    .get(idx)
                    .ok_or_else(|| "--fixtures requires a directory path".to_string())?;
                fixtures_arg = Some(PathBuf::from(dir));
            }
            "--allow-root" => {
                idx += 1;
                let dir = raw_args
                    .get(idx)
                    .ok_or_else(|| "--allow-root requires a directory path".to_string())?;
                if let Ok(canon) = fs::canonicalize(dir) {
                    if !allow_roots.contains(&canon) {
                        allow_roots.push(canon);
                    }
                }
            }
            "--artifact-dir" => {
                idx += 1;
                let dir = raw_args
                    .get(idx)
                    .ok_or_else(|| "--artifact-dir requires a directory path".to_string())?;
                artifact_dir = Some(PathBuf::from(dir));
            }
            "--idle-mins" => {
                idx += 1;
                idle_mins = raw_args
                    .get(idx)
                    .ok_or_else(|| "--idle-mins requires a number".to_string())?
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --idle-mins: {e}"))?
                    .max(1);
            }
            other => return Err(format!("unknown daemon-headless flag '{other}'")),
        }
        idx += 1;
    }

    let fixtures_dir = resolve_fixtures_dir(fixtures_arg.as_deref());
    let core = StudioCore::new(fixtures_dir);
    let daemon = bind_and_serve(core, 0)
        .await
        .map_err(|e| format!("failed to start headless daemon: {e}"))?;
    let record = daemon.enable_agent_bridge("headless-daemon", artifact_dir, &allow_roots);
    let sess_path = headless_session_file_path();
    write_agent_session_file(&sess_path, &record)?;
    let _cleanup = OwnedSessionFileCleanup(sess_path);

    let idle_ms = idle_mins.saturating_mul(60_000);
    let mut tick = tokio::time::interval(Duration::from_secs(15));
    tick.tick().await;

    loop {
        tick.tick().await;
        let now = current_epoch_ms();
        let last = daemon.last_agent_activity_ms();
        if now.saturating_sub(last) >= idle_ms {
            break;
        }
    }

    let _ = daemon.shutdown().await;
    Ok(())
}

fn parse_mcp_options(raw_args: &[String]) -> Result<ClientOptions, String> {
    let mut opts = ClientOptions::default();
    let mut idx = 0usize;
    while idx < raw_args.len() {
        match raw_args[idx].as_str() {
            "--session" => {
                idx += 1;
                let v = raw_args
                    .get(idx)
                    .ok_or_else(|| "--session requires auto|live|headless".to_string())?;
                opts.session_pref = SessionPreference::from_str_opt(Some(v))?;
            }
            "--allow-root" => {
                idx += 1;
                let dir = raw_args
                    .get(idx)
                    .ok_or_else(|| "--allow-root requires a directory path".to_string())?;
                let canon = fs::canonicalize(dir)
                    .map_err(|e| format!("invalid --allow-root '{dir}': {e}"))?;
                if !opts.allow_roots.contains(&canon) {
                    opts.allow_roots.push(canon);
                }
            }
            "--fixtures" => {
                idx += 1;
                let dir = raw_args
                    .get(idx)
                    .ok_or_else(|| "--fixtures requires a directory path".to_string())?;
                opts.fixtures_dir = Some(PathBuf::from(dir));
            }
            "--artifact-dir" => {
                idx += 1;
                let dir = raw_args
                    .get(idx)
                    .ok_or_else(|| "--artifact-dir requires a directory path".to_string())?;
                opts.artifact_dir = Some(PathBuf::from(dir));
            }
            other => return Err(format!("unknown mcp flag '{other}'")),
        }
        idx += 1;
    }
    Ok(opts)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return if args.is_empty() {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
    }

    let result = match args[0].as_str() {
        "inspect" => {
            if args.len() != 2 {
                print_usage();
                return ExitCode::from(2);
            }
            cmd_inspect(PathBuf::from(&args[1]))
        }
        "diagram-2d" => {
            if args.len() != 3 {
                print_usage();
                return ExitCode::from(2);
            }
            cmd_diagram_2d(PathBuf::from(&args[1]), args[2].clone())
        }
        "bench-proto" => {
            if args.len() != 1 {
                print_usage();
                return ExitCode::from(2);
            }
            cmd_bench_proto()
        }
        "serve" => {
            if args.len() < 2 {
                print_usage();
                return ExitCode::from(2);
            }
            let fixtures_dir = PathBuf::from(&args[1]);
            let mut port: Option<u16> = None;
            let mut web_dir: Option<PathBuf> = None;
            let mut enable_ai_bridge = false;
            let mut allow_roots = crate::client::default_cli_roots();
            let mut idx = 2;
            while idx < args.len() {
                let arg = args[idx].as_str();
                if arg == "--web-dir" {
                    idx += 1;
                    if idx >= args.len() {
                        eprintln!("error: --web-dir requires a directory path");
                        return ExitCode::from(2);
                    }
                    web_dir = Some(PathBuf::from(&args[idx]));
                } else if let Some(val) = arg.strip_prefix("--web-dir=") {
                    if val.is_empty() {
                        eprintln!("error: --web-dir requires a directory path");
                        return ExitCode::from(2);
                    }
                    web_dir = Some(PathBuf::from(val));
                } else if arg == "--enable-ai-bridge" {
                    enable_ai_bridge = true;
                } else if arg == "--allow-root" {
                    idx += 1;
                    if idx >= args.len() {
                        eprintln!("error: --allow-root requires a directory path");
                        return ExitCode::from(2);
                    }
                    if let Ok(canon) = fs::canonicalize(&args[idx]) {
                        if !allow_roots.contains(&canon) {
                            allow_roots.push(canon);
                        }
                    }
                } else if !arg.starts_with('-') && port.is_none() {
                    match arg.parse::<u16>() {
                        Ok(p) => port = Some(p),
                        Err(_) => {
                            eprintln!("error: invalid port number: {arg}");
                            return ExitCode::from(2);
                        }
                    }
                } else {
                    eprintln!("error: unexpected argument for serve: {arg}");
                    print_usage();
                    return ExitCode::from(2);
                }
                idx += 1;
            }
            cmd_serve(
                fixtures_dir,
                port.unwrap_or(DEFAULT_SERVE_PORT),
                web_dir,
                enable_ai_bridge,
                allow_roots,
            )
            .await
        }
        "daemon-headless" => cmd_daemon_headless(&args[1..]).await,
        "mcp" => match parse_mcp_options(&args[1..]) {
            Ok(opts) => mcp::run_mcp_server(opts).await,
            Err(e) => Err(e),
        },
        "ctl" => ctl::run_ctl(&args[1..]).await,
        "replay" => replay::cmd_replay(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand '{other}'");
            print_usage();
            return ExitCode::from(2);
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
