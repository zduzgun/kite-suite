use crate::profile::{OutputPoses, Profile};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const MAX_JOBS: usize = 4;
const CPU_PER_JOB: usize = 4;
const USAGE: &str = "kite batch [--mode hop|cruise|soar|apex] [--jobs N] [--output-poses N|all] MANIFEST.json NEW_OUTPUT_DIR";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    id: String,
    receptor: PathBuf,
    ligand: PathBuf,
    box_json: PathBuf,
}

#[derive(Serialize)]
struct ResultRow<'a> {
    id: &'a str,
    success: bool,
    exit_code: Option<i32>,
    elapsed_seconds: f64,
    error: Option<String>,
}

pub(crate) fn help() {
    println!("Usage: {USAGE}");
    println!("Run independent CPU docking processes. Up to four jobs, with up to four CPU workers per job.");
    println!("Manifest: a JSON array of jobs with id, receptor, ligand and box_json. The box_json key accepts a JSON pocket or a TXT pocket. Relative input paths are resolved against the manifest directory.");
    println!("Choose a new output directory. Each case uses its own subdirectory. See logs/ and batch_summary.json for errors.");
}

pub(crate) fn run(args: &[OsString]) -> Result<(), String> {
    let mut profile = None;
    let mut output_poses = None;
    let mut requested_jobs = None;
    let mut positional = Vec::new();
    let mut remaining = args.iter();
    while let Some(arg) = remaining.next() {
        match arg.to_str() {
            Some("--mode") if profile.is_none() => {
                profile = Some(Profile::parse(remaining.next().ok_or("missing --mode value")?)?);
            }
            Some("--jobs") if requested_jobs.is_none() => {
                let value = remaining.next().and_then(|value| value.to_str())
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|value| (1..=MAX_JOBS).contains(value))
                    .ok_or("--jobs must be an integer from 1 to 4")?;
                requested_jobs = Some(value);
            }
            Some("--output-poses") if output_poses.is_none() => {
                output_poses = Some(OutputPoses::parse(remaining.next().ok_or("missing --output-poses value")?)?);
            }
            Some(value) if value.starts_with('-') => return Err(format!("unexpected or repeated batch option {value}")),
            _ => positional.push(Path::new(arg)),
        }
    }
    let [manifest, out] = positional.as_slice() else { return Err(format!("Usage: {USAGE}")) };
    let profile = profile.unwrap_or_default();
    let poses = match output_poses.unwrap_or_default() {
        OutputPoses::Top(count) => count.to_string(),
        OutputPoses::All => "all".to_owned(),
    };

    let available = crate::resources::cpu_workers(100);
    let threads = available.min(CPU_PER_JOB);
    let limit = (available / threads).min(MAX_JOBS);
    let jobs = requested_jobs.unwrap_or(limit);
    if jobs > limit {
        return Err(format!("requested {jobs} jobs, but the CPU budget allows {limit} with {threads} workers per job"));
    }

    let manifest = manifest.canonicalize().map_err(|error| format!("manifest: {error}"))?;
    let mut cases: Vec<Job> = serde_json::from_slice(&fs::read(&manifest).map_err(|error| error.to_string())?)
        .map_err(|error| format!("invalid batch manifest: {error}"))?;
    if cases.is_empty() {
        return Err("batch manifest requires at least one case".into());
    }
    let root = manifest.parent().ok_or("manifest has no parent directory")?;
    let mut seen = HashSet::new();
    for case in &mut cases {
        if !valid_id(&case.id) || !seen.insert(case.id.to_ascii_lowercase()) {
            return Err(format!("invalid or duplicate case ID {:?}", case.id));
        }
        for (label, input) in [("receptor", &mut case.receptor), ("ligand", &mut case.ligand), ("box_json", &mut case.box_json)] {
            *input = root.join(&*input);
            if !input.is_file() {
                return Err(format!("{}: {label} is not a file: {}", case.id, input.display()));
            }
        }
    }

    let exe = std::env::current_exe().map_err(|error| error.to_string())?;
    fs::create_dir(out).map_err(|error| format!("cannot create new output directory {}: {error}", out.display()))?;
    fs::create_dir(out.join("logs")).map_err(|error| format!("cannot create log directory: {error}"))?;
    let jobs = jobs.min(cases.len());
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    let rows = std::thread::scope(|scope| {
        let mut workers = Vec::with_capacity(jobs);
        for _ in 0..jobs {
            let cases = &cases;
            let exe = &exe;
            let next = &next;
            let poses = &poses;
            workers.push(scope.spawn(move || {
                let mut results = Vec::new();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = cases.get(index) else { break };
                    let result = dock_case(exe, case, out, profile.name(), poses, threads);
                    eprintln!("[{}/{}] {} {}", index + 1, cases.len(), case.id,
                              if result.success { "complete" } else { "failed" });
                    results.push((index, result));
                }
                results
            }));
        }
        let mut rows = Vec::with_capacity(cases.len());
        for worker in workers {
            rows.extend(worker.join().map_err(|_| "batch worker panicked")?);
        }
        rows.sort_by_key(|(index, _)| *index);
        Ok::<_, String>(rows.into_iter().map(|(_, row)| row).collect::<Vec<_>>())
    })?;
    let failed = rows.iter().filter(|row| !row.success).count();
    let summary = serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"), "mode": profile.name(), "device": "cpu",
        "jobs": jobs, "cpu_workers_per_job": threads, "elapsed_seconds": start.elapsed().as_secs_f64(),
        "completed": rows.len() - failed, "failed": failed, "cases": rows,
    });
    let tmp = out.join("batch_summary.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(&summary).map_err(|error| error.to_string())?)
        .and_then(|_| fs::rename(&tmp, out.join("batch_summary.json")))
        .map_err(|error| format!("cannot save batch summary: {error}"))?;
    if failed > 0 {
        return Err(format!("{failed} case(s) failed. See {}", out.join("batch_summary.json").display()));
    }
    Ok(())
}

fn valid_id(id: &str) -> bool {
    let reserved = ["logs", "con", "prn", "aux", "nul", "com0", "com1", "com2", "com3", "com4",
                    "com5", "com6", "com7", "com8", "com9", "lpt0", "lpt1", "lpt2", "lpt3",
                    "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9"];
    !reserved.iter().any(|name| id.eq_ignore_ascii_case(name))
        && (1..=64).contains(&id.len())
        && id.as_bytes()[0].is_ascii_alphanumeric()
        && id.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn dock_case<'a>(
    exe: &Path, case: &'a Job, out: &Path, mode: &str, poses: &str, threads: usize,
) -> ResultRow<'a> {
    let start = Instant::now();
    let result = (|| {
        let log = File::create(out.join("logs").join(format!("{}.log", case.id)))?;
        let stderr = log.try_clone()?;
        Command::new(exe)
            .args(["dock", "--mode", mode, "--device", "cpu", "--resources", "100", "--output-poses", poses])
            .args([case.receptor.as_os_str(), case.ligand.as_os_str(), case.box_json.as_os_str()])
            .arg(out.join(&case.id))
            .env("RAYON_NUM_THREADS", threads.to_string())
            .stdin(Stdio::null())
            .stdout(log)
            .stderr(stderr)
            .status()
    })();
    let (success, exit_code, error) = match result {
        Ok(status) => (status.success(), status.code(), (!status.success()).then(|| status.to_string())),
        Err(error) => (false, None, Some(error.to_string())),
    };
    ResultRow { id: &case.id, success, exit_code, elapsed_seconds: start.elapsed().as_secs_f64(), error }
}
