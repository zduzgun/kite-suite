//! Docking, Boltz-2 GPU Affinity rescoring, job lifecycle, and pose paging agent tools.

use std::fs;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::http::StatusCode;
use kite_proto::{
    AffinityConfig, ApexRescoreRequest, BatchDockingSpec, BatchRescoreTopRequest, DockingJobSpec,
    GridBox, InlineFilePayload, KiteErrorCode, MultiProteinBatchSpec, MultiProteinTargetSpec,
    PrepConfig, ProvenanceActor, StructuredError,
};
use serde_json::{json, Value};

use crate::agent::convert::{
    contains_forbidden_override_keys, forbidden_override_response, parse_and_validate_affinity,
    parse_pipeline, parse_profile, parse_scoring, resolve_box_or_auto,
};
use crate::agent::jobs::{AgentJobPayload, CreateJobOutcome};
use crate::agent::{
    arg_str, bad_req, req_str, validate_allowed_read_path, AgentBroker, MAX_AGENT_TEXT_FILE_BYTES,
};

pub(crate) async fn tool_dock(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    if let Some(forbidden) = contains_forbidden_override_keys(&args) {
        return Err(forbidden_override_response(forbidden));
    }

    let idempotency_key = arg_str(&args, "idempotency_key").map(|s| s.to_string());

    let profile = parse_profile(arg_str(&args, "profile").unwrap_or("apex"))?;
    let default_pipeline = if profile == kite_proto::KiteProfile::ApexPlus {
        "dock"
    } else {
        "vina"
    };
    let pipeline = parse_pipeline(arg_str(&args, "pipeline").unwrap_or(default_pipeline))?;
    let scoring = parse_scoring(arg_str(&args, "scoring").unwrap_or("vinardo"))?;
    let roots = broker.allowed_roots();
    let affinity = parse_and_validate_affinity(args.get("affinity"), &roots)?;

    let exhaustiveness = args
        .get("exhaustiveness")
        .and_then(|v| v.as_u64())
        .unwrap_or(8) as u32;
    let num_modes = args
        .get("num_modes")
        .and_then(|v| v.as_u64())
        .unwrap_or(10) as u32;
    let seed = args.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    let ligand_id = arg_str(&args, "ligand_id").map(|s| s.to_string());
    let ligand_ids: Vec<String> = args
        .get("ligand_ids")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let mut multi_targets: Vec<MultiProteinTargetSpec> = Vec::new();
    if let Some(arr) = args.get("targets").and_then(|v| v.as_array()) {
        for entry in arr {
            if let Some(cid) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let cached = broker.core.get_cached_grid_box(cid);
                let box_mode = if cached.is_some() {
                    Some("custom".to_string())
                } else {
                    Some("auto".to_string())
                };
                multi_targets.push(MultiProteinTargetSpec {
                    complex_id: cid.to_string(),
                    grid_box: cached,
                    box_mode,
                    padding_angstrom: Some(4.0),
                    prep: None,
                    ligand_ids: None,
                });
            } else if let Some(obj) = entry.as_object() {
                let cid = obj
                    .get("complex_id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        bad_req("targets", "Each target object requires a non-empty complex_id")
                    })?
                    .to_string();
                let explicit_mode = obj
                    .get("box_mode")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty());
                let padding = obj
                    .get("padding_angstrom")
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32);
                let explicit_box = match obj.get("grid_box").filter(|v| !v.is_null()) {
                    Some(bv) => Some(
                        serde_json::from_value::<GridBox>(bv.clone())
                            .map_err(|e| bad_req("targets.grid_box", format!("Invalid grid_box for {cid}: {e}")))?,
                    ),
                    None => None,
                };
                let (grid_box, box_mode) = if let Some(gb) = explicit_box {
                    (Some(gb), Some("custom".to_string()))
                } else if matches!(explicit_mode.as_deref(), Some("auto" | "blind")) {
                    (None, explicit_mode)
                } else if let Some(cached) = broker.core.get_cached_grid_box(&cid) {
                    (Some(cached), Some("custom".to_string()))
                } else {
                    (None, explicit_mode.or_else(|| Some("auto".to_string())))
                };
                let target_ligand_ids: Option<Vec<String>> = obj
                    .get("ligand_ids")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                            .filter(|s| !s.is_empty())
                            .collect::<Vec<_>>()
                    })
                    .filter(|v| !v.is_empty());
                multi_targets.push(MultiProteinTargetSpec {
                    complex_id: cid,
                    grid_box,
                    box_mode,
                    padding_angstrom: padding.or(Some(4.0)),
                    prep: None,
                    ligand_ids: target_ligand_ids,
                });
            }
        }
    } else if let Some(arr) = args.get("complex_ids").and_then(|v| v.as_array()) {
        for entry in arr {
            if let Some(cid) = entry.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                let cached = broker.core.get_cached_grid_box(cid);
                let box_mode = if cached.is_some() {
                    Some("custom".to_string())
                } else {
                    Some("auto".to_string())
                };
                multi_targets.push(MultiProteinTargetSpec {
                    complex_id: cid.to_string(),
                    grid_box: cached,
                    box_mode,
                    padding_angstrom: Some(4.0),
                    prep: None,
                    ligand_ids: None,
                });
            }
        }
    }

    if !multi_targets.is_empty() {
        let wait_secs = args
            .get("wait_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(25)
            .min(60);
        let mut resolved_ligands = ligand_ids.clone();
        if resolved_ligands.is_empty() {
            if let Some(ref lid) = ligand_id {
                resolved_ligands.push(lid.clone());
            } else {
                resolved_ligands = broker
                    .core
                    .list_ligands()
                    .into_iter()
                    .map(|l| l.ligand_id)
                    .collect();
            }
        }
        if resolved_ligands.is_empty() {
            return Err(bad_req(
                "ligand_ids",
                "No ligands are loaded in the screening library. Call kite_add_ligands with a directory or .sdf/.mol2 file first.",
            ));
        }

        let total_pairs = multi_targets.len().saturating_mul(resolved_ligands.len());
        let mut spec = MultiProteinBatchSpec {
            targets: multi_targets,
            ligand_ids: resolved_ligands,
            pipeline,
            num_modes,
            exhaustiveness,
            seed,
            profile,
            parallel_jobs: args
                .get("parallel_jobs")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32),
            prep: PrepConfig::default(),
            affinity,
            idempotency_key: idempotency_key.clone(),
            ..Default::default()
        };
        spec.scoring.scoring_function = scoring;
        spec.execution.kite_bin_path = None;
        spec.execution.vina_bin_path = None;
        spec.execution.timeout_secs = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| (total_pairs as u64).saturating_mul(180))
            .clamp(600, 14400);

        let job = match broker
            .create_job("multi_protein_batch", idempotency_key.as_deref())
            .await
        {
            CreateJobOutcome::Created(j) => j,
            CreateJobOutcome::Existing(existing) => {
                return Ok(broker.format_job_response(&existing, 0, 15))
            }
            CreateJobOutcome::TooManyRunning => return Err(AgentBroker::too_many_jobs_error()),
        };

        let core = Arc::clone(&broker.core);
        let job_bg = Arc::clone(&job);
        let ui_relay = Arc::clone(&broker.ui_relay);
        tokio::spawn(async move {
            let core_run = Arc::clone(&core);
            let job_inner = Arc::clone(&job_bg);
            let ui_prog = Arc::clone(&ui_relay);
            let res = tokio::task::spawn_blocking(move || {
                core_run.run_multi_protein_batch_docking(spec, move |ev| {
                    if let Ok(mut guard) = job_inner.cancel_batch_id.write() {
                        *guard = Some(ev.matrix_id.clone());
                    }
                    let pct = (ev.completed_pairs * 100)
                        .checked_div(ev.total_pairs)
                        .unwrap_or(0) as u64;
                    job_inner.progress_pct.store(pct, Ordering::Relaxed);
                    if let Ok(mut st) = job_inner.stage.write() {
                        *st = format!(
                            "{}/{} proteins · {}/{} pairs ({})",
                            ev.completed_targets,
                            ev.total_targets,
                            ev.completed_pairs,
                            ev.total_pairs,
                            ev.current_complex_id
                        );
                    }
                    ui_prog.notify_ui("sync_multi_protein_progress", json!({ "event": &ev }));
                })
            })
            .await;
            match res {
                Ok(Ok(report)) => {
                    let target_ids: Vec<&str> = report
                        .targets
                        .iter()
                        .map(|t| t.complex_id.as_str())
                        .collect();
                    core.append_provenance(
                        ProvenanceActor::Agent,
                        "kite_dock_multi_protein",
                        json!({
                            "matrix_id": report.matrix_id,
                            "targets": target_ids,
                            "total_targets": report.total_targets,
                            "total_ligands": report.total_ligands,
                            "completed_pairs": report.completed_pairs,
                            "failed_pairs": report.failed_pairs,
                            "seed": seed,
                        }),
                        None,
                        None,
                        Some(json!({
                            "top_hit": report.matrix_rows.first().map(|r| json!({
                                "ligand_id": r.ligand_id,
                                "best_complex_id": r.best_complex_id,
                                "best_affinity_kcal": r.best_affinity_kcal,
                                "selectivity_delta_kcal": r.selectivity_delta_kcal,
                            }))
                        })),
                    );
                    let mid = report.matrix_id.clone();
                    if job_bg.finish_completed(AgentJobPayload::MultiProteinBatch(mid)) {
                        ui_relay
                            .notify_ui("sync_multi_protein_result", json!({ "report": &report }));
                    }
                }
                Ok(Err(err)) => {
                    job_bg.finish_failed(err.to_structured_error());
                }
                Err(je) => {
                    job_bg.finish_failed(StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("Multi-protein batch worker failed: {je}"),
                        field: None,
                        detail: None,
                    });
                }
            }
            job_bg.notify.notify_waiters();
        });

        broker.wait_for_job(&job, wait_secs).await;
        return Ok(broker.format_job_response(&job, 0, 15));
    }

    let complex_id = req_str(&args, "complex_id")?.to_string();
    let gbox = resolve_box_or_auto(broker, &args, &complex_id)?;

    let is_batch = args.get("batch").and_then(|v| v.as_bool()).unwrap_or(false)
        || ligand_ids.len() > 1;
    let wait_secs = args
        .get("wait_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(if is_batch { 25 } else { 15 })
        .min(60);

    if is_batch {
        let mut spec = BatchDockingSpec {
            complex_id: complex_id.clone(),
            ligand_ids: ligand_ids.clone(),
            grid_box: gbox.clone(),
            prep: PrepConfig::default(),
            profile,
            pipeline,
            num_modes,
            exhaustiveness,
            seed,
            parallel_jobs: args
                .get("parallel_jobs")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32),
            affinity,
            idempotency_key: idempotency_key.clone(),
            ..Default::default()
        };
        spec.scoring.scoring_function = scoring;
        if spec.ligand_ids.is_empty() {
            spec.ligand_ids = broker
                .core
                .list_ligands()
                .into_iter()
                .map(|l| l.ligand_id)
                .collect();
        }
        if spec.ligand_ids.is_empty() {
            return Err(bad_req(
                "ligand_ids",
                "No ligands are loaded in the screening library. Call kite_add_ligands with a directory or .sdf/.mol2 file first.",
            ));
        }
        spec.execution.kite_bin_path = None;
        spec.execution.vina_bin_path = None;
        spec.execution.timeout_secs = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| (spec.ligand_ids.len() as u64).saturating_mul(180))
            .clamp(600, 7200);

        let job = match broker.create_job("batch", idempotency_key.as_deref()).await {
            CreateJobOutcome::Created(j) => j,
            CreateJobOutcome::Existing(existing) => {
                return Ok(broker.format_job_response(&existing, 0, 10))
            }
            CreateJobOutcome::TooManyRunning => return Err(AgentBroker::too_many_jobs_error()),
        };

        let core = Arc::clone(&broker.core);
        let job_bg = Arc::clone(&job);
        let ui_relay = Arc::clone(&broker.ui_relay);
        tokio::spawn(async move {
            let core_run = Arc::clone(&core);
            let job_inner = Arc::clone(&job_bg);
            let ui_prog = Arc::clone(&ui_relay);
            let res = tokio::task::spawn_blocking(move || {
                core_run.run_batch_docking(spec, move |ev| {
                    if let Ok(mut guard) = job_inner.cancel_batch_id.write() {
                        *guard = Some(ev.batch_id.clone());
                    }
                    let pct = (ev.completed_ligands * 100)
                        .checked_div(ev.total_ligands)
                        .unwrap_or(0) as u64;
                    job_inner.progress_pct.store(pct, Ordering::Relaxed);
                    if let Ok(mut st) = job_inner.stage.write() {
                        *st = format!("{}/{} ligands", ev.completed_ligands, ev.total_ligands);
                    }
                    ui_prog.notify_ui("sync_batch_progress", json!({ "event": &ev }));
                })
            })
            .await;
            match res {
                Ok(Ok(report)) => {
                    core.append_provenance(
                        ProvenanceActor::Agent,
                        "kite_dock_batch",
                        json!({
                            "complex_id": report.complex_id,
                            "batch_id": report.batch_id,
                            "completed_ligands": report.completed_ligands,
                            "boltz2_affinity_enabled": report.boltz2_affinity_enabled,
                            "seed": seed,
                        }),
                        None,
                        None,
                        Some(json!({ "best_affinity": report.results.first().and_then(|r| r.best_affinity_kcal) })),
                    );
                    let bid = report.batch_id.clone();
                    if job_bg.finish_completed(AgentJobPayload::Batch(bid)) {
                        ui_relay.notify_ui("sync_batch_result", json!({ "report": &report }));
                    }
                }
                Ok(Err(err)) => {
                    job_bg.finish_failed(err.to_structured_error());
                }
                Err(je) => {
                    job_bg.finish_failed(StructuredError {
                        code: KiteErrorCode::InternalError,
                        message: format!("Batch worker failed: {je}"),
                        field: None,
                        detail: None,
                    });
                }
            }
            job_bg.notify.notify_waiters();
        });

        broker.wait_for_job(&job, wait_secs).await;
        return Ok(broker.format_job_response(&job, 0, 10));
    }

    let mut spec = DockingJobSpec::with_defaults(complex_id.clone(), gbox);
    spec.ligand_id = ligand_id.or_else(|| ligand_ids.into_iter().next());
    spec.pipeline = pipeline;
    spec.scoring.scoring_function = scoring;
    spec.profile = profile;
    spec.exhaustiveness = exhaustiveness;
    spec.num_modes = num_modes;
    spec.seed = seed;
    spec.affinity = affinity;
    spec.execution.kite_bin_path = None;
    spec.execution.vina_bin_path = None;
    if let Some(t) = args.get("timeout_secs").and_then(|v| v.as_u64()) {
        spec.execution.timeout_secs = t.clamp(60, 7200);
    }

    let job = match broker.create_job("dock", idempotency_key.as_deref()).await {
        CreateJobOutcome::Created(j) => j,
        CreateJobOutcome::Existing(existing) => {
            return Ok(broker.format_job_response(&existing, 0, 5))
        }
        CreateJobOutcome::TooManyRunning => return Err(AgentBroker::too_many_jobs_error()),
    };
    let core = Arc::clone(&broker.core);
    let job_bg = Arc::clone(&job);
    let ui_relay = Arc::clone(&broker.ui_relay);
    tokio::spawn(async move {
        let core_run = Arc::clone(&core);
        let job_prog = Arc::clone(&job_bg);
        let res = tokio::task::spawn_blocking(move || {
            core_run.run_docking_job_with_progress(spec.clone(), move |ev| {
                job_prog
                    .progress_pct
                    .store(u64::from(ev.percent), Ordering::Relaxed);
                if let Ok(mut st) = job_prog.stage.write() {
                    *st = ev.stage;
                }
            })
        })
        .await;
        match res {
            Ok(Ok(run)) => {
                core.append_provenance(
                    ProvenanceActor::Agent,
                    "kite_dock",
                    json!({
                        "complex_id": run.complex_id,
                        "ligand_id": run.ligand_id,
                        "run_id": run.run_id,
                        "engine_mode": run.engine_mode,
                        "scoring": run.scoring_function,
                        "seed": run.seed,
                        "cpu_workers": run.cpu_workers,
                        "binary_version": run.binary_version,
                        "grid_box": run.grid_box,
                    }),
                    None,
                    None,
                    Some(json!({
                        "poses": run.poses.len(),
                        "top1_affinity_kcal": run.poses.first().map(|p| p.affinity_kcal),
                        "top1_cnn_score": run.top1_cnn_score,
                    })),
                );
                let sync_payload = core
                    .get_docking_run(run.run_id)
                    .map(|stored| json!({ "result": stored.result, "select_best_pose": true }))
                    .unwrap_or_else(|| json!({ "result": &run, "select_best_pose": true }));
                if job_bg.finish_completed(AgentJobPayload::Dock(Box::new(run))) {
                    ui_relay.notify_ui("sync_docking_result", sync_payload);
                }
            }
            Ok(Err(err)) => {
                job_bg.finish_failed(err.to_structured_error());
            }
            Err(je) => {
                job_bg.finish_failed(StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("Dock worker failed: {je}"),
                    field: None,
                    detail: None,
                });
            }
        }
        job_bg.notify.notify_waiters();
    });

    broker.wait_for_job(&job, wait_secs).await;
    Ok(broker.format_job_response(&job, 0, 5))
}

pub(crate) async fn tool_rescore(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    if let Some(forbidden) = contains_forbidden_override_keys(&args) {
        return Err(forbidden_override_response(forbidden));
    }

    let complex_id = req_str(&args, "complex_id")?.to_string();
    let run_id = args
        .get("run_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok());
    let ligand_id = arg_str(&args, "ligand_id").map(|s| s.to_string());
    let wait_secs = args
        .get("wait_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(20)
        .min(25);
    let roots = broker.allowed_roots();
    let affinity = parse_and_validate_affinity(args.get("affinity"), &roots)?.unwrap_or(
        AffinityConfig {
            enabled: true,
            ..AffinityConfig::default()
        },
    );

    let poses_file = if let Some(raw_path) = arg_str(&args, "poses_path") {
        let canon = validate_allowed_read_path(
            raw_path,
            &["sdf", "pdbqt", "mol2", "pdb"],
            MAX_AGENT_TEXT_FILE_BYTES,
            &roots,
        )
        .map_err(|e| (StatusCode::FORBIDDEN, e))?;
        let content = fs::read_to_string(&canon).map_err(|err| {
            (
                StatusCode::BAD_REQUEST,
                StructuredError {
                    code: KiteErrorCode::ParseError,
                    message: format!("Failed reading pose file as UTF-8: {err}"),
                    field: Some("poses_path".to_string()),
                    detail: None,
                },
            )
        })?;
        let filename = canon
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("poses.sdf")
            .to_string();
        Some(InlineFilePayload { filename, content })
    } else {
        None
    };

    let req = ApexRescoreRequest {
        complex_id: complex_id.clone(),
        run_id,
        ligand_id,
        poses_file,
        ligand_ref: None,
        affinity,
        prep: PrepConfig::default(),
        runtime: Default::default(),
        kite_bin_path: None,
    };

    let job = match broker.create_job("rescore", None).await {
        CreateJobOutcome::Created(j) => j,
        CreateJobOutcome::Existing(j) => j,
        CreateJobOutcome::TooManyRunning => return Err(AgentBroker::too_many_jobs_error()),
    };
    let core = Arc::clone(&broker.core);
    let job_bg = Arc::clone(&job);
    let ui_relay = Arc::clone(&broker.ui_relay);
    tokio::spawn(async move {
        let core_run = Arc::clone(&core);
        let job_inner = Arc::clone(&job_bg);
        let res = tokio::task::spawn_blocking(move || {
            core_run.run_apex_rescore_cancellable(req, Some(&job_inner.cancelled))
        })
        .await;
        match res {
            Ok(Ok(report)) => {
                if job_bg.cancelled.load(Ordering::Relaxed) {
                    job_bg.notify.notify_waiters();
                    return;
                }
                core.append_provenance(
                    ProvenanceActor::Agent,
                    "kite_rescore",
                    json!({
                        "complex_id": report.complex_id,
                        "source_run_id": report.source_run_id,
                        "n_poses_scored": report.summary.n_poses_scored,
                        "gpu_device": report.summary.gpu_device,
                    }),
                    None,
                    None,
                    Some(json!({ "best_s_rank": report.summary.best_s_rank })),
                );
                let sync_payload = report
                    .updated_run
                    .as_ref()
                    .map(|updated| json!({ "result": updated, "select_best_pose": false }));
                if job_bg.finish_completed(AgentJobPayload::Rescore(Box::new(report))) {
                    if let Some(payload) = sync_payload {
                        ui_relay.notify_ui("sync_docking_result", payload);
                    }
                }
            }
            Ok(Err(err)) => {
                job_bg.finish_failed(err.to_structured_error());
            }
            Err(je) => {
                job_bg.finish_failed(StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("Rescore worker failed: {je}"),
                    field: None,
                    detail: None,
                });
            }
        }
        job_bg.notify.notify_waiters();
    });

    broker.wait_for_job(&job, wait_secs).await;
    Ok(broker.format_job_response(&job, 0, 10))
}

pub(crate) async fn tool_batch_rescore(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    if let Some(forbidden) = contains_forbidden_override_keys(&args) {
        return Err(forbidden_override_response(forbidden));
    }

    let batch_id = req_str(&args, "batch_id")?.to_string();
    let top_n_ligands = args
        .get("top_n_ligands")
        .and_then(|v| v.as_u64())
        .unwrap_or(10)
        .clamp(1, 500) as u32;
    let wait_secs = args
        .get("wait_secs")
        .and_then(|v| v.as_u64())
        .unwrap_or(20)
        .min(25);
    let roots = broker.allowed_roots();
    let affinity = parse_and_validate_affinity(args.get("affinity"), &roots)?.unwrap_or(
        AffinityConfig {
            enabled: true,
            ..AffinityConfig::default()
        },
    );

    let req = BatchRescoreTopRequest {
        batch_id: batch_id.clone(),
        top_n_ligands,
        affinity,
        kite_bin_path: None,
    };

    let job = match broker.create_job("batch_rescore", None).await {
        CreateJobOutcome::Created(j) => j,
        CreateJobOutcome::Existing(j) => j,
        CreateJobOutcome::TooManyRunning => return Err(AgentBroker::too_many_jobs_error()),
    };
    let core = Arc::clone(&broker.core);
    let job_bg = Arc::clone(&job);
    let ui_relay = Arc::clone(&broker.ui_relay);
    if let Ok(mut guard) = job_bg.cancel_batch_id.write() {
        *guard = Some(req.batch_id.clone());
    }
    tokio::spawn(async move {
        let core_run = Arc::clone(&core);
        let job_inner = Arc::clone(&job_bg);
        let ui_prog = Arc::clone(&ui_relay);
        let res = tokio::task::spawn_blocking(move || {
            core_run.run_batch_rescore_top(req, move |ev| {
                let pct = (ev.completed_ligands * 100)
                    .checked_div(ev.total_ligands)
                    .unwrap_or(0) as u64;
                job_inner.progress_pct.store(pct, Ordering::Relaxed);
                if let Ok(mut st) = job_inner.stage.write() {
                    *st = format!(
                        "Boltz-2 GPU Stage B {}/{}",
                        ev.completed_ligands, ev.total_ligands
                    );
                }
                ui_prog.notify_ui("sync_batch_progress", json!({ "event": &ev }));
            })
        })
        .await;
        match res {
            Ok(Ok(report)) => {
                if job_bg.cancelled.load(Ordering::Relaxed) {
                    job_bg.notify.notify_waiters();
                    return;
                }
                core.append_provenance(
                    ProvenanceActor::Agent,
                    "kite_batch_rescore",
                    json!({
                        "batch_id": report.batch_id,
                        "rescored_count": report.boltz2_rescored_count,
                        "gpu_device": report.boltz2_gpu_device,
                    }),
                    None,
                    None,
                    None,
                );
                let bid = report.batch_id.clone();
                if job_bg.finish_completed(AgentJobPayload::Batch(bid)) {
                    ui_relay.notify_ui("sync_batch_result", json!({ "report": &report }));
                }
            }
            Ok(Err(err)) => {
                job_bg.finish_failed(err.to_structured_error());
            }
            Err(je) => {
                job_bg.finish_failed(StructuredError {
                    code: KiteErrorCode::InternalError,
                    message: format!("Batch rescore worker failed: {je}"),
                    field: None,
                    detail: None,
                });
            }
        }
        job_bg.notify.notify_waiters();
    });

    broker.wait_for_job(&job, wait_secs).await;
    Ok(broker.format_job_response(&job, 0, 10))
}

pub(crate) async fn tool_job(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let job_id = req_str(&args, "job_id")?;
    let Some(job) = broker.get_job(job_id).await else {
        return Err((
            StatusCode::NOT_FOUND,
            StructuredError {
                code: KiteErrorCode::BatchNotFound,
                message: format!("Job '{job_id}' not found."),
                field: Some("job_id".to_string()),
                detail: None,
            },
        ));
    };
    let cancel = args.get("cancel").and_then(|v| v.as_bool()).unwrap_or(false);
    if cancel {
        job.mark_cancelled();
        if let Some(bid) = job.cancel_batch_id.read().ok().and_then(|g| g.clone()) {
            broker.core.cancel_batch_docking(Some(&bid));
        }
    } else {
        let wait_secs = args
            .get("wait_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .min(60);
        broker.wait_for_job(&job, wait_secs).await;
    }
    let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
    Ok(broker.format_job_response(&job, offset, limit))
}

pub(crate) async fn tool_poses(
    broker: &AgentBroker,
    args: Value,
) -> Result<Value, (StatusCode, StructuredError)> {
    let run_id = args
        .get("run_id")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| bad_req("run_id", "Missing valid integer run_id"))?;
    let offset = args.get("offset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let limit = (args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize).clamp(1, 20);
    let stored = broker.core.get_docking_run(run_id).ok_or_else(|| {
        (
            StatusCode::NOT_FOUND,
            StructuredError {
                code: KiteErrorCode::InvalidDockingConfig,
                message: format!("Docking run {run_id} not found in RunStore."),
                field: Some("run_id".to_string()),
                detail: None,
            },
        )
    })?;
    let total = stored.result.poses.len();
    let poses: Vec<Value> = stored
        .result
        .poses
        .iter()
        .skip(offset)
        .take(limit)
        .map(|p| {
            json!({
                "pose_id": p.pose_id,
                "affinity_kcal": p.affinity_kcal,
                "rmsd_lb": p.rmsd_lb,
                "rmsd_ub": p.rmsd_ub,
                "ligand_efficiency": p.ligand_efficiency,
                "hbond_count": p.hbond_count,
                "cnn_score": p.cnn_score,
                "cnn_affinity_pk": p.cnn_affinity_pk,
                "native_score": p.native_score,
                "source_engine": p.source_engine,
                "crystal_rmsd_angstrom": p.crystal_rmsd_angstrom,
                "crystal_rmsd_raw_angstrom": p.crystal_rmsd_raw_angstrom,
                "boltz2_s_rank": p.boltz2_affinity.as_ref().map(|a| a.s_rank),
                "boltz2_est_pk": p.boltz2_affinity.as_ref().map(|a| a.est_pk),
                "boltz2_p_bind": p.boltz2_affinity.as_ref().map(|a| a.p_bind),
            })
        })
        .collect();
    let next_offset = if offset + poses.len() < total {
        Some(offset + poses.len())
    } else {
        None
    };
    Ok(json!({
        "run_id": run_id,
        "complex_id": stored.result.complex_id,
        "ligand_id": stored.result.ligand_id,
        "is_redocking": stored.result.is_redocking,
        "crystal_ligand_res": stored.result.crystal_ligand_res,
        "best_crystal_rmsd_angstrom": stored.result.best_crystal_rmsd_angstrom,
        "engine_mode": stored.result.engine_mode,
        "hybrid_extra_pose_count": stored.result.hybrid_extra_pose_count,
        "boltz2_affinity": stored.result.boltz2_affinity,
        "total": total,
        "truncated": next_offset.is_some(),
        "next_offset": next_offset,
        "poses": poses,
    }))
}
