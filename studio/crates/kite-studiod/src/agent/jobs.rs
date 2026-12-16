//! Hardened background agent job registry (monotonic IDs, terminal-only eviction, immutable states).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use axum::http::StatusCode;
use kite_proto::{
    ApexRescoreReport, BatchJobStatus, DockingJobResult, KiteErrorCode, MdAnalysisReport,
    StructuredError, UniversalScoreBatchReport,
};
use serde_json::{json, Value};
use tokio::sync::Notify;

use super::AgentBroker;

pub(crate) const MAX_CONCURRENT_OR_STORED_JOBS: usize = 64;

#[derive(Default)]
pub(crate) struct JobRegistryState {
    pub(crate) jobs: BTreeMap<String, Arc<AgentJob>>,
    pub(crate) idempotency_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AgentJobStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl AgentJobStatus {
    pub(crate) const fn as_str(&self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

pub(crate) enum AgentJobPayload {
    Dock(Box<DockingJobResult>),
    Rescore(Box<ApexRescoreReport>),
    UniversalBatch(Box<UniversalScoreBatchReport>),
    Batch(String),             // batch_id inside StudioCore.batch_state()
    MultiProteinBatch(String), // matrix_id inside StudioCore.batch_state()
    MdAnalyze(String),         // session_id inside broker.md_reports
}

pub(crate) struct AgentJob {
    pub(crate) job_id: String,
    pub(crate) kind: String,
    pub(crate) status: RwLock<AgentJobStatus>,
    pub(crate) progress_pct: AtomicU64,
    pub(crate) stage: RwLock<String>,
    pub(crate) result: RwLock<Option<AgentJobPayload>>,
    pub(crate) error: RwLock<Option<StructuredError>>,
    pub(crate) cancelled: AtomicBool,
    pub(crate) cancel_batch_id: RwLock<Option<String>>,
    pub(crate) notify: Notify,
}

impl AgentJob {
    pub(crate) fn new(job_id: String, kind: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            job_id,
            kind: kind.into(),
            status: RwLock::new(AgentJobStatus::Running),
            progress_pct: AtomicU64::new(0),
            stage: RwLock::new("queued".to_string()),
            result: RwLock::new(None),
            error: RwLock::new(None),
            cancelled: AtomicBool::new(false),
            cancel_batch_id: RwLock::new(None),
            notify: Notify::new(),
        })
    }

    pub(crate) fn status(&self) -> AgentJobStatus {
        self.status
            .read()
            .map(|g| g.clone())
            .unwrap_or(AgentJobStatus::Failed)
    }

    pub(crate) fn is_terminal(&self) -> bool {
        !matches!(self.status(), AgentJobStatus::Running)
    }

    /// Transitions `Running` -> `Completed` only if not already terminal or cancelled.
    pub(crate) fn finish_completed(&self, payload: AgentJobPayload) -> bool {
        let Ok(mut st) = self.status.write() else {
            return false;
        };
        if *st != AgentJobStatus::Running || self.cancelled.load(Ordering::Relaxed) {
            return false;
        }
        if let Ok(mut g) = self.result.write() {
            *g = Some(payload);
        }
        *st = AgentJobStatus::Completed;
        self.progress_pct.store(100, Ordering::Relaxed);
        true
    }

    /// Transitions `Running` -> `Failed` only if not already terminal or cancelled.
    pub(crate) fn finish_failed(&self, err: StructuredError) -> bool {
        let Ok(mut st) = self.status.write() else {
            return false;
        };
        if *st != AgentJobStatus::Running || self.cancelled.load(Ordering::Relaxed) {
            return false;
        }
        if let Ok(mut g) = self.error.write() {
            *g = Some(err);
        }
        *st = AgentJobStatus::Failed;
        true
    }

    /// Transitions `Running` -> `Cancelled` immutably.
    pub(crate) fn mark_cancelled(&self) -> bool {
        self.cancelled.store(true, Ordering::Relaxed);
        let Ok(mut st) = self.status.write() else {
            return false;
        };
        if *st != AgentJobStatus::Running {
            return false;
        }
        *st = AgentJobStatus::Cancelled;
        self.notify.notify_waiters();
        true
    }
}

pub(crate) enum CreateJobOutcome {
    Created(Arc<AgentJob>),
    Existing(Arc<AgentJob>),
    TooManyRunning,
}

impl AgentBroker {
    pub(crate) async fn create_job(
        &self,
        kind: &str,
        idempotency_key: Option<&str>,
    ) -> CreateJobOutcome {
        let trimmed_key = idempotency_key.map(str::trim).filter(|s| !s.is_empty());
        let mut reg = self.job_registry.lock().expect("job_registry poisoned");

        if let Some(key) = trimmed_key {
            if let Some(existing_id) = reg.idempotency_map.get(key).cloned() {
                if let Some(job) = reg.jobs.get(&existing_id) {
                    return CreateJobOutcome::Existing(Arc::clone(job));
                }
                reg.idempotency_map.remove(key);
            }
        }

        while reg.jobs.len() >= MAX_CONCURRENT_OR_STORED_JOBS {
            let oldest_terminal = reg
                .jobs
                .iter()
                .find(|(_, j)| j.is_terminal())
                .map(|(k, _)| k.clone());
            if let Some(evict_id) = oldest_terminal {
                reg.jobs.remove(&evict_id);
                reg.idempotency_map.retain(|_, v| v != &evict_id);
            } else {
                break;
            }
        }

        let running_count = reg.jobs.values().filter(|j| !j.is_terminal()).count();
        if running_count >= MAX_CONCURRENT_OR_STORED_JOBS {
            return CreateJobOutcome::TooManyRunning;
        }

        let seq = self.job_counter.fetch_add(1, Ordering::SeqCst);
        let job_id = format!("job_{seq:06}");
        let created = AgentJob::new(job_id.clone(), kind);
        reg.jobs.insert(job_id.clone(), Arc::clone(&created));
        if let Some(key) = trimmed_key {
            reg.idempotency_map.insert(key.to_string(), job_id);
        }
        CreateJobOutcome::Created(created)
    }

    pub(crate) fn too_many_jobs_error() -> (StatusCode, StructuredError) {
        (
            StatusCode::TOO_MANY_REQUESTS,
            StructuredError {
                code: KiteErrorCode::InvalidDockingConfig,
                message: format!(
                    "Maximum concurrent background agent jobs ({MAX_CONCURRENT_OR_STORED_JOBS}) reached; wait for or cancel active jobs first."
                ),
                field: None,
                detail: None,
            },
        )
    }

    pub(crate) async fn get_job(&self, job_id: &str) -> Option<Arc<AgentJob>> {
        let reg = self.job_registry.lock().expect("job_registry poisoned");
        reg.jobs.get(job_id.trim()).cloned()
    }

    /// Cancels all active running background agent jobs cooperatively and aborts active batches.
    pub fn cancel_all_running_jobs(&self) -> usize {
        let active: Vec<Arc<AgentJob>> = {
            let reg = self.job_registry.lock().expect("job_registry poisoned");
            reg.jobs
                .values()
                .filter(|j| !j.is_terminal())
                .cloned()
                .collect()
        };
        let mut count = 0usize;
        for job in active {
            if job.mark_cancelled() {
                count += 1;
                if let Some(bid) = job.cancel_batch_id.read().ok().and_then(|g| g.clone()) {
                    self.core.cancel_batch_docking(Some(&bid));
                }
            }
        }
        count
    }

    pub(crate) async fn wait_for_job(&self, job: &Arc<AgentJob>, wait_secs: u64) {
        let capped = wait_secs.min(25);
        if capped == 0 || job.is_terminal() {
            return;
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(capped);
        loop {
            if job.is_terminal() {
                break;
            }
            let now = tokio::time::Instant::now();
            if now >= deadline {
                break;
            }
            let _ = tokio::time::timeout(deadline - now, job.notify.notified()).await;
        }
    }

    pub(crate) fn format_job_response(
        &self,
        job: &Arc<AgentJob>,
        offset: usize,
        limit: usize,
    ) -> Value {
        let status = job.status();
        let pct = job.progress_pct.load(Ordering::Relaxed);
        let stage = job.stage.read().map(|s| s.clone()).unwrap_or_default();
        if status == AgentJobStatus::Failed {
            let err = job.error.read().ok().and_then(|g| g.clone());
            return json!({
                "job_id": job.job_id,
                "kind": job.kind,
                "status": "failed",
                "progress_pct": pct,
                "stage": stage,
                "error": err,
            });
        }
        if status != AgentJobStatus::Completed {
            return json!({
                "job_id": job.job_id,
                "kind": job.kind,
                "status": status.as_str(),
                "progress_pct": pct,
                "stage": stage,
            });
        }

        let lim = limit.clamp(1, 20);
        let res_guard = job.result.read().ok();
        match res_guard.as_ref().and_then(|o| o.as_ref()) {
            Some(AgentJobPayload::Dock(run)) => {
                let total = run.poses.len();
                let poses: Vec<Value> = run
                    .poses
                    .iter()
                    .skip(offset)
                    .take(lim)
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
                json!({
                    "job_id": job.job_id,
                    "kind": job.kind,
                    "status": "completed",
                    "run_id": run.run_id,
                    "complex_id": run.complex_id,
                    "ligand_id": run.ligand_id,
                    "is_redocking": run.is_redocking,
                    "crystal_ligand_res": run.crystal_ligand_res,
                    "best_crystal_rmsd_angstrom": run.best_crystal_rmsd_angstrom,
                    "engine_mode": run.engine_mode,
                    "scoring": run.scoring_function,
                    "seed": run.seed,
                    "cpu_workers": run.cpu_workers,
                    "elapsed_ms": run.elapsed_ms,
                    "total_poses": total,
                    "hybrid_extra_pose_count": run.hybrid_extra_pose_count,
                    "boltz2_affinity": run.boltz2_affinity,
                    "truncated": next_offset.is_some(),
                    "next_offset": next_offset,
                    "top_poses": poses,
                })
            }
            Some(AgentJobPayload::Rescore(report)) => {
                let total = report.poses.len();
                let poses: Vec<Value> = report
                    .poses
                    .iter()
                    .skip(offset)
                    .take(lim)
                    .map(|m| {
                        json!({
                            "affinity_rank": m.affinity_rank,
                            "input_pose_rank": m.input_pose_rank,
                            "s_rank": m.s_rank,
                            "est_pk": m.est_pk,
                            "p_bind": m.p_bind,
                            "msa_source": m.msa_source,
                        })
                    })
                    .collect();
                json!({
                    "job_id": job.job_id,
                    "kind": job.kind,
                    "status": "completed",
                    "complex_id": report.complex_id,
                    "source_run_id": report.source_run_id,
                    "source_format": report.source_format,
                    "binary_version": report.binary_version,
                    "summary": report.summary,
                    "total_scored": total,
                    "poses": poses,
                })
            }
            Some(AgentJobPayload::UniversalBatch(report)) => {
                let total = report.items.len();
                let items: Vec<Value> = report
                    .items
                    .iter()
                    .skip(offset)
                    .take(lim)
                    .map(|it| {
                        json!({
                            "case_id": it.case_id,
                            "pose_format": it.pose_format,
                            "n_poses_scored": it.n_poses_scored,
                            "ranking_score": it.ranking_score,
                            "predicted_pk": it.predicted_pk,
                            "binder_probability": it.binder_probability,
                            "run_id": it.run_id,
                            "error": it.error,
                        })
                    })
                    .collect();
                let next_offset = if offset + items.len() < total {
                    Some(offset + items.len())
                } else {
                    None
                };
                json!({
                    "job_id": job.job_id,
                    "kind": job.kind,
                    "status": "completed",
                    "batch_id": report.batch_id,
                    "binary_version": report.binary_version,
                    "total_items": report.total_items,
                    "completed_items": report.completed_items,
                    "failed_items": report.failed_items,
                    "elapsed_ms": report.elapsed_ms,
                    "truncated": next_offset.is_some(),
                    "next_offset": next_offset,
                    "items": items,
                })
            }
            Some(AgentJobPayload::Batch(batch_id)) => {
                if let Ok(report) = self.core.get_batch_report(batch_id) {
                    let total = report.results.len();
                    let items: Vec<Value> = report
                        .results
                        .iter()
                        .skip(offset)
                        .take(lim)
                        .map(|row| {
                            json!({
                                "rank": row.rank,
                                "ligand_id": row.ligand_id,
                                "ligand_name": row.ligand_name,
                                "status": format!("{:?}", row.status).to_ascii_lowercase(),
                                "best_affinity_kcal": row.best_affinity_kcal,
                                "best_cnn_score": row.best_cnn_score,
                                "best_cnn_affinity_pk": row.best_cnn_affinity_pk,
                                "pose_count": row.pose_count,
                                "boltz2_affinity_rank": row.boltz2_affinity_rank,
                                "boltz2_hybrid_s_rank": row.boltz2_hybrid_s_rank,
                                "boltz2_hybrid_pk": row.boltz2_hybrid_pk,
                                "boltz2_best_p_bind": row.boltz2_best_p_bind,
                            })
                        })
                        .collect();
                    let next_offset = if offset + items.len() < total {
                        Some(offset + items.len())
                    } else {
                        None
                    };
                    json!({
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "status": match report.status {
                            BatchJobStatus::Cancelled => "cancelled",
                            _ => "completed",
                        },
                        "batch_id": report.batch_id,
                        "complex_id": report.complex_id,
                        "completed_ligands": report.completed_ligands,
                        "failed_ligands": report.failed_ligands,
                        "boltz2_affinity_enabled": report.boltz2_affinity_enabled,
                        "boltz2_rescored_count": report.boltz2_rescored_count,
                        "boltz2_gpu_device": report.boltz2_gpu_device,
                        "total": total,
                        "truncated": next_offset.is_some(),
                        "next_offset": next_offset,
                        "results": items,
                    })
                } else {
                    json!({
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "status": "completed",
                        "batch_id": batch_id,
                    })
                }
            }
            Some(AgentJobPayload::MultiProteinBatch(matrix_id)) => {
                if let Ok(report) = self.core.get_multi_protein_report(matrix_id) {
                    let total = report.matrix_rows.len();
                    let targets_summary: Vec<Value> = report
                        .targets
                        .iter()
                        .map(|t| {
                            json!({
                                "complex_id": t.complex_id,
                                "batch_id": t.batch_id,
                                "status": format!("{:?}", t.status).to_ascii_lowercase(),
                                "box_source": t.box_source,
                                "grid_box": t.grid_box,
                                "completed_ligands": t.completed_ligands,
                                "failed_ligands": t.failed_ligands,
                                "best_affinity_kcal": t.results.first().and_then(|r| r.best_affinity_kcal),
                                "error": t.error,
                            })
                        })
                        .collect();
                    let rows: Vec<Value> = report
                        .matrix_rows
                        .iter()
                        .skip(offset)
                        .take(lim)
                        .map(|row| {
                            let scores: serde_json::Map<String, Value> = row
                                .cells
                                .iter()
                                .map(|c| {
                                    (
                                        c.complex_id.clone(),
                                        c.best_affinity_kcal
                                            .map(|v| json!((v * 100.0).round() / 100.0))
                                            .unwrap_or(Value::Null),
                                    )
                                })
                                .collect();
                            json!({
                                "ligand_id": row.ligand_id,
                                "ligand_name": row.ligand_name,
                                "best_complex_id": row.best_complex_id,
                                "best_affinity_kcal": row.best_affinity_kcal,
                                "selectivity_delta_kcal": row.selectivity_delta_kcal,
                                "scores_by_target_kcal": scores,
                            })
                        })
                        .collect();
                    let next_offset = if offset + rows.len() < total {
                        Some(offset + rows.len())
                    } else {
                        None
                    };
                    json!({
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "status": match report.status {
                            BatchJobStatus::Cancelled => "cancelled",
                            _ => "completed",
                        },
                        "matrix_id": report.matrix_id,
                        "total_targets": report.total_targets,
                        "completed_targets": report.completed_targets,
                        "total_ligands": report.total_ligands,
                        "total_pairs": report.total_pairs,
                        "completed_pairs": report.completed_pairs,
                        "failed_pairs": report.failed_pairs,
                        "elapsed_ms": report.elapsed_ms,
                        "targets": targets_summary,
                        "total": total,
                        "truncated": next_offset.is_some(),
                        "next_offset": next_offset,
                        "matrix_rows": rows,
                    })
                } else {
                    json!({
                        "job_id": job.job_id,
                        "kind": job.kind,
                        "status": "completed",
                        "matrix_id": matrix_id,
                    })
                }
            }
            Some(AgentJobPayload::MdAnalyze(session_id)) => {
                if let Ok(guard) = self.md_reports.read() {
                    if let Some(report) = guard.get(session_id) {
                        return compact_md_report_json(report, Some(&job.job_id));
                    }
                }
                json!({
                    "job_id": job.job_id,
                    "kind": job.kind,
                    "status": "completed",
                    "session_id": session_id,
                })
            }
            None => json!({
                "job_id": job.job_id,
                "kind": job.kind,
                "status": "completed",
            }),
        }
    }
}

pub(crate) fn compact_md_report_json(report: &MdAnalysisReport, job_id: Option<&str>) -> Value {
    let top_hbonds: Vec<Value> = report
        .hbonds
        .iter()
        .take(6)
        .map(|h| {
            json!({
                "protein": format!("{} {}:{}.{}", h.protein_res_name, h.protein_chain, h.protein_res_seq, h.protein_atom),
                "partner": format!("{}.{}", h.partner_label, h.partner_atom),
                "occupancy_pct": (h.occupancy_pct * 10.0).round() / 10.0,
                "mean_dist_a": (h.mean_distance_angstrom * 100.0).round() / 100.0,
            })
        })
        .collect();
    let metals: Vec<Value> = report
        .metals
        .iter()
        .take(3)
        .map(|m| {
            let donors: Vec<Value> = m
                .donors
                .iter()
                .take(6)
                .map(|d| {
                    json!({
                        "donor": format!("{}.{}", d.donor_label, d.donor_atom),
                        "occupancy_pct": (d.occupancy_pct * 10.0).round() / 10.0,
                        "mean_dist_a": (d.mean_distance_angstrom * 100.0).round() / 100.0,
                    })
                })
                .collect();
            json!({
                "metal": m.metal_label,
                "element": m.element,
                "mean_cn": (m.mean_coord_number * 100.0).round() / 100.0,
                "donors": donors,
            })
        })
        .collect();
    json!({
        "job_id": job_id,
        "status": "completed",
        "session_id": report.session_id,
        "analyzed_frames": report.analyzed_frames,
        "total_frames": report.total_frames,
        "compute_ms": report.compute_ms,
        "mean_backbone_rmsd_a": (report.mean_backbone_rmsd_angstrom * 100.0).round() / 100.0,
        "max_backbone_rmsd_a": (report.max_backbone_rmsd_angstrom * 100.0).round() / 100.0,
        "mean_ligand_rmsd_a": report.mean_ligand_rmsd_angstrom.map(|v| (v * 100.0).round() / 100.0),
        "mean_rg_a": (report.mean_rg_angstrom * 100.0).round() / 100.0,
        "mean_sasa_a2": report.mean_sasa_angstrom2.map(|v| v.round()),
        "mean_buried_sasa_a2": report.mean_buried_sasa_angstrom2.map(|v| v.round()),
        "top_hbonds": top_hbonds,
        "metals": metals,
        "truncated": !report.frames.is_empty() || !report.rmsf.is_empty(),
        "export_hint": "Use kite_export with md_timeseries_csv, md_rmsf_csv, or md_contacts_csv for full per-frame/per-residue arrays.",
    })
}
