//! PyRx-style batch virtual screening orchestrator backed natively by `kite batch`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use kite_proto::{
    AffinityConfig, AffinityMode, AffinityMsaMode, ApexBinaryTier, ApexPipeline,
    BatchDockingReport, BatchDockingSpec, BatchItemStatus, BatchJobStatus, BatchLigandResult,
    BatchProgressEvent, BatchRescoreTopRequest, ComputeDevice, DockingJobResult, DockingJobSpec,
    GridBox, KiteProfile, LigandLibraryItem, MultiProteinBatchProgressEvent,
    MultiProteinBatchReport, MultiProteinBatchSpec, MultiProteinMatrixCell,
    MultiProteinMatrixRow, MultiProteinTargetReport, MultiProteinTargetSpec, PocketFormat,
    PoseOrigin, PrepConfig,
};
use serde::Serialize;

use crate::apex::commands::rescore::invoke_rescore_cli;
use crate::apex::discovery::{
    discover_affinity_binaries, resolve_affinity_binary, resolve_affinity_binary_with_fallback,
    ResolvedBinary,
};
use crate::apex::external::{
    clean_display_path, default_calibration_cache_path, device_cli_name,
    parse_apex_output_directory, profile_cli_name, quantize_resources_pct,
    resolve_kite_binary_for_job, run_command_with_cancel, run_command_with_poll,
    spawn_kite_command, ApexOutputParseContext,
};
use crate::apex::parse::affinity::{reconcile_affinity_onto_result, AffinityReconcileContext};
use crate::apex::prep::{
    prepare_batch_ligand_inputs_from_snapshot, prepare_receptor_snapshot, PreppedDockingInputs,
};
use crate::apex::validate_docking_spec;
use crate::apex::writers::{
    stage_msa_inputs, write_auto_receptor_pdbqt, write_filtered_receptor_pdb,
    write_ligand_kekule_sdf, write_multi_pose_kekule_sdf, write_pocket_file, TempDirGuard,
};
use crate::formats::aux_metals_to_parsed_atoms;
use crate::registry::StoredLigand;
use crate::runtime::process::{acquire_gpu_permit, kill_and_reap_child, JobObjectGuard};
use crate::{fnv1a32, validate_complex_id, CoreError, ParsedAtom, StudioCore};

static BATCH_SEQ: AtomicU64 = AtomicU64::new(1);
static MATRIX_SEQ: AtomicU64 = AtomicU64::new(1);

const MAX_STORED_BATCH_REPORTS: usize = 16;
const MAX_STORED_MATRIX_REPORTS: usize = 8;
const MAX_MULTI_PROTEIN_TARGETS: usize = 64;
const MAX_IDEMPOTENCY_KEYS: usize = 64;

const RESERVED_WINDOWS_IDS: &[&str] = &[
    "logs", "con", "prn", "aux", "nul", "com0", "com1", "com2", "com3", "com4", "com5", "com6",
    "com7", "com8", "com9", "lpt0", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7",
    "lpt8", "lpt9",
];

#[derive(Debug, Clone, Default)]
pub(crate) struct StageACaseArtifacts {
    pub(crate) hybrid_candidates_sdf: Option<String>,
    pub(crate) run_json_raw: Option<String>,
}

/// Shared runtime state tracking cancellable active batch jobs, bounded completed batch reports,
/// Stage-A auxiliary docking artifacts (`hybrid_candidates.sdf`, `run.json`), and idempotent batch submission keys.
#[derive(Debug, Default)]
pub struct BatchRuntimeState {
    active_cancellations: RwLock<BTreeMap<String, Arc<AtomicBool>>>,
    matrix_active_inner: RwLock<BTreeMap<String, String>>,
    reports: RwLock<BTreeMap<String, BatchDockingReport>>,
    stage_a_artifacts: RwLock<BTreeMap<String, BTreeMap<String, StageACaseArtifacts>>>,
    report_order: Mutex<VecDeque<String>>,
    matrix_reports: RwLock<BTreeMap<String, MultiProteinBatchReport>>,
    matrix_order: Mutex<VecDeque<String>>,
    idempotency_keys: Mutex<(VecDeque<String>, HashMap<String, String>)>,
}

impl BatchRuntimeState {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn register_cancel_flag(&self, batch_id: &str) -> (Arc<AtomicBool>, CancelFlagGuard<'_>) {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut guard) = self.active_cancellations.write() {
            guard.insert(batch_id.to_string(), Arc::clone(&flag));
        }
        let drop_guard = CancelFlagGuard {
            state: self,
            batch_id: batch_id.to_string(),
        };
        (flag, drop_guard)
    }

    pub(crate) fn register_or_reuse_cancel_flag(
        &self,
        batch_id: &str,
    ) -> (Arc<AtomicBool>, Option<CancelFlagGuard<'_>>) {
        if let Ok(guard) = self.active_cancellations.read() {
            if let Some(existing) = guard.get(batch_id) {
                return (Arc::clone(existing), None);
            }
        }
        let (flag, drop_guard) = self.register_cancel_flag(batch_id);
        (flag, Some(drop_guard))
    }

    pub fn lookup_idempotency_batch(&self, key: &str) -> Option<String> {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            return None;
        }
        let guard = self.idempotency_keys.lock().ok()?;
        let batch_id = guard.1.get(trimmed)?.clone();
        let active = self
            .active_cancellations
            .read()
            .ok()
            .is_some_and(|m| m.contains_key(&batch_id));
        let stored = self.get_report(&batch_id).is_some();
        if active || stored {
            Some(batch_id)
        } else {
            None
        }
    }

    pub fn record_idempotency_batch(&self, key: &str, batch_id: &str) {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.idempotency_keys.lock() {
            let (ref mut order, ref mut map) = *guard;
            if let Some(pos) = order.iter().position(|k| k == trimmed) {
                order.remove(pos);
            }
            order.push_back(trimmed.to_string());
            map.insert(trimmed.to_string(), batch_id.to_string());
            while order.len() > MAX_IDEMPOTENCY_KEYS {
                if let Some(evict) = order.pop_front() {
                    map.remove(&evict);
                }
            }
        }
    }

    pub(crate) fn try_reserve_idempotency_batch(
        &self,
        key: &str,
        candidate_batch_id: &str,
    ) -> Result<(), Option<String>> {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let Ok(mut guard) = self.idempotency_keys.lock() else {
            return Ok(());
        };
        if let Some(existing_id) = guard.1.get(trimmed).cloned() {
            let active = self
                .active_cancellations
                .read()
                .ok()
                .is_some_and(|m| m.contains_key(&existing_id));
            let stored = self.get_report(&existing_id).is_some();
            if active || stored {
                return Err(Some(existing_id));
            }
        }
        let (ref mut order, ref mut map) = *guard;
        if let Some(pos) = order.iter().position(|k| k == trimmed) {
            order.remove(pos);
        }
        order.push_back(trimmed.to_string());
        map.insert(trimmed.to_string(), candidate_batch_id.to_string());
        while order.len() > MAX_IDEMPOTENCY_KEYS {
            if let Some(evict) = order.pop_front() {
                map.remove(&evict);
            }
        }
        Ok(())
    }

    pub(crate) fn release_idempotency_batch(&self, key: &str, expected_batch_id: &str) {
        let trimmed = key.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.idempotency_keys.lock() {
            if guard.1.get(trimmed).map(|s| s.as_str()) == Some(expected_batch_id) {
                guard.1.remove(trimmed);
                if let Some(pos) = guard.0.iter().position(|k| k == trimmed) {
                    guard.0.remove(pos);
                }
            }
        }
    }

    pub fn clear_cancel_flag(&self, batch_id: &str) {
        if let Ok(mut guard) = self.active_cancellations.write() {
            guard.remove(batch_id);
        }
        if let Ok(mut inner) = self.matrix_active_inner.write() {
            inner.remove(batch_id);
        }
    }

    pub(crate) fn set_matrix_active_inner(&self, matrix_id: &str, inner_batch_id: Option<String>) {
        if let Ok(mut guard) = self.matrix_active_inner.write() {
            if let Some(bid) = inner_batch_id {
                guard.insert(matrix_id.to_string(), bid);
            } else {
                guard.remove(matrix_id);
            }
        }
    }

    pub fn request_cancel(&self, batch_id: Option<&str>) -> bool {
        let Ok(guard) = self.active_cancellations.read() else {
            return false;
        };
        if let Some(id) = batch_id {
            let mut hit = false;
            if let Some(flag) = guard.get(id) {
                flag.store(true, Ordering::Relaxed);
                hit = true;
            }
            if let Ok(inner_map) = self.matrix_active_inner.read() {
                if let Some(inner_id) = inner_map.get(id) {
                    if let Some(inner_flag) = guard.get(inner_id) {
                        inner_flag.store(true, Ordering::Relaxed);
                        hit = true;
                    }
                }
            }
            return hit;
        }
        let mut any = false;
        for flag in guard.values() {
            flag.store(true, Ordering::Relaxed);
            any = true;
        }
        any
    }

    pub fn store_matrix_report(&self, report: MultiProteinBatchReport) {
        let id = report.matrix_id.clone();
        if let Ok(mut guard) = self.matrix_reports.write() {
            guard.insert(id.clone(), report);
            if let Ok(mut order) = self.matrix_order.lock() {
                if let Some(pos) = order.iter().position(|k| k == &id) {
                    order.remove(pos);
                }
                order.push_back(id);
                while order.len() > MAX_STORED_MATRIX_REPORTS {
                    if let Some(evict) = order.pop_front() {
                        guard.remove(&evict);
                    }
                }
            }
        }
    }

    pub fn get_matrix_report(&self, matrix_id: &str) -> Option<MultiProteinBatchReport> {
        self.matrix_reports
            .read()
            .ok()
            .and_then(|guard| guard.get(matrix_id).cloned())
    }

    pub fn list_matrix_reports(&self) -> Vec<MultiProteinBatchReport> {
        let Ok(reports) = self.matrix_reports.read() else {
            return Vec::new();
        };
        if let Ok(order) = self.matrix_order.lock() {
            let mut out: Vec<MultiProteinBatchReport> = order
                .iter()
                .filter_map(|id| reports.get(id).cloned())
                .collect();
            for (id, rep) in reports.iter() {
                if !order.iter().any(|o| o == id) {
                    out.push(rep.clone());
                }
            }
            return out;
        }
        reports.values().cloned().collect()
    }

    pub fn store_report(&self, report: BatchDockingReport) {
        let id = report.batch_id.clone();
        let mut evicted_ids: Vec<String> = Vec::new();
        if let Ok(mut guard) = self.reports.write() {
            guard.insert(id.clone(), report);
            if let Ok(mut order) = self.report_order.lock() {
                if let Some(pos) = order.iter().position(|k| k == &id) {
                    order.remove(pos);
                }
                order.push_back(id);
                while order.len() > MAX_STORED_BATCH_REPORTS {
                    if let Some(evict) = order.pop_front() {
                        guard.remove(&evict);
                        evicted_ids.push(evict);
                    }
                }
            }
        }
        if !evicted_ids.is_empty() {
            if let Ok(mut art_guard) = self.stage_a_artifacts.write() {
                for evict in evicted_ids {
                    art_guard.remove(&evict);
                }
            }
        }
    }

    pub(crate) fn store_stage_a_artifacts(
        &self,
        batch_id: &str,
        artifacts: BTreeMap<String, StageACaseArtifacts>,
    ) {
        if let Ok(mut guard) = self.stage_a_artifacts.write() {
            guard.insert(batch_id.to_string(), artifacts);
        }
    }

    pub(crate) fn get_stage_a_artifact(
        &self,
        batch_id: &str,
        ligand_id: &str,
    ) -> Option<StageACaseArtifacts> {
        self.stage_a_artifacts
            .read()
            .ok()
            .and_then(|guard| guard.get(batch_id)?.get(ligand_id).cloned())
    }

    pub fn get_report(&self, batch_id: &str) -> Option<BatchDockingReport> {
        self.reports
            .read()
            .ok()
            .and_then(|guard| guard.get(batch_id).cloned())
    }

    /// Returns true if any batch screening or rescoring job is currently active.
    pub fn has_active_jobs(&self) -> bool {
        self.active_cancellations
            .read()
            .ok()
            .is_some_and(|m| !m.is_empty())
    }

    /// Returns stored batch screening reports in oldest-to-newest insertion order.
    pub fn list_reports(&self) -> Vec<BatchDockingReport> {
        let Ok(reports) = self.reports.read() else {
            return Vec::new();
        };
        if let Ok(order) = self.report_order.lock() {
            let mut out: Vec<BatchDockingReport> = order
                .iter()
                .filter_map(|id| reports.get(id).cloned())
                .collect();
            for (id, rep) in reports.iter() {
                if !order.iter().any(|o| o == id) {
                    out.push(rep.clone());
                }
            }
            return out;
        }
        reports.values().cloned().collect()
    }

    /// Atomically replaces stored batch reports from a verified `.kiteproj` snapshot.
    pub(crate) fn replace_reports(&self, incoming: Vec<BatchDockingReport>) -> Result<(), CoreError> {
        if self.has_active_jobs() {
            return Err(CoreError::InvalidProjectArchive(
                "Cannot replace session while a batch screening job is actively running."
                    .to_string(),
            ));
        }
        let mut guard = self.reports.write().map_err(|_| {
            CoreError::InvalidProjectArchive("batch reports lock poisoned".to_string())
        })?;
        guard.clear();
        if let Ok(mut art_guard) = self.stage_a_artifacts.write() {
            art_guard.clear();
        }
        if let Ok(mut order) = self.report_order.lock() {
            order.clear();
            for rep in incoming.into_iter().take(MAX_STORED_BATCH_REPORTS) {
                let id = rep.batch_id.clone();
                order.push_back(id.clone());
                guard.insert(id, rep);
            }
        }
        if let Ok(mut idem) = self.idempotency_keys.lock() {
            idem.0.clear();
            idem.1.clear();
        }
        Ok(())
    }
}

pub(crate) struct CancelFlagGuard<'a> {
    pub(crate) state: &'a BatchRuntimeState,
    pub(crate) batch_id: String,
}

impl Drop for CancelFlagGuard<'_> {
    fn drop(&mut self) {
        self.state.clear_cancel_flag(&self.batch_id);
    }
}

pub(crate) fn finalize_batch_results(harvested: BTreeMap<usize, BatchLigandResult>) -> Vec<BatchLigandResult> {
    let mut results: Vec<BatchLigandResult> = harvested.into_values().collect();
    results.sort_by(|a, b| {
        let rank_cat = |s: BatchItemStatus| match s {
            BatchItemStatus::Completed => 0u8,
            BatchItemStatus::Running => 1,
            BatchItemStatus::Pending => 2,
            BatchItemStatus::Skipped => 3,
            BatchItemStatus::Failed => 4,
        };
        rank_cat(a.status)
            .cmp(&rank_cat(b.status))
            .then_with(|| match (a.best_cnn_score, b.best_cnn_score) {
                (Some(sa), Some(sb)) => sb.total_cmp(&sa),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .then_with(|| match (a.best_cnn_affinity_pk, b.best_cnn_affinity_pk) {
                (Some(pa), Some(pb)) => pb.total_cmp(&pa),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .then_with(|| match (a.best_affinity_kcal, b.best_affinity_kcal) {
                (Some(aa), Some(ab)) => aa.total_cmp(&ab),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            })
            .then_with(|| a.ligand_id.cmp(&b.ligand_id))
    });
    for (idx, row) in results.iter_mut().enumerate() {
        row.rank = idx + 1;
    }
    results
}

fn next_batch_id(spec: &BatchDockingSpec) -> String {
    let seq = BATCH_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&seq.to_le_bytes());
    buf.extend_from_slice(spec.complex_id.as_bytes());
    buf.extend_from_slice(&spec.seed.to_le_bytes());
    for id in &spec.ligand_ids {
        buf.extend_from_slice(id.as_bytes());
        buf.push(0);
    }
    let hash = fnv1a32(&buf);
    format!("batch_{seq:04}_{hash:08x}")
}

/// Allocates a strict `kite batch` case ID (`1..=64` ASCII `[A-Za-z0-9_-]`, leading alphanumeric, unique, non-reserved).
fn allocate_batch_case_id(
    ligand_id: &str,
    idx: usize,
    used_lower: &mut BTreeSet<String>,
) -> String {
    let mut stem = String::new();
    for ch in ligand_id.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            stem.push(ch);
        } else {
            stem.push('_');
        }
    }
    if stem.is_empty() || !stem.as_bytes()[0].is_ascii_alphanumeric() {
        stem = format!("L_{stem}");
    }
    stem.truncate(48);

    let mut cand = stem.clone();
    let mut suffix = idx + 1;
    loop {
        let lower = cand.to_ascii_lowercase();
        if !RESERVED_WINDOWS_IDS.contains(&lower.as_str()) && !used_lower.contains(&lower) {
            used_lower.insert(lower);
            return cand;
        }
        cand = format!("{}_{}", &stem[..stem.len().min(40)], suffix);
        suffix += 1;
    }
}

pub(crate) fn shift_ligand_to_box_center(
    stored: &StoredLigand,
    target_box_center: [f64; 3],
) -> Result<(Vec<ParsedAtom>, Vec<[f64; 3]>), String> {
    if stored.parsed.atoms.is_empty() {
        return Err("Ligand contains no heavy atoms".to_string());
    }
    if !stored
        .parsed
        .atoms
        .iter()
        .all(|a| a.x.is_finite() && a.y.is_finite() && a.z.is_finite())
    {
        return Err("Ligand contains non-finite 3D coordinates".to_string());
    }

    let n = stored.parsed.atoms.len() as f64;
    let mut sum = [0.0_f64; 3];
    for atom in &stored.parsed.atoms {
        sum[0] += f64::from(atom.x);
        sum[1] += f64::from(atom.y);
        sum[2] += f64::from(atom.z);
    }
    let centroid = [sum[0] / n, sum[1] / n, sum[2] / n];
    let shift = [
        target_box_center[0] - centroid[0],
        target_box_center[1] - centroid[1],
        target_box_center[2] - centroid[2],
    ];

    let shifted_atoms = stored
        .parsed
        .atoms
        .iter()
        .map(|atom| {
            let mut cloned = atom.clone();
            cloned.x = (f64::from(atom.x) + shift[0]) as f32;
            cloned.y = (f64::from(atom.y) + shift[1]) as f32;
            cloned.z = (f64::from(atom.z) + shift[2]) as f32;
            cloned
        })
        .collect();

    let shifted_h = stored
        .parsed
        .explicit_h
        .iter()
        .filter(|coords| coords.iter().all(|v| v.is_finite()))
        .map(|&[hx, hy, hz]| [hx + shift[0], hy + shift[1], hz + shift[2]])
        .collect();

    Ok((shifted_atoms, shifted_h))
}

pub(crate) fn skipped_item_result(stored: &StoredLigand, reason: &str) -> BatchLigandResult {
    BatchLigandResult {
        rank: 0,
        ligand_id: stored.item.ligand_id.clone(),
        ligand_name: stored.item.name.clone(),
        source_file: stored.item.source_file.clone(),
        format: stored.item.format,
        status: BatchItemStatus::Skipped,
        heavy_atom_count: stored.item.heavy_atom_count,
        rotatable_bonds: stored.item.rotatable_bonds,
        molecular_weight: stored.item.molecular_weight,
        best_affinity_kcal: None,
        best_cnn_score: None,
        best_cnn_affinity_pk: None,
        best_native_score: None,
        best_ligand_efficiency: None,
        best_hbond_count: 0,
        best_source_engine: String::new(),
        pose_count: 0,
        elapsed_ms: 0,
        poses: Vec::new(),
        log_tail: None,
        error: Some(reason.to_string()),
        ..Default::default()
    }
}

pub(crate) fn failed_item_result(
    stored: &StoredLigand,
    elapsed_ms: u64,
    reason: String,
    log_tail: Option<String>,
) -> BatchLigandResult {
    BatchLigandResult {
        rank: 0,
        ligand_id: stored.item.ligand_id.clone(),
        ligand_name: stored.item.name.clone(),
        source_file: stored.item.source_file.clone(),
        format: stored.item.format,
        status: BatchItemStatus::Failed,
        heavy_atom_count: stored.item.heavy_atom_count,
        rotatable_bonds: stored.item.rotatable_bonds,
        molecular_weight: stored.item.molecular_weight,
        best_affinity_kcal: None,
        best_cnn_score: None,
        best_cnn_affinity_pk: None,
        best_native_score: None,
        best_ligand_efficiency: None,
        best_hbond_count: 0,
        best_source_engine: String::new(),
        pose_count: 0,
        elapsed_ms,
        poses: Vec::new(),
        log_tail,
        error: Some(reason),
        ..Default::default()
    }
}

#[derive(Serialize)]
struct BatchManifestRow<'a> {
    id: &'a str,
    receptor: &'a str,
    ligand: &'a str,
    box_json: &'a str,
}

struct PreparedCase<'a> {
    case_id: String,
    stored: &'a StoredLigand,
    complex_for_ligand: crate::ParsedComplex,
    inputs: PreppedDockingInputs,
}

fn read_case_log_tail(out_dir: &Path, case_id: &str) -> Option<String> {
    let log_path = out_dir.join("logs").join(format!("{case_id}.log"));
    let text = fs::read_to_string(log_path).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lines: Vec<&str> = trimmed.lines().collect();
    let tail_start = lines.len().saturating_sub(10);
    Some(lines[tail_start..].join("\n"))
}

struct HarvestCaseContext<'a, 'b> {
    case: &'a PreparedCase<'b>,
    case_dir: &'a Path,
    out_dir: &'a Path,
    pocket_text: &'a str,
    metals: &'a [ParsedAtom],
    spec: &'a BatchDockingSpec,
    bin: &'a ResolvedBinary,
    elapsed_ms: u64,
}

fn harvest_completed_case(
    ctx: HarvestCaseContext<'_, '_>,
) -> Result<(BatchLigandResult, StageACaseArtifacts), String> {
    let HarvestCaseContext {
        case,
        case_dir,
        out_dir,
        pocket_text,
        metals,
        spec,
        bin,
        elapsed_ms,
    } = ctx;
    let pose_cap = (!spec.export_all_poses).then_some(spec.num_modes as usize);
    let parsed = parse_apex_output_directory(ApexOutputParseContext {
        out_dir: case_dir,
        pocket_text: pocket_text.to_string(),
        complex: &case.complex_for_ligand,
        ligand_id: Some(&case.stored.item.ligand_id),
        metals,
        inputs: &case.inputs,
        pipeline: spec.pipeline,
        profile: spec.profile,
        grid_box: &spec.grid_box,
        seed_fallback: spec.seed,
        bin_path: &bin.path,
        bin_version: &bin.version,
        elapsed_ms,
        pose_cap,
        affinity_requested: None,
        resolved_bin: bin,
    })
    .map_err(|e| e.to_string())?;

    let stage_a_artifacts = StageACaseArtifacts {
        hybrid_candidates_sdf: fs::read_to_string(case_dir.join("hybrid_candidates.sdf"))
            .ok()
            .filter(|s| !s.trim().is_empty()),
        run_json_raw: fs::read_to_string(case_dir.join("run.json"))
            .ok()
            .filter(|s| !s.trim().is_empty()),
    };

    let log_tail = read_case_log_tail(out_dir, &case.case_id);
    if let Some(best) = parsed.poses.first() {
        Ok((
            BatchLigandResult {
                rank: 0,
                ligand_id: case.stored.item.ligand_id.clone(),
                ligand_name: case.stored.item.name.clone(),
                source_file: case.stored.item.source_file.clone(),
                format: case.stored.item.format,
                status: BatchItemStatus::Completed,
                heavy_atom_count: case.stored.item.heavy_atom_count,
                rotatable_bonds: case.stored.item.rotatable_bonds,
                molecular_weight: case.stored.item.molecular_weight,
                best_affinity_kcal: Some(best.affinity_kcal),
                best_cnn_score: best.cnn_score,
                best_cnn_affinity_pk: best.cnn_affinity_pk,
                best_native_score: best.native_score,
                best_ligand_efficiency: Some(best.ligand_efficiency),
                best_hbond_count: best.hbond_count,
                best_source_engine: best.source_engine.clone(),
                pose_count: parsed.poses.len(),
                elapsed_ms,
                poses: parsed.poses,
                log_tail,
                error: None,
                ..Default::default()
            },
            stage_a_artifacts,
        ))
    } else {
        Err("no valid docked poses produced".to_string())
    }
}

struct IdempotencyReserveGuard<'a> {
    state: &'a BatchRuntimeState,
    key: Option<String>,
    batch_id: String,
    committed: bool,
}

impl Drop for IdempotencyReserveGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if let Some(ref k) = self.key {
                self.state.release_idempotency_batch(k, &self.batch_id);
            }
        }
    }
}

fn finalize_stage_a_with_optional_stage_b<F>(
    core: &StudioCore,
    mut stage_a_report: BatchDockingReport,
    spec: &BatchDockingSpec,
    mut on_progress: F,
) -> BatchDockingReport
where
    F: FnMut(BatchProgressEvent) + Send,
{
    if let Some(aff_cfg) = spec.affinity.as_ref().filter(|a| a.enabled) {
        if stage_a_report.status != BatchJobStatus::Cancelled && stage_a_report.completed_ligands > 0
        {
            let top_n = aff_cfg
                .top_n_ligands
                .unwrap_or_else(|| (stage_a_report.completed_ligands.max(1)) as u32);
            match run_batch_rescore_top_with_prep(
                core,
                BatchRescoreTopRequest {
                    batch_id: stage_a_report.batch_id.clone(),
                    top_n_ligands: top_n,
                    affinity: aff_cfg.clone(),
                    kite_bin_path: spec.execution.kite_bin_path.clone(),
                },
                &spec.prep,
                &mut on_progress,
            ) {
                Ok(rescored) => return rescored,
                Err(err) => {
                    stage_a_report.boltz2_error = Some(err.to_string());
                    core.batch_state().store_report(stage_a_report.clone());
                }
            }
        }
    }
    stage_a_report
}

/// Determines whether a batch job must execute per-ligand `kite` CLI invocations instead of
/// `kite batch` (which only accepts `--mode hop|cruise|soar|apex --jobs N --output-poses N|all`).
///
/// Default balanced (`80%`) and Rust default (`100%`) CPU/Auto jobs stay on parallel `kite batch`,
/// while explicit quiet throttling (`<= 60%`), CUDA GPU mode, host calibration, `Apex+`,
/// `KITE3 Native`, and `GNINA v1.3.3 Original` route through per-ligand invocations so every
/// engine fine-tuning flag is strictly honored.
pub(crate) fn should_use_per_case_batch_runner(spec: &BatchDockingSpec) -> bool {
    matches!(
        spec.pipeline,
        ApexPipeline::DockNative | ApexPipeline::GninaOriginal
    ) || spec.profile == KiteProfile::ApexPlus
        || spec.runtime.compute_device == ComputeDevice::Cuda
        || spec.runtime.use_calibration
        || quantize_resources_pct(spec.runtime.resources_pct) == "60"
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_per_case_batch_cli_args(
    spec: &BatchDockingSpec,
    cli_mode: &str,
    receptor_path: &Path,
    gnina_receptor_pdbqt: Option<&Path>,
    lig_path: &Path,
    pocket_path: &Path,
    case_dir: &Path,
    calibration_path: Option<&Path>,
) -> Vec<String> {
    match spec.pipeline {
        ApexPipeline::DockNative => vec![
            "dock-native".to_string(),
            receptor_path.display().to_string(),
            lig_path.display().to_string(),
            pocket_path.display().to_string(),
            case_dir.display().to_string(),
        ],
        ApexPipeline::GninaOriginal => {
            let mut args = vec![
                "gnina-original".to_string(),
                "--cnn-receptor-pdb".to_string(),
                receptor_path.display().to_string(),
            ];
            let rec_pdbqt = gnina_receptor_pdbqt.unwrap_or(receptor_path);
            args.push(rec_pdbqt.display().to_string());
            args.push(lig_path.display().to_string());
            args.push(pocket_path.display().to_string());
            args.push(case_dir.display().to_string());
            args
        }
        ApexPipeline::Dock | ApexPipeline::AutoDockVina => {
            let mut args = vec![
                "dock".to_string(),
                "--mode".to_string(),
                cli_mode.to_string(),
                "--output-poses".to_string(),
                if spec.export_all_poses {
                    "all".to_string()
                } else {
                    spec.num_modes.to_string()
                },
                "--resources".to_string(),
                quantize_resources_pct(spec.runtime.resources_pct).to_string(),
                "--device".to_string(),
                device_cli_name(spec.runtime.compute_device).to_string(),
            ];
            if let Some(cal) = calibration_path {
                args.push("--calibration".to_string());
                args.push(cal.display().to_string());
            }
            args.push("--".to_string());
            args.push(receptor_path.display().to_string());
            args.push(lig_path.display().to_string());
            args.push(pocket_path.display().to_string());
            args.push(case_dir.display().to_string());
            args
        }
    }
}

/// Executes a PyRx-style virtual screening campaign via `kite batch` or per-ligand `kite` CLI.
pub fn run_batch_docking_impl<F>(
    core: &StudioCore,
    spec: BatchDockingSpec,
    mut on_progress: F,
) -> Result<BatchDockingReport, CoreError>
where
    F: FnMut(BatchProgressEvent) + Send,
{
    let batch_start = Instant::now();
    validate_complex_id(&spec.complex_id)?;
    let bundle = core.load_receptor_bundle(&spec.complex_id)?;

    if spec.ligand_ids.is_empty() {
        return Err(CoreError::EmptyLigandLibrary(
            "ligand_ids cannot be empty".to_string(),
        ));
    }

    if let Some(jobs) = spec.parallel_jobs.filter(|&j| j != 0) {
        if !(1..=4).contains(&jobs) {
            return Err(CoreError::InvalidDockingConfig {
                field: "parallel_jobs".to_string(),
                reason: format!("parallel_jobs must be in 1..=4 (or 0/null for Auto), got {jobs}"),
            });
        }
    }

    if !matches!(
        spec.pipeline,
        ApexPipeline::AutoDockVina
            | ApexPipeline::Dock
            | ApexPipeline::DockNative
            | ApexPipeline::GninaOriginal
    ) {
        return Err(CoreError::InvalidDockingConfig {
            field: "pipeline".to_string(),
            reason: "batch virtual screening supports 'dock' (KITE Apex), 'dock_native' (KITE3 Native), 'gnina_original' (GNINA v1.3.3), and 'vina' pipelines"
                .to_string(),
        });
    }

    let proxy_spec = DockingJobSpec {
        complex_id: bundle.complex.summary.id.clone(),
        ligand_id: None,
        grid_box: spec.grid_box.clone(),
        pipeline: spec.pipeline,
        num_modes: spec.num_modes,
        export_all_poses: spec.export_all_poses,
        exhaustiveness: spec.exhaustiveness,
        seed: spec.seed,
        profile: spec.profile,
        search: spec.search,
        scoring: spec.scoring,
        runtime: spec.runtime.clone(),
        prep: spec.prep.clone(),
        prepared_inputs: Default::default(),
        execution: spec.execution.clone(),
        affinity: spec.affinity.clone(),
    };
    validate_docking_spec(&proxy_spec, &bundle.complex)?;

    let batch_id = next_batch_id(&spec);
    if let Some(ref idem_key) = spec.idempotency_key {
        if let Err(Some(existing_id)) = core
            .batch_state()
            .try_reserve_idempotency_batch(idem_key, &batch_id)
        {
            if let Some(existing_report) = core.batch_state().get_report(&existing_id) {
                return Ok(existing_report);
            }
            return Err(CoreError::InvalidDockingConfig {
                field: "idempotency_key".to_string(),
                reason: format!(
                    "batch screening job {existing_id} with this idempotency_key is already running"
                ),
            });
        }
    }
    let mut idem_guard = IdempotencyReserveGuard {
        state: core.batch_state(),
        key: spec.idempotency_key.clone(),
        batch_id: batch_id.clone(),
        committed: false,
    };

    let wants_affinity = spec.affinity.as_ref().is_some_and(|a| a.enabled);
    if wants_affinity {
        // Fail fast BEFORE launching Stage A if no Boltz-2 GPU Affinity binary is available.
        let _ = resolve_affinity_binary_with_fallback(
            spec.execution.kite_bin_path.as_deref(),
            core.bundled_bin_dir(),
        )?;
    }

    let stored_ligands: Vec<StoredLigand> = {
        let reg = core.registry().read().map_err(|_| CoreError::Parse {
            id: bundle.complex.summary.id.clone(),
            reason: "session registry lock poisoned".to_string(),
        })?;
        let mut collected = Vec::with_capacity(spec.ligand_ids.len());
        for ligand_id in &spec.ligand_ids {
            let stored = reg
                .get_ligand(ligand_id)
                .cloned()
                .ok_or_else(|| CoreError::LigandNotFound(ligand_id.clone()))?;
            collected.push(stored);
        }
        collected
    };

    let (cancel_flag, _cancel_guard) = core.batch_state().register_cancel_flag(&batch_id);
    let snapshot =
        prepare_receptor_snapshot(&bundle.complex, &bundle.aux, &spec.grid_box, &spec.prep)?;
    let metals = aux_metals_to_parsed_atoms(&bundle.aux);

    if spec.pipeline == ApexPipeline::AutoDockVina {
        let stage_a_report = crate::apex::vina::run_vina_batch_docking(
            crate::apex::vina::VinaBatchRunInput {
                core,
                bundle: &bundle,
                snapshot: &snapshot,
                metals: &metals,
                stored_ligands: &stored_ligands,
                spec: &spec,
                batch_id: &batch_id,
                cancel_flag,
                batch_start,
            },
            &mut on_progress,
        )?;
        idem_guard.committed = true;
        return Ok(finalize_stage_a_with_optional_stage_b(
            core,
            stage_a_report,
            &spec,
            on_progress,
        ));
    }

    let cli_mode = match spec.pipeline {
        ApexPipeline::DockNative => "dock-native",
        ApexPipeline::GninaOriginal => "gnina-original",
        ApexPipeline::Dock | ApexPipeline::AutoDockVina => profile_cli_name(spec.profile)?,
    };
    let calibration_path_resolved: Option<PathBuf> =
        if spec.pipeline == ApexPipeline::Dock && spec.runtime.use_calibration {
            let cal_path = spec
                .runtime
                .calibration_file
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(default_calibration_cache_path);
            if !cal_path.is_file() {
                return Err(CoreError::InvalidDockingConfig {
                    field: "runtime.calibration_file".to_string(),
                    reason: format!(
                        "calibration file not found at {}; run `Calibrate Host` first",
                        cal_path.display()
                    ),
                });
            }
            Some(cal_path)
        } else {
            None
        };
    let bin = resolve_kite_binary_for_job(
        spec.execution.kite_bin_path.as_deref(),
        spec.profile,
        wants_affinity,
    )?;
    if spec.pipeline == ApexPipeline::Dock
        && spec.profile == KiteProfile::ApexPlus
        && !bin.supports_apex_plus
    {
        return Err(CoreError::InvalidDockingConfig {
            field: "profile".to_string(),
            reason: format!(
                "Apex+ profile requires `kite-apex-plus-aff`, but resolved binary `{}` does not advertise `apex+`",
                clean_display_path(&bin.path)
            ),
        });
    }
    let temp_guard = TempDirGuard::create("kite_studio_batch")?;

    let base_inputs = PreppedDockingInputs {
        complex_id: snapshot.base_report.complex_id.clone(),
        ligand_atoms: Vec::new(),
        ligand_bonds: Vec::new(),
        ligand_torsions: Vec::new(),
        receptor_atoms: snapshot.receptor_atoms.clone(),
        flexible_hinges: snapshot.flexible_hinges.clone(),
        prep_report: snapshot.base_report.clone(),
    };

    let receptor_path = temp_guard.path.join("receptor.pdb");
    write_filtered_receptor_pdb(&receptor_path, &base_inputs, bundle.complex.centroid)?;
    let gnina_receptor_pdbqt_path: Option<PathBuf> =
        if spec.pipeline == ApexPipeline::GninaOriginal {
            let p = temp_guard.path.join("receptor_auto.pdbqt");
            write_auto_receptor_pdbqt(&p, &base_inputs, bundle.complex.centroid)?;
            Some(p)
        } else {
            None
        };
    let pocket_fmt = match spec.pipeline {
        ApexPipeline::DockNative | ApexPipeline::GninaOriginal => PocketFormat::BoxJson,
        ApexPipeline::Dock | ApexPipeline::AutoDockVina => spec.execution.pocket_format,
    };
    let (pocket_path, pocket_text) =
        write_pocket_file(&temp_guard.path, &spec.grid_box, pocket_fmt)?;
    let pocket_filename = pocket_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("box.json")
        .to_string();

    let target_box_center = [
        f64::from(spec.grid_box.center[0]) - bundle.complex.centroid[0],
        f64::from(spec.grid_box.center[1]) - bundle.complex.centroid[1],
        f64::from(spec.grid_box.center[2]) - bundle.complex.centroid[2],
    ];

    let total_ligands = stored_ligands.len();
    let mut pre_failed: BTreeMap<usize, BatchLigandResult> = BTreeMap::new();
    let mut prepared_cases: Vec<(usize, PreparedCase<'_>)> = Vec::new();
    let mut manifest_rows: Vec<BatchManifestRow<'_>> = Vec::new();
    let mut used_case_ids: BTreeSet<String> = BTreeSet::new();

    // Hold filenames safely so BatchManifestRow can borrow them.
    struct CaseEntryMeta<'a> {
        orig_idx: usize,
        case_id: String,
        lig_filename: String,
        stored: &'a StoredLigand,
        complex_for_ligand: crate::ParsedComplex,
        inputs: PreppedDockingInputs,
    }
    let mut entry_metas: Vec<CaseEntryMeta<'_>> = Vec::new();

    for (orig_idx, stored_lig) in stored_ligands.iter().enumerate() {
        let lig_t0 = Instant::now();
        match shift_ligand_to_box_center(stored_lig, target_box_center) {
            Err(err_msg) => {
                pre_failed.insert(
                    orig_idx,
                    failed_item_result(
                        stored_lig,
                        lig_t0.elapsed().as_millis() as u64,
                        err_msg,
                        None,
                    ),
                );
            }
            Ok((shifted_atoms, shifted_h)) => {
                let lig_inputs = prepare_batch_ligand_inputs_from_snapshot(
                    &snapshot,
                    &shifted_atoms,
                    Some(&stored_lig.parsed.bonds),
                    &shifted_h,
                    &spec.prep,
                );
                let case_id = allocate_batch_case_id(
                    &stored_lig.item.ligand_id,
                    orig_idx,
                    &mut used_case_ids,
                );
                let lig_filename = format!("{case_id}.sdf");
                let lig_path = temp_guard.path.join(&lig_filename);
                let mut lig_complex = bundle.complex.clone();
                lig_complex.ligand_atoms = shifted_atoms;
                lig_complex.summary.ligand_atom_count = lig_complex.ligand_atoms.len();
                lig_complex.summary.ligand_res = stored_lig.item.name.clone();

                let explicit_orders = (!stored_lig.parsed.bond_orders.is_empty())
                    .then_some(stored_lig.parsed.bond_orders.as_slice());

                write_ligand_kekule_sdf(
                    &lig_path,
                    &stored_lig.item.name,
                    &lig_complex.ligand_atoms,
                    &lig_inputs.ligand_bonds,
                    explicit_orders,
                    bundle.complex.centroid,
                    None,
                )?;

                entry_metas.push(CaseEntryMeta {
                    orig_idx,
                    case_id,
                    lig_filename,
                    stored: stored_lig,
                    complex_for_ligand: lig_complex,
                    inputs: lig_inputs,
                });
            }
        }
    }

    for meta in &entry_metas {
        manifest_rows.push(BatchManifestRow {
            id: &meta.case_id,
            receptor: "receptor.pdb",
            ligand: &meta.lig_filename,
            box_json: &pocket_filename,
        });
    }

    // Consume entry_metas safely into prepared_cases after writing manifest.json.
    let manifest_path = temp_guard.path.join("manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest_rows)?;
    fs::write(&manifest_path, manifest_json).map_err(|source| CoreError::Io {
        path: manifest_path.display().to_string(),
        source,
    })?;

    for meta in entry_metas {
        prepared_cases.push((
            meta.orig_idx,
            PreparedCase {
                case_id: meta.case_id,
                stored: meta.stored,
                complex_for_ligand: meta.complex_for_ligand,
                inputs: meta.inputs,
            },
        ));
    }

    let mut completed_ligands = 0usize;
    let mut failed_ligands = pre_failed.len();
    let mut harvested: BTreeMap<usize, BatchLigandResult> = BTreeMap::new();
    for (orig_idx, res) in pre_failed {
        harvested.insert(orig_idx, res);
    }

    on_progress(BatchProgressEvent {
        batch_id: batch_id.clone(),
        status: BatchJobStatus::Running,
        total_ligands,
        completed_ligands,
        failed_ligands,
        current_ligand_id: prepared_cases.first().map(|(_, c)| c.stored.item.ligand_id.clone()),
        current_ligand_name: prepared_cases.first().map(|(_, c)| c.stored.item.name.clone()),
        latest_result: None,
        elapsed_ms: batch_start.elapsed().as_millis() as u64,
    });

    let mut was_cancelled = false;
    let out_dir = temp_guard.path.join("out");
    let mut stage_a_artifacts_by_ligand: BTreeMap<String, StageACaseArtifacts> = BTreeMap::new();

    let use_per_case_runner = should_use_per_case_batch_runner(&spec);
    if !prepared_cases.is_empty() && use_per_case_runner {
        fs::create_dir_all(&out_dir).map_err(|source| CoreError::Io {
            path: out_dir.display().to_string(),
            source,
        })?;
        let deadline = Instant::now() + Duration::from_secs(spec.execution.timeout_secs.max(1));
        for (idx, (orig_idx, case)) in prepared_cases.iter().enumerate() {
            if cancel_flag.load(Ordering::Relaxed) || Instant::now() >= deadline {
                was_cancelled = cancel_flag.load(Ordering::Relaxed);
                for (rem_orig, rem_case) in &prepared_cases[idx..] {
                    if !harvested.contains_key(rem_orig) {
                        harvested.insert(
                            *rem_orig,
                            skipped_item_result(rem_case.stored, "Cancelled by user"),
                        );
                    }
                }
                if !was_cancelled {
                    let kind_label = match spec.pipeline {
                        ApexPipeline::DockNative => "kite3 dock-native",
                        ApexPipeline::GninaOriginal => "kite gnina-original",
                        _ => "kite dock",
                    };
                    return Err(CoreError::ExternalBinaryFailed {
                        message: format!(
                            "{kind_label} batch timed out after {}s",
                            spec.execution.timeout_secs
                        ),
                        detail: None,
                    });
                }
                break;
            }

            let lig_path = temp_guard.path.join(format!("{}.sdf", case.case_id));
            let case_dir = out_dir.join(&case.case_id);
            let remaining_secs = deadline
                .saturating_duration_since(Instant::now())
                .as_secs()
                .max(1);
            let needs_gpu_permit = (spec.pipeline == ApexPipeline::Dock
                && (spec.profile == KiteProfile::ApexPlus
                    || spec.runtime.compute_device == ComputeDevice::Cuda))
                || (spec.pipeline == ApexPipeline::GninaOriginal
                    && spec.runtime.compute_device == ComputeDevice::Cuda);
            let _gpu_permit = if needs_gpu_permit {
                Some(acquire_gpu_permit(
                    Some(&cancel_flag),
                    Duration::from_secs(remaining_secs),
                )?)
            } else {
                None
            };
            let case_t0 = Instant::now();
            let args = build_per_case_batch_cli_args(
                &spec,
                cli_mode,
                &receptor_path,
                gnina_receptor_pdbqt_path.as_deref(),
                &lig_path,
                &pocket_path,
                &case_dir,
                calibration_path_resolved.as_deref(),
            );
            let case_res = run_command_with_cancel(
                &bin.path,
                &args,
                Some(&spec.runtime),
                remaining_secs,
                Some(&cancel_flag),
            );
            let case_ms = case_t0.elapsed().as_millis() as u64;

            if cancel_flag.load(Ordering::Relaxed) {
                was_cancelled = true;
                for (rem_orig, rem_case) in &prepared_cases[idx..] {
                    if !harvested.contains_key(rem_orig) {
                        harvested.insert(
                            *rem_orig,
                            skipped_item_result(rem_case.stored, "Cancelled by user"),
                        );
                    }
                }
                break;
            }

            match case_res {
                Ok(out) if out.success && case_dir.join("run.json").is_file() && case_dir.join("poses.sdf").is_file() => {
                    match harvest_completed_case(HarvestCaseContext {
                        case,
                        case_dir: &case_dir,
                        out_dir: &out_dir,
                        pocket_text: &pocket_text,
                        metals: &metals,
                        spec: &spec,
                        bin: &bin,
                        elapsed_ms: case_ms,
                    }) {
                        Ok((item_res, arts)) => {
                            completed_ligands += 1;
                            stage_a_artifacts_by_ligand
                                .insert(item_res.ligand_id.clone(), arts);
                            harvested.insert(*orig_idx, item_res.clone());
                            on_progress(BatchProgressEvent {
                                batch_id: batch_id.clone(),
                                status: BatchJobStatus::Running,
                                total_ligands,
                                completed_ligands,
                                failed_ligands,
                                current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                                current_ligand_name: Some(case.stored.item.name.clone()),
                                latest_result: Some(item_res),
                                elapsed_ms: batch_start.elapsed().as_millis() as u64,
                            });
                        }
                        Err(reason) => {
                            failed_ligands += 1;
                            let res = failed_item_result(case.stored, case_ms, reason, None);
                            harvested.insert(*orig_idx, res.clone());
                            on_progress(BatchProgressEvent {
                                batch_id: batch_id.clone(),
                                status: BatchJobStatus::Running,
                                total_ligands,
                                completed_ligands,
                                failed_ligands,
                                current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                                current_ligand_name: Some(case.stored.item.name.clone()),
                                latest_result: Some(res),
                                elapsed_ms: batch_start.elapsed().as_millis() as u64,
                            });
                        }
                    }
                }
                Ok(out) => {
                    failed_ligands += 1;
                    let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    let exit_msg = match spec.pipeline {
                        ApexPipeline::DockNative => {
                            format!("kite dock-native exited with {:?}", out.exit_code)
                        }
                        ApexPipeline::GninaOriginal => {
                            format!("kite gnina-original exited with {:?}", out.exit_code)
                        }
                        _ => format!("kite dock --mode {cli_mode} exited with {:?}", out.exit_code),
                    };
                    let res = failed_item_result(
                        case.stored,
                        case_ms,
                        exit_msg,
                        (!err_tail.is_empty()).then_some(err_tail),
                    );
                    harvested.insert(*orig_idx, res.clone());
                    on_progress(BatchProgressEvent {
                        batch_id: batch_id.clone(),
                        status: BatchJobStatus::Running,
                        total_ligands,
                        completed_ligands,
                        failed_ligands,
                        current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                        current_ligand_name: Some(case.stored.item.name.clone()),
                        latest_result: Some(res),
                        elapsed_ms: batch_start.elapsed().as_millis() as u64,
                    });
                }
                Err(e) => {
                    failed_ligands += 1;
                    let res = failed_item_result(case.stored, case_ms, e.to_string(), None);
                    harvested.insert(*orig_idx, res.clone());
                    on_progress(BatchProgressEvent {
                        batch_id: batch_id.clone(),
                        status: BatchJobStatus::Running,
                        total_ligands,
                        completed_ligands,
                        failed_ligands,
                        current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                        current_ligand_name: Some(case.stored.item.name.clone()),
                        latest_result: Some(res),
                        elapsed_ms: batch_start.elapsed().as_millis() as u64,
                    });
                }
            }
        }
    } else if !prepared_cases.is_empty() {
        let mut args = vec![
            "batch".to_string(),
            "--mode".to_string(),
            cli_mode.to_string(),
            "--output-poses".to_string(),
            if spec.export_all_poses {
                "all".to_string()
            } else {
                spec.num_modes.to_string()
            },
        ];
        if let Some(j) = spec.parallel_jobs.filter(|&n| (1..=4).contains(&n)) {
            args.push("--jobs".to_string());
            args.push(j.to_string());
        }
        args.push(manifest_path.display().to_string());
        args.push(out_dir.display().to_string());

        let mut child = spawn_kite_command(&bin.path, &args, Some(&spec.runtime))?;
        let mut job_guard = JobObjectGuard::new_kill_on_close().inspect(|g| {
            let _ = g.attach_child(&child);
        });
        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let out_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut r) = stdout_pipe {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        });
        let err_handle = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut r) = stderr_pipe {
                let _ = r.read_to_end(&mut buf);
            }
            buf
        });

        let deadline = Instant::now() + Duration::from_secs(spec.execution.timeout_secs.max(1));
        let mut timed_out = false;

        let exit_status = loop {
            // Poll newly finished case directories live
            for (orig_idx, case) in &prepared_cases {
                if harvested.contains_key(orig_idx) {
                    continue;
                }
                let case_dir = out_dir.join(&case.case_id);
                let run_file = case_dir.join("run.json");
                let sdf_file = case_dir.join("poses.sdf");
                let run_ready = run_file.is_file()
                    && sdf_file.is_file()
                    && fs::read_to_string(&run_file)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .is_some_and(|v| v.get("status").and_then(|s| s.as_str()) == Some("complete"));
                if run_ready {
                    if let Ok((item_res, arts)) = harvest_completed_case(HarvestCaseContext {
                        case,
                        case_dir: &case_dir,
                        out_dir: &out_dir,
                        pocket_text: &pocket_text,
                        metals: &metals,
                        spec: &spec,
                        bin: &bin,
                        elapsed_ms: batch_start.elapsed().as_millis() as u64,
                    }) {
                        completed_ligands += 1;
                        stage_a_artifacts_by_ligand.insert(item_res.ligand_id.clone(), arts);
                        harvested.insert(*orig_idx, item_res.clone());
                        on_progress(BatchProgressEvent {
                            batch_id: batch_id.clone(),
                            status: BatchJobStatus::Running,
                            total_ligands,
                            completed_ligands,
                            failed_ligands,
                            current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                            current_ligand_name: Some(case.stored.item.name.clone()),
                            latest_result: Some(item_res),
                            elapsed_ms: batch_start.elapsed().as_millis() as u64,
                        });
                    }
                }
            }

            if cancel_flag.load(Ordering::Relaxed) {
                was_cancelled = true;
                kill_and_reap_child(&mut child);
                drop(job_guard.take());
                break None;
            }

            match child.try_wait() {
                Ok(Some(st)) => break Some(st),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        kill_and_reap_child(&mut child);
                        drop(job_guard.take());
                        break None;
                    }
                    std::thread::sleep(Duration::from_millis(120));
                }
                Err(e) => {
                    kill_and_reap_child(&mut child);
                    drop(job_guard.take());
                    let _ = out_handle.join();
                    let _ = err_handle.join();
                    return Err(CoreError::ExternalBinaryFailed {
                        message: format!("failed waiting on kite batch: {e}"),
                        detail: None,
                    });
                }
            }
        };

        drop(job_guard.take());
        let stdout_bytes = out_handle.join().unwrap_or_default();
        let stderr_bytes = err_handle.join().unwrap_or_default();

        if timed_out {
            let err_tail = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "kite batch timed out after {}s",
                    spec.execution.timeout_secs
                ),
                detail: (!err_tail.is_empty()).then_some(err_tail),
            });
        }

        // Check if binary failed fatally before even writing batch_summary.json
        let summary_path = out_dir.join("batch_summary.json");
        let summary_val: Option<serde_json::Value> = fs::read_to_string(&summary_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());

        if !was_cancelled && summary_val.is_none() && !exit_status.is_some_and(|s| s.success()) {
            let stderr_tail = String::from_utf8_lossy(&stderr_bytes).trim().to_string();
            let stdout_tail = String::from_utf8_lossy(&stdout_bytes).trim().to_string();
            let detail = (!stderr_tail.is_empty()).then_some(stderr_tail).or_else(|| {
                (!stdout_tail.is_empty()).then_some(stdout_tail)
            });
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "kite batch failed with status {:?}",
                    exit_status.and_then(|s| s.code())
                ),
                detail,
            });
        }

        // Build lookup from batch_summary.json if present
        let mut summary_by_id: BTreeMap<String, (bool, Option<String>, u64)> = BTreeMap::new();
        if let Some(arr) = summary_val
            .as_ref()
            .and_then(|v| v.get("cases"))
            .and_then(|c| c.as_array())
        {
            for item in arr {
                if let Some(cid) = item.get("id").and_then(|v| v.as_str()) {
                    let ok = item.get("success").and_then(|v| v.as_bool()).unwrap_or(false);
                    let err = item.get("error").and_then(|v| v.as_str()).map(|s| s.to_string());
                    let secs = item
                        .get("elapsed_seconds")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0);
                    summary_by_id.insert(cid.to_string(), (ok, err, (secs * 1000.0).round() as u64));
                }
            }
        }

        for (orig_idx, case) in &prepared_cases {
            if harvested.contains_key(orig_idx) {
                continue;
            }
            let case_dir = out_dir.join(&case.case_id);
            let run_file = case_dir.join("run.json");
            let sdf_file = case_dir.join("poses.sdf");

            if was_cancelled {
                let run_ready = run_file.is_file()
                    && sdf_file.is_file()
                    && fs::read_to_string(&run_file)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .is_some_and(|v| v.get("status").and_then(|s| s.as_str()) == Some("complete"));
                if run_ready {
                    if let Ok((item_res, arts)) = harvest_completed_case(HarvestCaseContext {
                        case,
                        case_dir: &case_dir,
                        out_dir: &out_dir,
                        pocket_text: &pocket_text,
                        metals: &metals,
                        spec: &spec,
                        bin: &bin,
                        elapsed_ms: 0,
                    }) {
                        completed_ligands += 1;
                        stage_a_artifacts_by_ligand.insert(item_res.ligand_id.clone(), arts);
                        harvested.insert(*orig_idx, item_res);
                        continue;
                    }
                }
                harvested.insert(
                    *orig_idx,
                    skipped_item_result(case.stored, "Cancelled by user"),
                );
                continue;
            }

            let summary_meta = summary_by_id.get(&case.case_id);
            let case_ms = summary_meta.map(|m| m.2).unwrap_or(0);
            if run_file.is_file() && sdf_file.is_file() {
                match harvest_completed_case(HarvestCaseContext {
                    case,
                    case_dir: &case_dir,
                    out_dir: &out_dir,
                    pocket_text: &pocket_text,
                    metals: &metals,
                    spec: &spec,
                    bin: &bin,
                    elapsed_ms: case_ms,
                }) {
                    Ok((item_res, arts)) => {
                        completed_ligands += 1;
                        stage_a_artifacts_by_ligand.insert(item_res.ligand_id.clone(), arts);
                        harvested.insert(*orig_idx, item_res.clone());
                        on_progress(BatchProgressEvent {
                            batch_id: batch_id.clone(),
                            status: BatchJobStatus::Running,
                            total_ligands,
                            completed_ligands,
                            failed_ligands,
                            current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                            current_ligand_name: Some(case.stored.item.name.clone()),
                            latest_result: Some(item_res),
                            elapsed_ms: batch_start.elapsed().as_millis() as u64,
                        });
                    }
                    Err(reason) => {
                        failed_ligands += 1;
                        let log_tail = read_case_log_tail(&out_dir, &case.case_id);
                        let res = failed_item_result(case.stored, case_ms, reason, log_tail);
                        harvested.insert(*orig_idx, res.clone());
                        on_progress(BatchProgressEvent {
                            batch_id: batch_id.clone(),
                            status: BatchJobStatus::Running,
                            total_ligands,
                            completed_ligands,
                            failed_ligands,
                            current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                            current_ligand_name: Some(case.stored.item.name.clone()),
                            latest_result: Some(res),
                            elapsed_ms: batch_start.elapsed().as_millis() as u64,
                        });
                    }
                }
            } else {
                failed_ligands += 1;
                let log_tail = read_case_log_tail(&out_dir, &case.case_id);
                let reason = summary_meta
                    .and_then(|m| m.1.clone())
                    .unwrap_or_else(|| "kite batch case failed without output".to_string());
                let res = failed_item_result(case.stored, case_ms, reason, log_tail);
                harvested.insert(*orig_idx, res.clone());
                on_progress(BatchProgressEvent {
                    batch_id: batch_id.clone(),
                    status: BatchJobStatus::Running,
                    total_ligands,
                    completed_ligands,
                    failed_ligands,
                    current_ligand_id: Some(case.stored.item.ligand_id.clone()),
                    current_ligand_name: Some(case.stored.item.name.clone()),
                    latest_result: Some(res),
                    elapsed_ms: batch_start.elapsed().as_millis() as u64,
                });
            }
        }
    }

    let results = finalize_batch_results(harvested);

    let job_status = if was_cancelled {
        BatchJobStatus::Cancelled
    } else if completed_ligands == 0 && failed_ligands > 0 {
        BatchJobStatus::Failed
    } else {
        BatchJobStatus::Completed
    };

    let report = BatchDockingReport {
        batch_id: batch_id.clone(),
        complex_id: bundle.complex.summary.id,
        status: job_status,
        engine_mode: match spec.pipeline {
            ApexPipeline::DockNative => "kite3:dock-native".to_string(),
            ApexPipeline::GninaOriginal => "gnina-original".to_string(),
            _ => format!("kite-apex:{cli_mode}"),
        },
        pipeline: spec.pipeline,
        binary_path: super::external::clean_display_path(&bin.path),
        binary_version: bin.version,
        profile: spec.profile,
        scoring_function: spec.scoring.scoring_function,
        grid_box: spec.grid_box.clone(),
        prep: spec.prep.clone(),
        ligand_centroid: [
            bundle.complex.centroid[0] as f32,
            bundle.complex.centroid[1] as f32,
            bundle.complex.centroid[2] as f32,
        ],
        seed: spec.seed,
        total_ligands,
        completed_ligands,
        failed_ligands,
        elapsed_ms: batch_start.elapsed().as_millis() as u64,
        results,
        ..Default::default()
    };

    core.batch_state()
        .store_stage_a_artifacts(&batch_id, stage_a_artifacts_by_ligand);
    core.batch_state().store_report(report.clone());
    idem_guard.committed = true;

    if spec.affinity.as_ref().is_some_and(|a| a.enabled) && !was_cancelled && completed_ligands > 0
    {
        return Ok(finalize_stage_a_with_optional_stage_b(
            core,
            report,
            &spec,
            on_progress,
        ));
    }

    on_progress(BatchProgressEvent {
        batch_id,
        status: job_status,
        total_ligands,
        completed_ligands,
        failed_ligands,
        current_ligand_id: None,
        current_ligand_name: None,
        latest_result: None,
        elapsed_ms: report.elapsed_ms,
    });

    Ok(report)
}

#[derive(Serialize)]
struct RescoreBatchManifestItem {
    receptor: String,
    ligand_ref: String,
    dock_dir: String,
    top_k: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    msa: Vec<String>,
}

#[derive(Serialize)]
struct ScoreBatchManifestItem {
    case: String,
    receptor: String,
    ligand: String,
    ligand_ref: String,
    top_k: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    msa: Vec<String>,
}

fn validate_affinity_config(cfg: &AffinityConfig) -> Result<(), CoreError> {
    super::validate_affinity_config(cfg)
}

/// Executes Stage B warm-GPU Boltz-2 Affinity rescoring across the Top-N hits of a stored batch report.
pub(crate) fn run_batch_rescore_top_impl<F>(
    core: &StudioCore,
    req: BatchRescoreTopRequest,
    on_progress: F,
) -> Result<BatchDockingReport, CoreError>
where
    F: FnMut(BatchProgressEvent) + Send,
{
    let prep = core
        .get_batch_report(&req.batch_id)
        .map(|r| r.prep)
        .unwrap_or_default();
    run_batch_rescore_top_with_prep(core, req, &prep, on_progress)
}

pub(crate) fn run_batch_rescore_top_with_prep<F>(
    core: &StudioCore,
    req: BatchRescoreTopRequest,
    prep: &PrepConfig,
    mut on_progress: F,
) -> Result<BatchDockingReport, CoreError>
where
    F: FnMut(BatchProgressEvent) + Send,
{
    validate_affinity_config(&req.affinity)?;
    let mut report = core.get_batch_report(&req.batch_id)?;
    let top_n = req.top_n_ligands.max(1) as usize;

    // Reset prior Stage B affinity annotations cleanly before selecting and scoring the new Top-N slice.
    report.boltz2_affinity_enabled = false;
    report.boltz2_rescored_count = 0;
    report.boltz2_gpu_device = None;
    report.boltz2_error = None;
    let mut selected_indices: Vec<usize> = Vec::with_capacity(top_n);
    for (idx, row) in report.results.iter_mut().enumerate() {
        row.boltz2_affinity_rank = None;
        row.boltz2_hybrid_pk = None;
        row.boltz2_hybrid_s_rank = None;
        row.boltz2_best_s_rank = None;
        row.boltz2_best_p_bind = None;
        row.boltz2_msa_source = None;
        row.poses
            .retain(|p| p.pose_origin != PoseOrigin::AppendedHybridCandidate);
        row.pose_count = row.poses.len();
        for p in &mut row.poses {
            p.boltz2_affinity = None;
            p.hybrid_slot = None;
            p.hybrid_role = None;
        }
        if row.status == BatchItemStatus::Completed {
            if row.screening_rank.is_none() {
                row.screening_rank = Some(row.rank);
            }
            if !row.poses.is_empty() && selected_indices.len() < top_n {
                selected_indices.push(idx);
            }
        }
    }
    if selected_indices.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "batch_id".to_string(),
            reason: format!(
                "batch {:?} contains no completed ligands with poses to rescore",
                req.batch_id
            ),
        });
    }

    let stage_start = Instant::now();
    let bundle = core.load_receptor_bundle(&report.complex_id)?;
    let metals = aux_metals_to_parsed_atoms(&bundle.aux);
    let snapshot = prepare_receptor_snapshot(&bundle.complex, &bundle.aux, &report.grid_box, prep)?;

    let mut aff_bin = resolve_affinity_binary_with_fallback(
        req.kite_bin_path.as_deref(),
        core.bundled_bin_dir(),
    )?;
    let mut auto_msa_fallback_loop = false;
    if req.affinity.msa_mode == AffinityMsaMode::AutoMmseqs2
        && aff_bin.tier != ApexBinaryTier::AffinityOnly
    {
        if let Some(companion) = discover_affinity_binaries(core.bundled_bin_dir())
            .into_iter()
            .find(|b| b.tier == ApexBinaryTier::AffinityOnly)
        {
            if let Ok(resolved) = resolve_affinity_binary(Some(&companion.path), core.bundled_bin_dir())
            {
                aff_bin = resolved;
            } else {
                auto_msa_fallback_loop = true;
            }
        } else {
            auto_msa_fallback_loop = true;
        }
    }

    let temp_guard = TempDirGuard::create("kite_studio_batch_stage2")?;
    let base_inputs = PreppedDockingInputs {
        complex_id: snapshot.base_report.complex_id.clone(),
        ligand_atoms: Vec::new(),
        ligand_bonds: Vec::new(),
        ligand_torsions: Vec::new(),
        receptor_atoms: snapshot.receptor_atoms.clone(),
        flexible_hinges: snapshot.flexible_hinges.clone(),
        prep_report: snapshot.base_report.clone(),
    };
    let rec_pdb = temp_guard.path.join("receptor.pdb");
    write_filtered_receptor_pdb(&rec_pdb, &base_inputs, bundle.complex.centroid)?;

    let staged_msas = match req.affinity.msa_mode {
        AffinityMsaMode::LocalA3m => stage_msa_inputs(&temp_guard.path, &req.affinity)?,
        _ => Vec::new(),
    };

    let registry_snapshot: BTreeMap<String, StoredLigand> = core
        .registry()
        .read()
        .map(|reg| {
            selected_indices
                .iter()
                .filter_map(|&idx| {
                    let lid = &report.results[idx].ligand_id;
                    reg.get_ligand(lid).cloned().map(|s| (lid.clone(), s))
                })
                .collect()
        })
        .unwrap_or_default();

    struct Stage2CaseMeta {
        result_idx: usize,
        case_id: String,
        case_dir: std::path::PathBuf,
        lig_ref_path: std::path::PathBuf,
        poses_path: std::path::PathBuf,
        lig_complex: crate::ParsedComplex,
        lig_inputs: PreppedDockingInputs,
        run_json_val: serde_json::Value,
    }

    let target_box_center = [
        f64::from(report.grid_box.center[0]) - bundle.complex.centroid[0],
        f64::from(report.grid_box.center[1]) - bundle.complex.centroid[1],
        f64::from(report.grid_box.center[2]) - bundle.complex.centroid[2],
    ];

    let mut used_case_ids = BTreeSet::new();
    let mut staged_cases: Vec<Stage2CaseMeta> = Vec::with_capacity(selected_indices.len());
    for (order, &result_idx) in selected_indices.iter().enumerate() {
        let row = &report.results[result_idx];
        let case_id = allocate_batch_case_id(&row.ligand_id, order, &mut used_case_ids);
        let case_dir = temp_guard.path.join(&case_id);
        fs::create_dir_all(&case_dir).map_err(|source| CoreError::Io {
            path: case_dir.display().to_string(),
            source,
        })?;

        let (ref_atoms, explicit_orders, lig_inputs) =
            if let Some(stored) = registry_snapshot.get(&row.ligand_id) {
                if let Ok((shifted_atoms, shifted_h)) =
                    shift_ligand_to_box_center(stored, target_box_center)
                {
                    let inputs = prepare_batch_ligand_inputs_from_snapshot(
                        &snapshot,
                        &shifted_atoms,
                        Some(&stored.parsed.bonds),
                        &shifted_h,
                        prep,
                    );
                    let orders = (!stored.parsed.bond_orders.is_empty())
                        .then(|| stored.parsed.bond_orders.clone());
                    (shifted_atoms, orders, inputs)
                } else {
                    return Err(CoreError::InvalidDockingConfig {
                        field: "ligand_id".to_string(),
                        reason: format!("ligand {:?} has invalid 3D coordinates", row.ligand_id),
                    });
                }
            } else {
                return Err(CoreError::LigandNotFound(row.ligand_id.clone()));
            };

        let mut lig_complex = bundle.complex.clone();
        lig_complex.ligand_atoms = ref_atoms;
        lig_complex.summary.ligand_atom_count = lig_complex.ligand_atoms.len();
        lig_complex.summary.ligand_res = row.ligand_name.clone();

        let lig_ref_path = case_dir.join("ligand_ref.sdf");
        write_ligand_kekule_sdf(
            &lig_ref_path,
            &row.ligand_name,
            &lig_complex.ligand_atoms,
            &lig_inputs.ligand_bonds,
            explicit_orders.as_deref(),
            bundle.complex.centroid,
            Some(&row.poses[0].coords_centered),
        )?;

        let poses_path = case_dir.join("poses.sdf");
        write_multi_pose_kekule_sdf(
            &poses_path,
            &row.ligand_name,
            &lig_complex.ligand_atoms,
            &lig_inputs.ligand_bonds,
            explicit_orders.as_deref(),
            bundle.complex.centroid,
            &row.poses,
        )?;

        let prior_arts = core
            .batch_state()
            .get_stage_a_artifact(&req.batch_id, &row.ligand_id);
        if let Some(hyb_sdf) = prior_arts
            .as_ref()
            .and_then(|a| a.hybrid_candidates_sdf.as_deref())
        {
            let hyb_path = case_dir.join("hybrid_candidates.sdf");
            fs::write(&hyb_path, hyb_sdf).map_err(|source| CoreError::Io {
                path: hyb_path.display().to_string(),
                source,
            })?;
        }

        let ranked_poses_json: Vec<serde_json::Value> = row
            .poses
            .iter()
            .enumerate()
            .map(|(pi, p)| {
                serde_json::json!({
                    "cnn_rank": p.cnn_rank.unwrap_or((pi as u32) + 1),
                    "cnn_score": p.cnn_score,
                    "cnn_affinity_pk": p.cnn_affinity_pk,
                    "native_score": p.native_score.unwrap_or(p.affinity_kcal),
                    "pool_index": p.pool_index.unwrap_or(pi as u32),
                    "source_engine": p.source_engine,
                    "engine_rank": p.engine_rank,
                })
            })
            .collect();
        let mut run_json_val = serde_json::json!({
            "status": "complete",
            "engine": row.best_source_engine,
            "ranked_poses": ranked_poses_json,
        });
        if let Some(pk_prior) = row.best_cnn_affinity_pk {
            run_json_val["top1_cnn_affinity_pk"] = serde_json::json!(pk_prior);
        }
        if let Some(orig_raw) = prior_arts
            .as_ref()
            .and_then(|a| a.run_json_raw.as_deref())
        {
            if let Ok(serde_json::Value::Object(orig_map)) = serde_json::from_str(orig_raw) {
                if let Some(pk) = orig_map.get("top1_cnn_affinity_pk") {
                    run_json_val["top1_cnn_affinity_pk"] = pk.clone();
                }
                if let Some(anchor) = orig_map.get("physical_anchor") {
                    run_json_val["physical_anchor"] = anchor.clone();
                }
            }
        }
        let run_json_path = case_dir.join("run.json");
        fs::write(&run_json_path, serde_json::to_vec_pretty(&run_json_val)?)
            .map_err(|source| CoreError::Io {
                path: run_json_path.display().to_string(),
                source,
            })?;

        staged_cases.push(Stage2CaseMeta {
            result_idx,
            case_id,
            case_dir,
            lig_ref_path,
            poses_path,
            lig_complex,
            lig_inputs,
            run_json_val,
        });
    }

    on_progress(BatchProgressEvent {
        batch_id: report.batch_id.clone(),
        status: BatchJobStatus::Running,
        total_ligands: staged_cases.len(),
        completed_ligands: 0,
        failed_ligands: 0,
        current_ligand_id: staged_cases
            .first()
            .map(|c| report.results[c.result_idx].ligand_id.clone()),
        current_ligand_name: Some(
            staged_cases
                .first()
                .map(|c| format!("Stage B Boltz-2 GPU · {}", report.results[c.result_idx].ligand_name))
                .unwrap_or_else(|| "Stage B Boltz-2 GPU".to_string()),
        ),
        latest_result: None,
        elapsed_ms: stage_start.elapsed().as_millis() as u64,
    });

    let (cancel_flag, _cancel_guard) = core.batch_state().register_or_reuse_cancel_flag(&report.batch_id);
    let out_jsonl_path = temp_guard.path.join("stage2_out.jsonl");

    if auto_msa_fallback_loop {
        for (idx, case) in staged_cases.iter().enumerate() {
            if cancel_flag.load(Ordering::Relaxed) {
                return Err(CoreError::ExternalBinaryFailed {
                    message: "Boltz-2 Stage B batch rescore cancelled by user".to_string(),
                    detail: None,
                });
            }
            on_progress(BatchProgressEvent {
                batch_id: report.batch_id.clone(),
                status: BatchJobStatus::Running,
                total_ligands: staged_cases.len(),
                completed_ligands: idx,
                failed_ligands: 0,
                current_ligand_id: Some(report.results[case.result_idx].ligand_id.clone()),
                current_ligand_name: Some(format!(
                    "Stage B Boltz-2 GPU · {}",
                    report.results[case.result_idx].ligand_name
                )),
                latest_result: None,
                elapsed_ms: stage_start.elapsed().as_millis() as u64,
            });
            let out_json = case.case_dir.join("affinity_summary.json");
            let out_csv = case.case_dir.join("affinity_results.csv");
            invoke_rescore_cli(
                &aff_bin,
                &case.case_dir,
                &rec_pdb,
                &case.poses_path,
                Some(&case.lig_ref_path),
                &case.case_id,
                &req.affinity,
                &out_json,
                &out_csv,
                None,
                Some(&cancel_flag),
            )?;
        }
    } else {
        let _gpu_permit = acquire_gpu_permit(Some(&cancel_flag), Duration::from_secs(1200))?;
        let manifest_path = temp_guard.path.join("stage2_manifest.json");
        let rec_str = rec_pdb.display().to_string();
        let mut args: Vec<String> = Vec::new();

        if aff_bin.tier == ApexBinaryTier::AffinityOnly {
            let items: Vec<ScoreBatchManifestItem> = staged_cases
                .iter()
                .map(|c| {
                    let row = &report.results[c.result_idx];
                    let k = req
                        .affinity
                        .top_k
                        .map(|n| n as usize)
                        .unwrap_or_else(|| row.poses.len().max(1));
                    ScoreBatchManifestItem {
                        case: c.case_id.clone(),
                        receptor: rec_str.clone(),
                        ligand: c.poses_path.display().to_string(),
                        ligand_ref: c.lig_ref_path.display().to_string(),
                        top_k: k,
                        msa: staged_msas.clone(),
                    }
                })
                .collect();
            fs::write(&manifest_path, serde_json::to_string_pretty(&items)?).map_err(|source| {
                CoreError::Io {
                    path: manifest_path.display().to_string(),
                    source,
                }
            })?;
            args.push("score-batch".to_string());
            super::commands::rescore::append_affinity_msa_and_featurizer_flags(
                &temp_guard.path,
                &req.affinity,
                aff_bin.tier,
                false,
                req.affinity.msa_mode == AffinityMsaMode::AutoMmseqs2,
                false,
                &mut args,
            )?;
            args.push("--output-jsonl".to_string());
            args.push(out_jsonl_path.display().to_string());
            args.push(manifest_path.display().to_string());
        } else {
            let items: Vec<RescoreBatchManifestItem> = staged_cases
                .iter()
                .map(|c| {
                    let row = &report.results[c.result_idx];
                    let k = req
                        .affinity
                        .top_k
                        .map(|n| n as usize)
                        .unwrap_or_else(|| row.poses.len().max(1));
                    RescoreBatchManifestItem {
                        receptor: rec_str.clone(),
                        ligand_ref: c.lig_ref_path.display().to_string(),
                        dock_dir: c.case_dir.display().to_string(),
                        top_k: k,
                        msa: staged_msas.clone(),
                    }
                })
                .collect();
            fs::write(&manifest_path, serde_json::to_string_pretty(&items)?).map_err(|source| {
                CoreError::Io {
                    path: manifest_path.display().to_string(),
                    source,
                }
            })?;
            args.push("rescore-batch".to_string());
            args.push("--affinity-mode".to_string());
            args.push(req.affinity.mode.as_cli_str().to_string());
            args.push("--top-k".to_string());
            args.push(match req.affinity.top_k {
                Some(k) if k >= 1 => k.to_string(),
                _ => "all".to_string(),
            });
            super::commands::rescore::append_affinity_msa_and_featurizer_flags(
                &temp_guard.path,
                &req.affinity,
                aff_bin.tier,
                true,
                false,
                false,
                &mut args,
            )?;
            args.push("--output-jsonl".to_string());
            args.push(out_jsonl_path.display().to_string());
            args.push(manifest_path.display().to_string());
        }

        let mut last_emitted_done = 0usize;
        let out = run_command_with_poll(
            &aff_bin.path,
            &args,
            None,
            1200,
            Some(&cancel_flag),
            Duration::from_millis(150),
            || {
                let mut done_on_disk = staged_cases
                    .iter()
                    .filter(|c| c.case_dir.join("affinity_summary.json").is_file())
                    .count();
                if done_on_disk == 0 && out_jsonl_path.is_file() {
                    if let Ok(raw) = fs::read_to_string(&out_jsonl_path) {
                        done_on_disk = raw.lines().filter(|l| !l.trim().is_empty()).count();
                    }
                }
                if done_on_disk > last_emitted_done && !staged_cases.is_empty() {
                    last_emitted_done = done_on_disk.min(staged_cases.len());
                    let cur_case = staged_cases
                        .get(last_emitted_done.min(staged_cases.len() - 1));
                    let lig_id = cur_case.map(|c| report.results[c.result_idx].ligand_id.clone());
                    let lig_name = cur_case
                        .map(|c| format!("Stage B Boltz-2 GPU · {}", report.results[c.result_idx].ligand_name))
                        .unwrap_or_else(|| "Stage B Boltz-2 GPU".to_string());
                    on_progress(BatchProgressEvent {
                        batch_id: report.batch_id.clone(),
                        status: BatchJobStatus::Running,
                        total_ligands: staged_cases.len(),
                        completed_ligands: last_emitted_done,
                        failed_ligands: 0,
                        current_ligand_id: lig_id,
                        current_ligand_name: Some(lig_name),
                        latest_result: None,
                        elapsed_ms: stage_start.elapsed().as_millis() as u64,
                    });
                }
            },
        )?;
        if !out.success {
            let err_tail = String::from_utf8_lossy(&out.stderr).trim().to_string();
            let out_tail = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return Err(CoreError::ExternalBinaryFailed {
                message: format!(
                    "{} Stage B batch rescore failed with status {:?}",
                    clean_display_path(&aff_bin.path),
                    out.exit_code
                ),
                detail: if !err_tail.is_empty() {
                    Some(err_tail)
                } else if !out_tail.is_empty() {
                    Some(out_tail)
                } else {
                    None
                },
            });
        }
    }

    let mut jsonl_by_case: HashMap<String, String> = HashMap::new();
    let mut duplicate_cases: HashSet<String> = HashSet::new();
    let mut jsonl_in_order: Vec<String> = Vec::new();
    if out_jsonl_path.is_file() {
        let jsonl_raw = fs::read_to_string(&out_jsonl_path).map_err(|source| CoreError::Io {
            path: out_jsonl_path.display().to_string(),
            source,
        })?;
        for line in jsonl_raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
                if let Some(cid) = val
                    .get("case")
                    .or_else(|| val.get("case_id"))
                    .and_then(|v| v.as_str())
                {
                    if jsonl_by_case.contains_key(cid) {
                        duplicate_cases.insert(cid.to_string());
                        jsonl_by_case.remove(cid);
                    } else if !duplicate_cases.contains(cid) {
                        jsonl_by_case.insert(cid.to_string(), trimmed.to_string());
                    }
                }
            }
            jsonl_in_order.push(trimmed.to_string());
        }
    }

    let mut rescored_count = 0usize;
    let mut stage2_failures = 0usize;
    let mut detected_gpu_device: Option<String> = None;

    for (order, case) in staged_cases.iter().enumerate() {
        let row = &mut report.results[case.result_idx];
        if duplicate_cases.contains(&case.case_id) {
            stage2_failures += 1;
            let msg = format!(
                "Boltz-2 Stage B output contained ambiguous duplicate case_id '{}'",
                case.case_id
            );
            row.error = Some(match row.error.take() {
                Some(prev) => format!("{prev}; {msg}"),
                None => msg,
            });
            continue;
        }
        let aff_json_path = case.case_dir.join("affinity_summary.json");
        let aff_csv_path = case.case_dir.join("affinity_results.csv");
        let aff_json_opt = fs::read_to_string(&aff_json_path)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| jsonl_by_case.get(&case.case_id).cloned())
            .or_else(|| {
                if jsonl_by_case.is_empty()
                    && duplicate_cases.is_empty()
                    && jsonl_in_order.len() == staged_cases.len()
                {
                    jsonl_in_order.get(order).cloned()
                } else {
                    None
                }
            });
        let Some(aff_json) = aff_json_opt else {
            stage2_failures += 1;
            let msg = "Boltz-2 Stage B output missing affinity_summary.json / JSONL entry";
            row.error = Some(match row.error.take() {
                Some(prev) => format!("{prev}; {msg}"),
                None => msg.to_string(),
            });
            continue;
        };

        let aff_csv = fs::read_to_string(&aff_csv_path).ok();
        let hybrid_sdf = fs::read_to_string(case.case_dir.join("hybrid_candidates.sdf")).ok();
        let mut synthetic = DockingJobResult {
            complex_id: report.complex_id.clone(),
            ligand_id: Some(row.ligand_id.clone()),
            poses: row.poses.clone(),
            ..Default::default()
        };

        match reconcile_affinity_onto_result(AffinityReconcileContext {
            result: &mut synthetic,
            complex: &case.lig_complex,
            metals: &metals,
            inputs: &case.lig_inputs,
            affinity_summary_json: &aff_json,
            affinity_results_csv: aff_csv.as_deref(),
            hybrid_candidates_sdf: hybrid_sdf.as_deref(),
            run_json: Some(&case.run_json_val),
            default_mode: req.affinity.mode,
            aff_bin: &aff_bin,
        }) {
            Ok(()) => {
                row.poses = synthetic.poses;
                row.pose_count = row.poses.len();
                if let Some(summary) = synthetic.boltz2_affinity {
                    if detected_gpu_device.is_none() && !summary.gpu_device.trim().is_empty() {
                        detected_gpu_device = Some(summary.gpu_device.clone());
                    }
                    row.boltz2_best_s_rank = summary.best_s_rank;
                    row.boltz2_best_p_bind = summary.best_p_bind;
                    row.boltz2_msa_source = Some(summary.msa_source.clone());
                    if let Some(hc) = summary.hybrid_consensus {
                        row.boltz2_hybrid_s_rank = Some(hc.hybrid_s_rank);
                        row.boltz2_hybrid_pk = Some(hc.hybrid_pk);
                    } else if summary.affinity_mode == AffinityMode::Hybrid {
                        row.boltz2_hybrid_s_rank = summary.hybrid_s_rank;
                        row.boltz2_hybrid_pk = summary.hybrid_pk;
                    }
                }
                rescored_count += 1;
                let row_snapshot = row.clone();
                on_progress(BatchProgressEvent {
                    batch_id: report.batch_id.clone(),
                    status: BatchJobStatus::Running,
                    total_ligands: staged_cases.len(),
                    completed_ligands: rescored_count,
                    failed_ligands: stage2_failures,
                    current_ligand_id: Some(row_snapshot.ligand_id.clone()),
                    current_ligand_name: Some(row_snapshot.ligand_name.clone()),
                    latest_result: Some(row_snapshot),
                    elapsed_ms: stage_start.elapsed().as_millis() as u64,
                });
            }
            Err(err) => {
                stage2_failures += 1;
                let msg = format!("Boltz-2 Stage B reconciliation failed: {err}");
                row.error = Some(match row.error.take() {
                    Some(prev) => format!("{prev}; {msg}"),
                    None => msg,
                });
            }
        }
    }

    if rescored_count == 0 {
        return Err(CoreError::ExternalBinaryFailed {
            message: format!(
                "Boltz-2 Stage B batch rescore failed for all {} selected hits",
                staged_cases.len()
            ),
            detail: selected_indices
                .first()
                .and_then(|&i| report.results[i].error.clone()),
        });
    }

    // Assign boltz2_affinity_rank (1..=K) sorted by descending hybrid S_rank / best S_rank.
    let mut ranked_aff_indices: Vec<usize> = report
        .results
        .iter()
        .enumerate()
        .filter(|(_, r)| r.boltz2_hybrid_s_rank.or(r.boltz2_best_s_rank).is_some())
        .map(|(i, _)| i)
        .collect();
    ranked_aff_indices.sort_by(|&ia, &ib| {
        let ra = &report.results[ia];
        let rb = &report.results[ib];
        let sa = ra.boltz2_hybrid_s_rank.or(ra.boltz2_best_s_rank).unwrap_or(f32::NEG_INFINITY);
        let sb = rb.boltz2_hybrid_s_rank.or(rb.boltz2_best_s_rank).unwrap_or(f32::NEG_INFINITY);
        sb.total_cmp(&sa)
            .then_with(|| {
                let pa = ra.boltz2_best_p_bind.unwrap_or(f32::NEG_INFINITY);
                let pb = rb.boltz2_best_p_bind.unwrap_or(f32::NEG_INFINITY);
                pb.total_cmp(&pa)
            })
            .then_with(|| ra.rank.cmp(&rb.rank))
    });
    for (aff_rank_idx, row_idx) in ranked_aff_indices.into_iter().enumerate() {
        report.results[row_idx].boltz2_affinity_rank = Some(aff_rank_idx + 1);
    }

    report.boltz2_affinity_enabled = true;
    report.boltz2_rescored_count = rescored_count;
    report.boltz2_gpu_device = Some(
        detected_gpu_device.unwrap_or_else(|| "GPU (unspecified)".to_string()),
    );
    report.elapsed_ms = report
        .elapsed_ms
        .saturating_add(stage_start.elapsed().as_millis() as u64);

    core.batch_state().store_report(report.clone());
    on_progress(BatchProgressEvent {
        batch_id: report.batch_id.clone(),
        status: report.status,
        total_ligands: staged_cases.len(),
        completed_ligands: rescored_count,
        failed_ligands: stage2_failures,
        current_ligand_id: None,
        current_ligand_name: None,
        latest_result: None,
        elapsed_ms: report.elapsed_ms,
    });

    Ok(report)
}

struct ResolvedMultiTarget {
    complex_id: String,
    title: String,
    grid_box: GridBox,
    box_source: String,
    ligand_centroid: [f32; 3],
    prep: PrepConfig,
    ligand_ids: Vec<String>,
}

fn validate_custom_grid_box(complex_id: &str, gb: &GridBox) -> Result<(), CoreError> {
    let finite_all = gb.center.iter().all(|v| v.is_finite())
        && gb.size.iter().all(|v| v.is_finite())
        && gb.padding_angstrom.is_finite();
    if !finite_all || gb.size.iter().any(|&s| s <= 0.5 || s > 200.0) {
        return Err(CoreError::InvalidDockingConfig {
            field: format!("targets.{complex_id}.grid_box"),
            reason: format!(
                "Invalid GridBox dimensions for target '{complex_id}': size must be within (0.5, 200.0] A."
            ),
        });
    }
    Ok(())
}

fn resolve_multi_protein_target(
    core: &StudioCore,
    target: &MultiProteinTargetSpec,
    default_prep: &PrepConfig,
) -> Result<ResolvedMultiTarget, CoreError> {
    let cid = target.complex_id.trim();
    validate_complex_id(cid)?;
    let bundle = core.load_receptor_bundle(cid)?;
    let title = core
        .list_complexes()
        .into_iter()
        .find(|c| c.id.eq_ignore_ascii_case(cid))
        .map(|c| c.title)
        .unwrap_or_else(|| cid.to_string());
    let padding = target
        .padding_angstrom
        .filter(|p| p.is_finite() && *p >= 0.0 && *p <= 30.0)
        .unwrap_or(4.0);
    let mode_raw = target
        .box_mode
        .as_deref()
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();

    let (grid_box, box_source) = if let Some(gb) = target.grid_box.clone() {
        validate_custom_grid_box(cid, &gb)?;
        (gb, "custom".to_string())
    } else if mode_raw == "blind" {
        let gb = core.whole_receptor_grid_box(cid, padding)?;
        (gb, "blind".to_string())
    } else if bundle.complex.ligand_atoms.is_empty() {
        let gb = core.whole_receptor_grid_box(cid, padding)?;
        (gb, "blind_fallback".to_string())
    } else {
        match core.auto_grid_box(cid, padding) {
            Ok(gb) => (gb, "auto_ligand".to_string()),
            Err(CoreError::NoLigandAtoms(_)) => {
                let gb = core.whole_receptor_grid_box(cid, padding)?;
                (gb, "blind_fallback".to_string())
            }
            Err(other) => return Err(other),
        }
    };

    Ok(ResolvedMultiTarget {
        complex_id: bundle.complex.summary.id.clone(),
        title,
        grid_box,
        box_source,
        ligand_centroid: [
            bundle.complex.centroid[0] as f32,
            bundle.complex.centroid[1] as f32,
            bundle.complex.centroid[2] as f32,
        ],
        prep: target.prep.clone().unwrap_or_else(|| default_prep.clone()),
        ligand_ids: target.ligand_ids.clone().unwrap_or_default(),
    })
}

pub(crate) fn resolve_target_ligand_assignments(
    all_ligands: &[LigandLibraryItem],
    shared_ligand_ids: &[String],
    target_overrides: &[Vec<String>],
) -> Result<(Vec<Vec<String>>, Vec<LigandLibraryItem>), CoreError> {
    if all_ligands.is_empty() {
        return Err(CoreError::EmptyLigandLibrary(
            "Upload or select at least one ligand (.sdf/.mol2) before multi-protein docking."
                .to_string(),
        ));
    }

    let validate_list = |ids: &[String]| -> Result<Vec<String>, CoreError> {
        let mut out = Vec::with_capacity(ids.len());
        let mut seen = HashSet::new();
        for raw in ids {
            let trimmed = raw.trim();
            if trimmed.is_empty() || !seen.insert(trimmed.to_string()) {
                continue;
            }
            if !all_ligands.iter().any(|l| l.ligand_id == trimmed) {
                return Err(CoreError::LigandNotFound(trimmed.to_string()));
            }
            out.push(trimmed.to_string());
        }
        Ok(out)
    };

    let shared_resolved = if shared_ligand_ids.is_empty() {
        Vec::new()
    } else {
        validate_list(shared_ligand_ids)?
    };
    let all_ids: Vec<String> = all_ligands.iter().map(|l| l.ligand_id.clone()).collect();

    let mut per_target: Vec<Vec<String>> = Vec::with_capacity(target_overrides.len());
    let mut union_set: HashSet<String> = HashSet::new();
    let mut union_order: Vec<String> = Vec::new();

    for raw_override in target_overrides {
        let assigned = if !raw_override.is_empty() {
            validate_list(raw_override)?
        } else if !shared_resolved.is_empty() {
            shared_resolved.clone()
        } else {
            all_ids.clone()
        };
        if assigned.is_empty() {
            return Err(CoreError::EmptyLigandLibrary(
                "Upload or select at least one ligand (.sdf/.mol2) before multi-protein docking."
                    .to_string(),
            ));
        }
        for lid in &assigned {
            if union_set.insert(lid.clone()) {
                union_order.push(lid.clone());
            }
        }
        per_target.push(assigned);
    }

    let mut matrix_ligands = Vec::with_capacity(union_order.len());
    for lid in &union_order {
        if let Some(item) = all_ligands.iter().find(|l| l.ligand_id == *lid) {
            matrix_ligands.push(item.clone());
        }
    }
    if matrix_ligands.is_empty() {
        return Err(CoreError::EmptyLigandLibrary(
            "Upload or select at least one ligand (.sdf/.mol2) before multi-protein docking."
                .to_string(),
        ));
    }
    Ok((per_target, matrix_ligands))
}

pub(crate) fn build_selectivity_matrix_rows(
    ligands: &[LigandLibraryItem],
    targets: &[MultiProteinTargetReport],
) -> Vec<MultiProteinMatrixRow> {
    let mut rows: Vec<MultiProteinMatrixRow> = ligands
        .iter()
        .map(|lig| {
            let mut cells = Vec::with_capacity(targets.len());
            let mut scored_targets: Vec<(f32, String)> = Vec::new();
            for tgt in targets {
                if let Some(res) = tgt.results.iter().find(|r| r.ligand_id == lig.ligand_id) {
                    if let Some(aff) = res.best_affinity_kcal.filter(|v| v.is_finite()) {
                        scored_targets.push((aff, tgt.complex_id.clone()));
                    }
                    cells.push(MultiProteinMatrixCell {
                        complex_id: tgt.complex_id.clone(),
                        ligand_id: lig.ligand_id.clone(),
                        status: res.status,
                        rank_in_target: res.rank,
                        best_affinity_kcal: res.best_affinity_kcal,
                        best_cnn_score: res.best_cnn_score,
                        best_cnn_affinity_pk: res.best_cnn_affinity_pk,
                        best_native_score: res.best_native_score,
                        boltz2_hybrid_pk: res.boltz2_hybrid_pk,
                        best_hbond_count: res.best_hbond_count,
                        pose_count: res.pose_count,
                        error: res.error.clone(),
                    });
                } else {
                    cells.push(MultiProteinMatrixCell {
                        complex_id: tgt.complex_id.clone(),
                        ligand_id: lig.ligand_id.clone(),
                        status: if tgt.status == BatchJobStatus::Failed {
                            BatchItemStatus::Failed
                        } else {
                            BatchItemStatus::Skipped
                        },
                        error: tgt.error.clone(),
                        ..Default::default()
                    });
                }
            }

            scored_targets
                .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let (best_complex_id, best_affinity_kcal) = scored_targets
                .first()
                .map(|(s, cid)| (Some(cid.clone()), Some(*s)))
                .unwrap_or((None, None));
            let selectivity_delta_kcal = if scored_targets.len() >= 2 {
                Some((scored_targets[1].0 - scored_targets[0].0).max(0.0))
            } else {
                None
            };

            let scored_target_count = scored_targets.len();
            let total_target_count = targets.len();
            let coverage_pct = if total_target_count > 0 {
                ((scored_target_count as f32 / total_target_count as f32) * 100.0).clamp(0.0, 100.0)
            } else {
                0.0
            };

            MultiProteinMatrixRow {
                ligand_id: lig.ligand_id.clone(),
                ligand_name: lig.name.clone(),
                format: lig.format,
                best_complex_id,
                best_affinity_kcal,
                selectivity_delta_kcal,
                scored_target_count,
                total_target_count,
                coverage_pct,
                cells,
            }
        })
        .collect();

    rows.sort_by(|a, b| match (a.best_affinity_kcal, b.best_affinity_kcal) {
        (Some(sa), Some(sb)) => sa
            .partial_cmp(&sb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.ligand_name.cmp(&b.ligand_name)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.ligand_name.cmp(&b.ligand_name),
    });
    rows
}

/// Executes multi-protein (`M × N`) selectivity matrix docking where each target protein is docked
/// inside its own resolved binding pocket (`custom`, crystal `auto`, or `blind`).
pub(crate) fn run_multi_protein_batch_docking_impl<F>(
    core: &StudioCore,
    spec: MultiProteinBatchSpec,
    mut on_progress: F,
) -> Result<MultiProteinBatchReport, CoreError>
where
    F: FnMut(MultiProteinBatchProgressEvent) + Send,
{
    // When a declarative CampaignSpec is attached, run the single canonical resolver first so
    // dry-run preflight and actual execution are guaranteed 100% identical.
    let mut campaign_sha256: Option<String> = None;
    let campaign_snapshot = spec.campaign.clone();
    let mut effective_spec = spec;
    if effective_spec.campaign.is_some() {
        let plan = core.resolve_campaign(&effective_spec)?;
        if !plan.ready {
            if let Some(err_diag) = plan.errors.first() {
                return Err(match err_diag.code.as_str() {
                    "CAMPAIGN_APO_BLIND_UNCONFIRMED" => {
                        CoreError::CampaignApoBlindUnconfirmed(err_diag.message.clone())
                    }
                    "CAMPAIGN_EMPTY_TARGET" => {
                        CoreError::CampaignEmptyTarget(err_diag.message.clone())
                    }
                    "CAMPAIGN_UNRESOLVED_SET" => {
                        CoreError::CampaignUnresolvedSet(err_diag.message.clone())
                    }
                    "LIGAND_NOT_FOUND" => CoreError::LigandNotFound(err_diag.message.clone()),
                    _ => CoreError::InvalidDockingConfig {
                        field: "campaign".to_string(),
                        reason: err_diag.message.clone(),
                    },
                });
            }
            return Err(CoreError::InvalidDockingConfig {
                field: "campaign".to_string(),
                reason: "Campaign preflight plan is not ready for execution.".to_string(),
            });
        }
        campaign_sha256 = Some(plan.campaign_sha256.clone());
        let target_prep_map: std::collections::HashMap<String, Option<PrepConfig>> = effective_spec
            .targets
            .iter()
            .map(|t| (t.complex_id.trim().to_ascii_uppercase(), t.prep.clone()))
            .collect();
        effective_spec.targets = plan
            .targets
            .iter()
            .map(|rt| MultiProteinTargetSpec {
                complex_id: rt.complex_id.clone(),
                grid_box: Some(rt.grid_box.clone()),
                box_mode: Some(rt.box_mode.clone()),
                padding_angstrom: Some(rt.grid_box.padding_angstrom),
                prep: target_prep_map
                    .get(&rt.complex_id.to_ascii_uppercase())
                    .cloned()
                    .flatten(),
                ligand_ids: Some(rt.ligand_ids.clone()),
            })
            .collect();
        effective_spec.ligand_ids = plan.unique_ligand_ids.clone();
    }
    let spec = effective_spec;

    if spec.targets.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "targets".to_string(),
            reason: "Select at least one target receptor for multi-protein docking.".to_string(),
        });
    }
    if spec.targets.len() > MAX_MULTI_PROTEIN_TARGETS {
        return Err(CoreError::InvalidDockingConfig {
            field: "targets".to_string(),
            reason: format!(
                "Multi-protein docking supports at most {MAX_MULTI_PROTEIN_TARGETS} receptors per run."
            ),
        });
    }

    let mut seen_targets = HashSet::new();
    let mut resolved_targets = Vec::with_capacity(spec.targets.len());
    for target in &spec.targets {
        let norm_id = target.complex_id.trim().to_ascii_uppercase();
        if norm_id.is_empty() || !seen_targets.insert(norm_id) {
            continue;
        }
        resolved_targets.push(resolve_multi_protein_target(core, target, &spec.prep)?);
    }
    if resolved_targets.is_empty() {
        return Err(CoreError::InvalidDockingConfig {
            field: "targets".to_string(),
            reason: "No valid target receptors provided.".to_string(),
        });
    }

    let all_ligands = core.list_ligands();
    let raw_overrides: Vec<Vec<String>> = resolved_targets
        .iter()
        .map(|t| t.ligand_ids.clone())
        .collect();
    let (per_target_ligands, selected_ligands) =
        resolve_target_ligand_assignments(&all_ligands, &spec.ligand_ids, &raw_overrides)?;
    for (target, assigned) in resolved_targets.iter_mut().zip(per_target_ligands) {
        target.ligand_ids = assigned;
    }

    let total_targets = resolved_targets.len();
    let total_ligands = selected_ligands.len();
    let total_pairs: usize = resolved_targets.iter().map(|t| t.ligand_ids.len()).sum();

    let seq = MATRIX_SEQ.fetch_add(1, Ordering::Relaxed);
    let seed_sig = format!(
        "{}:{}:{}",
        resolved_targets
            .iter()
            .map(|t| format!("{}({})", t.complex_id, t.ligand_ids.len()))
            .collect::<Vec<_>>()
            .join(","),
        total_pairs,
        spec.seed
    );
    let matrix_id = format!("matrix_{seq:04}_{:08x}", fnv1a32(seed_sig.as_bytes()));
    let (cancel_flag, _cancel_guard) = core.batch_state.register_cancel_flag(&matrix_id);

    let t_start = Instant::now();
    on_progress(MultiProteinBatchProgressEvent {
        matrix_id: matrix_id.clone(),
        status: BatchJobStatus::Running,
        total_targets,
        completed_targets: 0,
        current_target_index: 0,
        current_complex_id: resolved_targets[0].complex_id.clone(),
        total_pairs,
        completed_pairs: 0,
        failed_pairs: 0,
        current_ligand_id: None,
        current_ligand_name: None,
        elapsed_ms: 0,
    });

    let mut target_reports: Vec<MultiProteinTargetReport> = Vec::with_capacity(total_targets);
    let mut completed_targets = 0usize;
    let mut completed_pairs_acc = 0usize;
    let mut failed_pairs_acc = 0usize;
    let mut engine_mode = String::new();
    let mut any_cancelled = false;

    for (t_idx, target) in resolved_targets.iter().enumerate() {
        if cancel_flag.load(Ordering::Relaxed) {
            any_cancelled = true;
            break;
        }

        let inner_spec = BatchDockingSpec {
            complex_id: target.complex_id.clone(),
            ligand_ids: target.ligand_ids.clone(),
            grid_box: target.grid_box.clone(),
            pipeline: spec.pipeline,
            num_modes: spec.num_modes,
            export_all_poses: spec.export_all_poses,
            parallel_jobs: spec.parallel_jobs,
            exhaustiveness: spec.exhaustiveness,
            seed: spec.seed,
            profile: spec.profile,
            search: spec.search,
            scoring: spec.scoring,
            runtime: spec.runtime.clone(),
            prep: target.prep.clone(),
            execution: spec.execution.clone(),
            affinity: spec.affinity.clone(),
            idempotency_key: None,
        };

        let target_started = Instant::now();
        let batch_state_ref = &core.batch_state;
        let matrix_id_ref = matrix_id.as_str();
        let target_cid_ref = target.complex_id.as_str();
        let prior_completed = completed_pairs_acc;
        let prior_failed = failed_pairs_acc;
        let inner_res = run_batch_docking_impl(core, inner_spec, |ev| {
            batch_state_ref.set_matrix_active_inner(matrix_id_ref, Some(ev.batch_id.clone()));
            if cancel_flag.load(Ordering::Relaxed) {
                batch_state_ref.request_cancel(Some(&ev.batch_id));
            }
            on_progress(MultiProteinBatchProgressEvent {
                matrix_id: matrix_id_ref.to_string(),
                status: BatchJobStatus::Running,
                total_targets,
                completed_targets,
                current_target_index: t_idx,
                current_complex_id: target_cid_ref.to_string(),
                total_pairs,
                completed_pairs: (prior_completed + ev.completed_ligands).min(total_pairs),
                failed_pairs: prior_failed + ev.failed_ligands,
                current_ligand_id: ev.current_ligand_id,
                current_ligand_name: ev.current_ligand_name,
                elapsed_ms: t_start.elapsed().as_millis() as u64,
            });
        });
        core.batch_state.set_matrix_active_inner(&matrix_id, None);

        match inner_res {
            Ok(rep) => {
                if engine_mode.is_empty() {
                    engine_mode = rep.engine_mode.clone();
                }
                completed_pairs_acc += rep.completed_ligands;
                failed_pairs_acc += rep.failed_ligands;
                if rep.status == BatchJobStatus::Cancelled {
                    any_cancelled = true;
                }
                completed_targets += 1;
                target_reports.push(MultiProteinTargetReport {
                    complex_id: target.complex_id.clone(),
                    title: target.title.clone(),
                    batch_id: rep.batch_id,
                    status: rep.status,
                    grid_box: rep.grid_box,
                    box_source: target.box_source.clone(),
                    ligand_centroid: rep.ligand_centroid,
                    total_ligands: rep.total_ligands,
                    completed_ligands: rep.completed_ligands,
                    failed_ligands: rep.failed_ligands,
                    elapsed_ms: rep.elapsed_ms,
                    results: rep.results,
                    error: None,
                });
            }
            Err(err) => {
                let target_lig_count = target.ligand_ids.len();
                failed_pairs_acc += target_lig_count;
                target_reports.push(MultiProteinTargetReport {
                    complex_id: target.complex_id.clone(),
                    title: target.title.clone(),
                    batch_id: String::new(),
                    status: BatchJobStatus::Failed,
                    grid_box: target.grid_box.clone(),
                    box_source: target.box_source.clone(),
                    ligand_centroid: target.ligand_centroid,
                    total_ligands: target_lig_count,
                    completed_ligands: 0,
                    failed_ligands: target_lig_count,
                    elapsed_ms: target_started.elapsed().as_millis() as u64,
                    results: Vec::new(),
                    error: Some(err.to_string()),
                });
            }
        }

        if any_cancelled || cancel_flag.load(Ordering::Relaxed) {
            any_cancelled = true;
            break;
        }
    }

    let matrix_rows = build_selectivity_matrix_rows(&selected_ligands, &target_reports);
    let status = if any_cancelled {
        BatchJobStatus::Cancelled
    } else if completed_pairs_acc == 0 && failed_pairs_acc > 0 {
        BatchJobStatus::Failed
    } else {
        BatchJobStatus::Completed
    };
    let elapsed_ms = t_start.elapsed().as_millis() as u64;

    let report = MultiProteinBatchReport {
        matrix_id: matrix_id.clone(),
        status,
        engine_mode: if engine_mode.is_empty() {
            format!("{:?}", spec.pipeline).to_ascii_lowercase()
        } else {
            engine_mode
        },
        pipeline: spec.pipeline,
        profile: spec.profile,
        scoring_function: spec.scoring.scoring_function,
        seed: spec.seed,
        total_targets,
        completed_targets,
        total_ligands,
        total_pairs,
        completed_pairs: completed_pairs_acc,
        failed_pairs: failed_pairs_acc,
        elapsed_ms,
        targets: target_reports,
        matrix_rows,
        campaign_sha256,
        campaign_snapshot,
    };

    core.batch_state.store_matrix_report(report.clone());
    on_progress(MultiProteinBatchProgressEvent {
        matrix_id,
        status,
        total_targets,
        completed_targets,
        current_target_index: completed_targets.saturating_sub(1),
        current_complex_id: report
            .targets
            .last()
            .map(|t| t.complex_id.clone())
            .unwrap_or_default(),
        total_pairs,
        completed_pairs: completed_pairs_acc,
        failed_pairs: failed_pairs_acc,
        current_ligand_id: None,
        current_ligand_name: None,
        elapsed_ms,
    });

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::ParsedLigand;
    use kite_proto::{LigandFormat, LigandLibraryItem};

    #[test]
    fn sanitize_case_id_handles_reserved_names_and_punctuation() {
        let mut used = BTreeSet::new();
        assert_eq!(allocate_batch_case_id("CON", 0, &mut used), "CON_1");
        assert_eq!(allocate_batch_case_id("logs", 1, &mut used), "logs_2");
        assert_eq!(allocate_batch_case_id("lig a/b", 2, &mut used), "lig_a_b");
        assert_eq!(allocate_batch_case_id("-bad", 3, &mut used), "L_-bad");
    }

    #[test]
    fn shift_ligand_re_centers_to_box_center() {
        let stored = StoredLigand {
            item: LigandLibraryItem {
                ligand_id: "L1".to_string(),
                name: "Test".to_string(),
                source_file: "t.sdf".to_string(),
                format: LigandFormat::Sdf,
                heavy_atom_count: 1,
                total_atom_count: 1,
                rotatable_bonds: 0,
                molecular_weight: 12.0,
                formula: "C".to_string(),
                has_3d_coords: false,
                fnv1a_hex: "00000001".to_string(),
                properties: BTreeMap::new(),
                atoms: Vec::new(),
                bonds: Vec::new(),
            },
            parsed: ParsedLigand {
                name: "Test".to_string(),
                format: LigandFormat::Sdf,
                atoms: vec![ParsedAtom {
                    id: crate::CanonicalAtomId {
                        model: 1,
                        chain: "L".to_string(),
                        res_seq: 1,
                        ins_code: ' ',
                        res_name: "LIG".to_string(),
                        atom_name: "C1".to_string(),
                        alt_loc: ' ',
                    },
                    serial: 1,
                    x: 100.0,
                    y: 200.0,
                    z: -50.0,
                    elem: "C".to_string(),
                    is_hetatm: true,
                }],
                bonds: Vec::new(),
                bond_orders: Vec::new(),
                explicit_h: Vec::new(),
                total_atom_count: 1,
                rotatable_bonds: 0,
                molecular_weight: 12.0,
                formula: "C".to_string(),
                has_3d_coords: false,
                fnv1a_hex: "00000001".to_string(),
                properties: BTreeMap::new(),
            },
        };
        let (shifted, _) = shift_ligand_to_box_center(&stored, [5.0, -3.0, 2.0]).unwrap();
        assert!((shifted[0].x - 5.0).abs() < 1e-4);
        assert!((shifted[0].y - (-3.0)).abs() < 1e-4);
        assert!((shifted[0].z - 2.0).abs() < 1e-4);
    }

    #[test]
    fn batch_runtime_state_bounds_reports_clears_cancel_and_tracks_idempotency() {
        let state = BatchRuntimeState::new();
        {
            let (_flag, _guard) = state.register_cancel_flag("batch_temp");
            assert!(state.request_cancel(Some("batch_temp")));
        }
        assert!(!state.request_cancel(Some("batch_temp")));

        for idx in 0..(MAX_STORED_BATCH_REPORTS + 4) {
            state.store_report(BatchDockingReport {
                batch_id: format!("b_{idx}"),
                ..Default::default()
            });
        }
        assert!(state.get_report("b_0").is_none());
        assert!(state.get_report("b_3").is_none());
        assert!(state.get_report("b_4").is_some());
        assert!(state.get_report(&format!("b_{}", MAX_STORED_BATCH_REPORTS + 3)).is_some());

        state.record_idempotency_batch("idem-1", &format!("b_{}", MAX_STORED_BATCH_REPORTS + 3));
        assert_eq!(
            state.lookup_idempotency_batch("idem-1").as_deref(),
            Some(format!("b_{}", MAX_STORED_BATCH_REPORTS + 3).as_str())
        );
        state.record_idempotency_batch("idem-evicted", "b_0");
        assert!(state.lookup_idempotency_batch("idem-evicted").is_none());
    }

    #[test]
    fn stage_a_artifacts_store_evicts_and_replaces_cleanly() {
        let state = BatchRuntimeState::new();
        let mut arts = BTreeMap::new();
        arts.insert(
            "lig_0".to_string(),
            StageACaseArtifacts {
                hybrid_candidates_sdf: Some("hyb-sdf".to_string()),
                run_json_raw: Some(r#"{"top1_cnn_affinity_pk":7.5}"#.to_string()),
            },
        );
        state.store_stage_a_artifacts("b_0", arts);
        let got = state.get_stage_a_artifact("b_0", "lig_0").expect("stored artifact");
        assert_eq!(got.hybrid_candidates_sdf.as_deref(), Some("hyb-sdf"));

        for idx in 0..=MAX_STORED_BATCH_REPORTS {
            state.store_report(BatchDockingReport {
                batch_id: format!("b_{idx}"),
                ..Default::default()
            });
        }
        assert!(state.get_stage_a_artifact("b_0", "lig_0").is_none());

        let mut replacement = BTreeMap::new();
        replacement.insert(
            "lig_keep".to_string(),
            StageACaseArtifacts {
                hybrid_candidates_sdf: Some("keep".to_string()),
                run_json_raw: None,
            },
        );
        state.store_stage_a_artifacts("b_keep", replacement);
        state.replace_reports(Vec::new()).expect("replace reports");
        assert!(state.get_stage_a_artifact("b_keep", "lig_keep").is_none());
    }

    #[test]
    fn validate_affinity_config_checks_top_n_ligands_bounds() {
        let ok_none = AffinityConfig {
            enabled: true,
            top_n_ligands: None,
            ..Default::default()
        };
        assert!(validate_affinity_config(&ok_none).is_ok());

        let ok_some = AffinityConfig {
            enabled: true,
            top_n_ligands: Some(20),
            ..Default::default()
        };
        assert!(validate_affinity_config(&ok_some).is_ok());

        let bad_zero = AffinityConfig {
            enabled: true,
            top_n_ligands: Some(0),
            ..Default::default()
        };
        assert!(validate_affinity_config(&bad_zero).is_err());
    }

    #[test]
    fn selectivity_matrix_builder_ranks_ligands_and_computes_delta() {
        let target_a = MultiProteinTargetReport {
            complex_id: "PROT_A".to_string(),
            title: "Protein A".to_string(),
            batch_id: "b_a".to_string(),
            status: BatchJobStatus::Completed,
            box_source: "custom".to_string(),
            total_ligands: 2,
            completed_ligands: 2,
            failed_ligands: 0,
            results: vec![
                BatchLigandResult {
                    rank: 1,
                    ligand_id: "lig_1".to_string(),
                    ligand_name: "InhibitorA".to_string(),
                    format: LigandFormat::Sdf,
                    status: BatchItemStatus::Completed,
                    best_affinity_kcal: Some(-10.2),
                    best_cnn_score: Some(0.91),
                    best_hbond_count: 3,
                    pose_count: 5,
                    ..Default::default()
                },
                BatchLigandResult {
                    rank: 2,
                    ligand_id: "lig_2".to_string(),
                    ligand_name: "InhibitorB".to_string(),
                    format: LigandFormat::Mol2,
                    status: BatchItemStatus::Completed,
                    best_affinity_kcal: Some(-7.4),
                    best_cnn_score: Some(0.62),
                    best_hbond_count: 1,
                    pose_count: 5,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let target_b = MultiProteinTargetReport {
            complex_id: "PROT_B".to_string(),
            title: "Protein B".to_string(),
            batch_id: "b_b".to_string(),
            status: BatchJobStatus::Completed,
            box_source: "auto_ligand".to_string(),
            total_ligands: 2,
            completed_ligands: 2,
            failed_ligands: 0,
            results: vec![
                BatchLigandResult {
                    rank: 1,
                    ligand_id: "lig_2".to_string(),
                    ligand_name: "InhibitorB".to_string(),
                    format: LigandFormat::Mol2,
                    status: BatchItemStatus::Completed,
                    best_affinity_kcal: Some(-9.5),
                    best_cnn_score: Some(0.84),
                    best_hbond_count: 2,
                    pose_count: 5,
                    ..Default::default()
                },
                BatchLigandResult {
                    rank: 2,
                    ligand_id: "lig_1".to_string(),
                    ligand_name: "InhibitorA".to_string(),
                    format: LigandFormat::Sdf,
                    status: BatchItemStatus::Completed,
                    best_affinity_kcal: Some(-8.6),
                    best_cnn_score: Some(0.70),
                    best_hbond_count: 2,
                    pose_count: 5,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let ligand_meta = vec![
            LigandLibraryItem {
                ligand_id: "lig_1".to_string(),
                name: "InhibitorA".to_string(),
                source_file: "a.sdf".to_string(),
                format: LigandFormat::Sdf,
                heavy_atom_count: 18,
                total_atom_count: 18,
                rotatable_bonds: 3,
                molecular_weight: 260.0,
                formula: "C15H16N2O2".to_string(),
                has_3d_coords: true,
                fnv1a_hex: "0x01".to_string(),
                properties: BTreeMap::new(),
                atoms: Vec::new(),
                bonds: Vec::new(),
            },
            LigandLibraryItem {
                ligand_id: "lig_2".to_string(),
                name: "InhibitorB".to_string(),
                source_file: "b.mol2".to_string(),
                format: LigandFormat::Mol2,
                heavy_atom_count: 20,
                total_atom_count: 20,
                rotatable_bonds: 4,
                molecular_weight: 295.0,
                formula: "C16H18N2O3".to_string(),
                has_3d_coords: true,
                fnv1a_hex: "0x02".to_string(),
                properties: BTreeMap::new(),
                atoms: Vec::new(),
                bonds: Vec::new(),
            },
        ];
        let rows = build_selectivity_matrix_rows(&ligand_meta, &[target_a, target_b]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].ligand_id, "lig_1");
        assert_eq!(rows[0].best_complex_id.as_deref(), Some("PROT_A"));
        assert!((rows[0].best_affinity_kcal.unwrap() - (-10.2)).abs() < 1e-4);
        assert!((rows[0].selectivity_delta_kcal.unwrap() - 1.6).abs() < 1e-4);
        assert_eq!(rows[0].cells.len(), 2);

        assert_eq!(rows[1].ligand_id, "lig_2");
        assert_eq!(rows[1].best_complex_id.as_deref(), Some("PROT_B"));
        assert!((rows[1].best_affinity_kcal.unwrap() - (-9.5)).abs() < 1e-4);
        assert!((rows[1].selectivity_delta_kcal.unwrap() - 2.1).abs() < 1e-4);
    }

    #[test]
    fn resolve_multi_protein_target_supports_custom_auto_and_apo_blind_fallback() {
        let fixtures = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures");
        let core = StudioCore::new(fixtures);
        let default_prep = PrepConfig::default();

        // Crystal complex auto-box resolves via crystal ligand
        let auto_t = MultiProteinTargetSpec {
            complex_id: "2HYY".to_string(),
            box_mode: Some("auto".to_string()),
            padding_angstrom: Some(4.0),
            ..Default::default()
        };
        let resolved_auto =
            resolve_multi_protein_target(&core, &auto_t, &default_prep).expect("auto box");
        assert_eq!(resolved_auto.box_source, "auto_ligand");
        assert!(resolved_auto.grid_box.size.iter().all(|&s| s >= 12.0));

        // Explicit custom box passes through unchanged
        let custom_box = GridBox {
            center: [10.0, 20.0, 30.0],
            size: [22.0, 24.0, 26.0],
            padding_angstrom: 4.0,
        };
        let custom_t = MultiProteinTargetSpec {
            complex_id: "2HYY".to_string(),
            grid_box: Some(custom_box.clone()),
            box_mode: Some("custom".to_string()),
            ..Default::default()
        };
        let resolved_custom =
            resolve_multi_protein_target(&core, &custom_t, &default_prep).expect("custom box");
        assert_eq!(resolved_custom.box_source, "custom");
        assert_eq!(resolved_custom.grid_box, custom_box);

        // Upload an apo protein (no HETATM ligand) and verify auto falls back to blind_fallback
        let apo_pdb = "\
ATOM      1  N   ALA A   1      10.000  10.000  10.000  1.00 20.00           N\n\
ATOM      2  CA  ALA A   1      11.458  10.000  10.000  1.00 20.00           C\n\
ATOM      3  C   ALA A   1      12.009  11.420  10.000  1.00 20.00           C\n\
ATOM      4  O   ALA A   1      11.251  12.390  10.000  1.00 20.00           O\n\
ATOM      5  CB  ALA A   1      11.960   9.260  11.240  1.00 20.00           C\n\
END\n";
        let uploaded = core
            .register_receptor(kite_proto::UploadReceptorRequest {
                id: None,
                filename: "apo_target.pdb".to_string(),
                content: apo_pdb.to_string(),
                format: None,
            })
            .expect("upload apo receptor");
        let apo_t = MultiProteinTargetSpec {
            complex_id: uploaded.summary.id.clone(),
            box_mode: Some("auto".to_string()),
            padding_angstrom: Some(4.0),
            ..Default::default()
        };
        let resolved_apo =
            resolve_multi_protein_target(&core, &apo_t, &default_prep).expect("apo blind fallback");
        assert_eq!(resolved_apo.box_source, "blind_fallback");

        // Matrix spec with no targets fails cleanly
        let empty_err = core
            .run_multi_protein_batch_docking(MultiProteinBatchSpec::default(), |_| {})
            .expect_err("empty targets rejected");
        assert!(empty_err.to_string().contains("target"));
    }

    #[test]
    fn batch_engine_fine_tuning_routes_gnina_cuda_calibration_and_resources() {
        let mut default_apex = BatchDockingSpec {
            complex_id: "2HYY".to_string(),
            ligand_ids: vec!["lig_1".to_string()],
            pipeline: ApexPipeline::Dock,
            profile: KiteProfile::Apex,
            ..Default::default()
        };
        default_apex.runtime.compute_device = ComputeDevice::Auto;
        default_apex.runtime.resources_pct = 80;
        default_apex.runtime.use_calibration = false;
        assert!(
            !should_use_per_case_batch_runner(&default_apex),
            "default CPU/Auto 80% apex batch uses fast `kite batch`"
        );

        let mut default_rust_apex = default_apex.clone();
        default_rust_apex.runtime.resources_pct = 100;
        assert!(
            !should_use_per_case_batch_runner(&default_rust_apex),
            "default Rust 100% CPU/Auto apex batch keeps parallel `kite batch`"
        );

        let mut cuda_apex = default_apex.clone();
        cuda_apex.runtime.compute_device = ComputeDevice::Cuda;
        assert!(should_use_per_case_batch_runner(&cuda_apex));

        let mut cal_apex = default_apex.clone();
        cal_apex.runtime.use_calibration = true;
        assert!(should_use_per_case_batch_runner(&cal_apex));

        let mut res60_apex = default_apex.clone();
        res60_apex.runtime.resources_pct = 60;
        assert!(should_use_per_case_batch_runner(&res60_apex));

        let mut gnina_spec = default_apex.clone();
        gnina_spec.pipeline = ApexPipeline::GninaOriginal;
        assert!(should_use_per_case_batch_runner(&gnina_spec));

        let gnina_args = build_per_case_batch_cli_args(
            &gnina_spec,
            "gnina-original",
            Path::new("/tmp/receptor.pdb"),
            Some(Path::new("/tmp/receptor_auto.pdbqt")),
            Path::new("/tmp/lig.sdf"),
            Path::new("/tmp/box.json"),
            Path::new("/tmp/out/c1"),
            None,
        );
        assert_eq!(gnina_args[0], "gnina-original");
        assert_eq!(gnina_args[1], "--cnn-receptor-pdb");
        assert!(gnina_args[2].ends_with("receptor.pdb"));
        assert!(gnina_args[3].ends_with("receptor_auto.pdbqt"));

        let cuda_args = build_per_case_batch_cli_args(
            &cuda_apex,
            "soar",
            Path::new("/tmp/receptor.pdb"),
            None,
            Path::new("/tmp/lig.sdf"),
            Path::new("/tmp/box.json"),
            Path::new("/tmp/out/c1"),
            Some(Path::new("/tmp/cal.json")),
        );
        assert_eq!(cuda_args[0], "dock");
        assert!(cuda_args.windows(2).any(|w| w == ["--mode", "soar"]));
        assert!(cuda_args.windows(2).any(|w| w == ["--device", "cuda"]));
        assert!(cuda_args.windows(2).any(|w| w == ["--resources", "80"]));
        assert!(cuda_args.windows(2).any(|w| w[0] == "--calibration" && w[1].ends_with("cal.json")));
    }

    #[test]
    fn per_target_ligand_assignments_support_subsets_shared_and_union_matrix() {
        let make_lig = |id: &str| LigandLibraryItem {
            ligand_id: id.to_string(),
            name: id.to_string(),
            source_file: format!("{id}.sdf"),
            format: LigandFormat::Sdf,
            heavy_atom_count: 10,
            total_atom_count: 10,
            rotatable_bonds: 2,
            molecular_weight: 210.0,
            formula: "C10H14N2O".to_string(),
            has_3d_coords: true,
            fnv1a_hex: "00000000".to_string(),
            properties: BTreeMap::new(),
            atoms: Vec::new(),
            bonds: Vec::new(),
        };
        let library = vec![make_lig("L1"), make_lig("L2"), make_lig("L3")];

        // Target 0 uses custom [L1, L2]; Target 1 inherits shared [L2, L3] -> union [L1, L2, L3]
        let (assigned, union_ligs) = resolve_target_ligand_assignments(
            &library,
            &["L2".to_string(), "L3".to_string()],
            &[vec!["L1".to_string(), "L2".to_string(), "L1".to_string()], vec![]],
        )
        .expect("mixed custom + shared ligand assignment");
        assert_eq!(assigned[0], vec!["L1".to_string(), "L2".to_string()]);
        assert_eq!(assigned[1], vec!["L2".to_string(), "L3".to_string()]);
        let union_ids: Vec<&str> = union_ligs.iter().map(|l| l.ligand_id.as_str()).collect();
        assert_eq!(union_ids, vec!["L1", "L2", "L3"]);

        // Empty shared list succeeds when every target supplies its own subset
        let (assigned_only_custom, union_custom) = resolve_target_ligand_assignments(
            &library,
            &[],
            &[vec!["L3".to_string()], vec!["L1".to_string()]],
        )
        .expect("per-target subsets with empty shared list");
        assert_eq!(assigned_only_custom[0], vec!["L3".to_string()]);
        assert_eq!(assigned_only_custom[1], vec!["L1".to_string()]);
        assert_eq!(union_custom.len(), 2);

        // Missing ligand ID inside target override is rejected cleanly
        let err = resolve_target_ligand_assignments(
            &library,
            &["L1".to_string()],
            &[vec!["MISSING_LIG".to_string()]],
        )
        .expect_err("unknown per-target ligand rejected");
        assert!(matches!(err, CoreError::LigandNotFound(id) if id == "MISSING_LIG"));

        // Unassigned (target, ligand) cells show up as Skipped without skewing selectivity
        let t_a = MultiProteinTargetReport {
            complex_id: "PROT_A".to_string(),
            status: BatchJobStatus::Completed,
            results: vec![BatchLigandResult {
                ligand_id: "L1".to_string(),
                ligand_name: "L1".to_string(),
                status: BatchItemStatus::Completed,
                best_affinity_kcal: Some(-9.2),
                ..Default::default()
            }],
            ..Default::default()
        };
        let t_b = MultiProteinTargetReport {
            complex_id: "PROT_B".to_string(),
            status: BatchJobStatus::Completed,
            results: vec![
                BatchLigandResult {
                    ligand_id: "L1".to_string(),
                    ligand_name: "L1".to_string(),
                    status: BatchItemStatus::Completed,
                    best_affinity_kcal: Some(-7.4),
                    ..Default::default()
                },
                BatchLigandResult {
                    ligand_id: "L3".to_string(),
                    ligand_name: "L3".to_string(),
                    status: BatchItemStatus::Completed,
                    best_affinity_kcal: Some(-8.1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let rows = build_selectivity_matrix_rows(&[make_lig("L1"), make_lig("L3")], &[t_a, t_b]);
        let l3_row = rows.iter().find(|r| r.ligand_id == "L3").expect("L3 row");
        assert_eq!(l3_row.best_complex_id.as_deref(), Some("PROT_B"));
        assert_eq!(l3_row.selectivity_delta_kcal, None);
        assert_eq!(l3_row.cells[0].status, BatchItemStatus::Skipped);
        assert_eq!(l3_row.cells[1].status, BatchItemStatus::Completed);
    }
}
