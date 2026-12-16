use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::affinity::AffinityConfig;
use crate::campaign::CampaignSpec;
use crate::docking::{
    default_exhaustiveness, default_num_modes, default_seed, ApexPipeline, ComplexSummary,
    DockingPoseRow, ExecutionConfig, GridBox, KiteProfile, PrepConfig, ReceptorPrepReport,
    RuntimeConfig, ScoringConfig, ScoringFunction, SearchComponentConfig,
};

/// Receptor file format supported by KITE Studio.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReceptorFormat {
    #[default]
    Pdb,
    Mmcif,
}

/// Small-molecule ligand library format supported by KITE Studio.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LigandFormat {
    #[default]
    Sdf,
    Mol2,
}

/// Request payload to parse and register a user-uploaded receptor structure (`.pdb` or `.cif`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadReceptorRequest {
    pub filename: String,
    pub content: String,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub format: Option<ReceptorFormat>,
}

/// Response returned after parsing and registering a user-uploaded receptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadedReceptorResponse {
    pub summary: ComplexSummary,
    pub format: ReceptorFormat,
    pub is_user_uploaded: bool,
    pub prep_report: ReceptorPrepReport,
}

/// Request payload to parse and append ligands from `.sdf` or `.mol2` content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UploadLigandsRequest {
    pub filename: String,
    pub content: String,
    #[serde(default)]
    pub format: Option<LigandFormat>,
}

/// Compact atom topology entry for Mol* rendering of external docked ligands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigandAtomPreview {
    pub name: String,
    pub res_name: String,
    pub elem: String,
}

/// Metadata and topology summary for a ligand registered in the session library.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LigandLibraryItem {
    pub ligand_id: String,
    pub name: String,
    pub source_file: String,
    pub format: LigandFormat,
    pub heavy_atom_count: usize,
    pub total_atom_count: usize,
    pub rotatable_bonds: usize,
    pub molecular_weight: f32,
    pub formula: String,
    pub has_3d_coords: bool,
    pub fnv1a_hex: String,
    #[serde(default)]
    pub properties: BTreeMap<String, String>,
    #[serde(default)]
    pub atoms: Vec<LigandAtomPreview>,
    #[serde(default)]
    pub bonds: Vec<[usize; 2]>,
}

/// Response returned after uploading a multi-ligand `.sdf` or `.mol2` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UploadLigandsResponse {
    pub added: Vec<LigandLibraryItem>,
    #[serde(default)]
    pub skipped: Vec<String>,
    pub total_library_count: usize,
}

/// Execution lifecycle status for a PyRx-style batch virtual screening job.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchJobStatus {
    #[default]
    Queued,
    Running,
    Completed,
    Cancelled,
    Failed,
}

/// Execution lifecycle status for an individual ligand in a batch screening queue.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchItemStatus {
    #[default]
    Pending,
    Running,
    Completed,
    Failed,
    Skipped,
}

/// Input specification for a PyRx-style batch virtual screening run across multiple ligands via `kite batch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchDockingSpec {
    pub complex_id: String,
    #[serde(default)]
    pub ligand_ids: Vec<String>,
    #[serde(default)]
    pub grid_box: GridBox,
    #[serde(default)]
    pub pipeline: ApexPipeline,
    #[serde(default = "default_num_modes")]
    pub num_modes: u32,
    #[serde(default)]
    pub export_all_poses: bool,
    #[serde(default)]
    pub parallel_jobs: Option<u32>,
    #[serde(default = "default_exhaustiveness")]
    pub exhaustiveness: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub profile: KiteProfile,
    #[serde(default)]
    pub search: SearchComponentConfig,
    #[serde(default)]
    pub scoring: ScoringConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default)]
    pub execution: ExecutionConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affinity: Option<AffinityConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

impl Default for BatchDockingSpec {
    fn default() -> Self {
        Self {
            complex_id: String::new(),
            ligand_ids: Vec::new(),
            grid_box: GridBox::default(),
            pipeline: ApexPipeline::default(),
            num_modes: default_num_modes(),
            export_all_poses: false,
            parallel_jobs: None,
            exhaustiveness: default_exhaustiveness(),
            seed: default_seed(),
            profile: KiteProfile::default(),
            search: SearchComponentConfig::default(),
            scoring: ScoringConfig::default(),
            runtime: RuntimeConfig::default(),
            prep: PrepConfig::default(),
            execution: ExecutionConfig::default(),
            affinity: None,
            idempotency_key: None,
        }
    }
}

/// Ranked screening outcome for a single ligand in a batch virtual screening job.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BatchLigandResult {
    pub rank: usize,
    pub ligand_id: String,
    pub ligand_name: String,
    pub source_file: String,
    pub format: LigandFormat,
    pub status: BatchItemStatus,
    pub heavy_atom_count: usize,
    pub rotatable_bonds: usize,
    pub molecular_weight: f32,
    #[serde(default)]
    pub best_affinity_kcal: Option<f32>,
    #[serde(default)]
    pub best_cnn_score: Option<f32>,
    #[serde(default)]
    pub best_cnn_affinity_pk: Option<f32>,
    #[serde(default)]
    pub best_native_score: Option<f32>,
    #[serde(default)]
    pub best_ligand_efficiency: Option<f32>,
    #[serde(default)]
    pub best_hbond_count: usize,
    #[serde(default)]
    pub best_source_engine: String,
    #[serde(default)]
    pub pose_count: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub poses: Vec<DockingPoseRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_tail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub screening_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_affinity_rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_hybrid_pk: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_hybrid_s_rank: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_best_s_rank: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_best_p_bind: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_msa_source: Option<String>,
}

/// Streaming progress update emitted as each ligand in a batch finishes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchProgressEvent {
    pub batch_id: String,
    pub status: BatchJobStatus,
    pub total_ligands: usize,
    pub completed_ligands: usize,
    pub failed_ligands: usize,
    #[serde(default)]
    pub current_ligand_id: Option<String>,
    #[serde(default)]
    pub current_ligand_name: Option<String>,
    #[serde(default)]
    pub latest_result: Option<BatchLigandResult>,
    #[serde(default)]
    pub elapsed_ms: u64,
}

/// Complete report for a batch virtual screening run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BatchDockingReport {
    pub batch_id: String,
    pub complex_id: String,
    pub status: BatchJobStatus,
    pub engine_mode: String,
    #[serde(default)]
    pub pipeline: ApexPipeline,
    #[serde(default)]
    pub binary_path: String,
    #[serde(default)]
    pub binary_version: String,
    #[serde(default)]
    pub profile: KiteProfile,
    #[serde(default)]
    pub scoring_function: ScoringFunction,
    #[serde(default)]
    pub grid_box: GridBox,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default)]
    pub ligand_centroid: [f32; 3],
    #[serde(default)]
    pub seed: u64,
    pub total_ligands: usize,
    pub completed_ligands: usize,
    pub failed_ligands: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub results: Vec<BatchLigandResult>,
    #[serde(default)]
    pub boltz2_affinity_enabled: bool,
    #[serde(default)]
    pub boltz2_rescored_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_gpu_device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_error: Option<String>,
}

/// Supported export formats for batch screening reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchExportFormat {
    Csv,
    Xlsx,
    AffinityCsv,
}

/// Target receptor configuration inside a multi-protein (`M × N`) docking matrix job.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinTargetSpec {
    pub complex_id: String,
    /// Optional explicit per-target 3D search box. When `None`, resolved via `box_mode`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_box: Option<GridBox>,
    /// Pocket resolution policy when `grid_box` is omitted: `"auto"` (crystal ligand with blind fallback), `"blind"`, or `"custom"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_mode: Option<String>,
    /// Padding in Angstrom used for auto-box / blind-box calculation (default `4.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding_angstrom: Option<f32>,
    /// Optional per-target receptor prep override; inherits `MultiProteinBatchSpec::prep` when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prep: Option<PrepConfig>,
    /// Optional per-target ligand subset override; inherits `MultiProteinBatchSpec::ligand_ids` when `None` or empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_ids: Option<Vec<String>>,
}

/// Input specification for multi-protein matrix docking (`M` receptors × `N` ligands, each protein in its own pocket).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinBatchSpec {
    pub targets: Vec<MultiProteinTargetSpec>,
    #[serde(default)]
    pub ligand_ids: Vec<String>,
    #[serde(default)]
    pub pipeline: ApexPipeline,
    #[serde(default = "default_num_modes")]
    pub num_modes: u32,
    #[serde(default)]
    pub export_all_poses: bool,
    #[serde(default)]
    pub parallel_jobs: Option<u32>,
    #[serde(default = "default_exhaustiveness")]
    pub exhaustiveness: u32,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub profile: KiteProfile,
    #[serde(default)]
    pub search: SearchComponentConfig,
    #[serde(default)]
    pub scoring: ScoringConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default)]
    pub execution: ExecutionConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affinity: Option<AffinityConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
    /// Optional declarative campaign plan (protein groups, ligand sets, assignments).
    /// When `Some`, resolved deterministically by `StudioCore::resolve_campaign`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign: Option<CampaignSpec>,
}

impl Default for MultiProteinBatchSpec {
    fn default() -> Self {
        Self {
            targets: Vec::new(),
            ligand_ids: Vec::new(),
            pipeline: ApexPipeline::default(),
            num_modes: default_num_modes(),
            export_all_poses: false,
            parallel_jobs: None,
            exhaustiveness: default_exhaustiveness(),
            seed: default_seed(),
            profile: KiteProfile::default(),
            search: SearchComponentConfig::default(),
            scoring: ScoringConfig::default(),
            runtime: RuntimeConfig::default(),
            prep: PrepConfig::default(),
            execution: ExecutionConfig::default(),
            affinity: None,
            idempotency_key: None,
            campaign: None,
        }
    }
}

/// Per-protein execution outcome inside a completed or cancelled multi-protein matrix job.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinTargetReport {
    pub complex_id: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub batch_id: String,
    pub status: BatchJobStatus,
    #[serde(default)]
    pub grid_box: GridBox,
    #[serde(default)]
    pub box_source: String,
    #[serde(default)]
    pub ligand_centroid: [f32; 3],
    pub total_ligands: usize,
    pub completed_ligands: usize,
    pub failed_ligands: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub results: Vec<BatchLigandResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One `(target, ligand)` cell in the selectivity matrix.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinMatrixCell {
    pub complex_id: String,
    pub ligand_id: String,
    pub status: BatchItemStatus,
    #[serde(default)]
    pub rank_in_target: usize,
    #[serde(default)]
    pub best_affinity_kcal: Option<f32>,
    #[serde(default)]
    pub best_cnn_score: Option<f32>,
    #[serde(default)]
    pub best_cnn_affinity_pk: Option<f32>,
    #[serde(default)]
    pub best_native_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_hybrid_pk: Option<f32>,
    #[serde(default)]
    pub best_hbond_count: usize,
    #[serde(default)]
    pub pose_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// One ligand row spanning all target proteins in `MultiProteinBatchReport::targets` order.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinMatrixRow {
    pub ligand_id: String,
    pub ligand_name: String,
    #[serde(default)]
    pub format: LigandFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_complex_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_affinity_kcal: Option<f32>,
    /// Positive selectivity margin in kcal/mol (`second_best_kcal - best_kcal`, >= 0) when >= 2 targets scored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selectivity_delta_kcal: Option<f32>,
    /// Number of target proteins with a valid finite score for this ligand.
    #[serde(default)]
    pub scored_target_count: usize,
    /// Total target proteins in the matrix report.
    #[serde(default)]
    pub total_target_count: usize,
    /// Percentage (`0.0..=100.0`) of target proteins scored for this ligand.
    #[serde(default)]
    pub coverage_pct: f32,
    #[serde(default)]
    pub cells: Vec<MultiProteinMatrixCell>,
}

/// Streaming progress update emitted across proteins and ligands during a multi-protein matrix run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinBatchProgressEvent {
    pub matrix_id: String,
    pub status: BatchJobStatus,
    pub total_targets: usize,
    pub completed_targets: usize,
    pub current_target_index: usize,
    pub current_complex_id: String,
    pub total_pairs: usize,
    pub completed_pairs: usize,
    pub failed_pairs: usize,
    #[serde(default)]
    pub current_ligand_id: Option<String>,
    #[serde(default)]
    pub current_ligand_name: Option<String>,
    #[serde(default)]
    pub elapsed_ms: u64,
}

/// Complete selectivity matrix report across `M` target receptors and `N` ligands.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MultiProteinBatchReport {
    pub matrix_id: String,
    pub status: BatchJobStatus,
    #[serde(default)]
    pub engine_mode: String,
    #[serde(default)]
    pub pipeline: ApexPipeline,
    #[serde(default)]
    pub profile: KiteProfile,
    #[serde(default)]
    pub scoring_function: ScoringFunction,
    #[serde(default)]
    pub seed: u64,
    pub total_targets: usize,
    pub completed_targets: usize,
    pub total_ligands: usize,
    pub total_pairs: usize,
    pub completed_pairs: usize,
    pub failed_pairs: usize,
    #[serde(default)]
    pub elapsed_ms: u64,
    #[serde(default)]
    pub targets: Vec<MultiProteinTargetReport>,
    #[serde(default)]
    pub matrix_rows: Vec<MultiProteinMatrixRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign_snapshot: Option<CampaignSpec>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::KiteErrorCode;

    #[test]
    fn multi_protein_batch_proto_types_serde_round_trip() {
        let spec = MultiProteinBatchSpec {
            targets: vec![
                MultiProteinTargetSpec {
                    complex_id: "2HYY".to_string(),
                    box_mode: Some("auto".to_string()),
                    padding_angstrom: Some(4.0),
                    ..Default::default()
                },
                MultiProteinTargetSpec {
                    complex_id: "3HTB".to_string(),
                    grid_box: Some(GridBox::default()),
                    box_mode: Some("custom".to_string()),
                    ligand_ids: Some(vec!["LIG_1".to_string()]),
                    ..Default::default()
                },
            ],
            ligand_ids: vec!["LIG_1".to_string(), "LIG_2".to_string()],
            pipeline: ApexPipeline::DockNative,
            ..Default::default()
        };
        let raw = serde_json::to_string(&spec).expect("serialize MultiProteinBatchSpec");
        let back: MultiProteinBatchSpec =
            serde_json::from_str(&raw).expect("deserialize MultiProteinBatchSpec");
        assert_eq!(back, spec);

        let report = MultiProteinBatchReport {
            matrix_id: "matrix-1".to_string(),
            status: BatchJobStatus::Completed,
            engine_mode: "kite-apex:dock-native".to_string(),
            pipeline: ApexPipeline::DockNative,
            profile: KiteProfile::Apex,
            scoring_function: ScoringFunction::ApexConsensus,
            seed: 42,
            total_targets: 2,
            completed_targets: 2,
            total_ligands: 1,
            total_pairs: 2,
            completed_pairs: 2,
            failed_pairs: 0,
            elapsed_ms: 44,
            targets: vec![MultiProteinTargetReport {
                complex_id: "2HYY".to_string(),
                title: "Human ABL1 Kinase".to_string(),
                batch_id: "batch-1".to_string(),
                status: BatchJobStatus::Completed,
                box_source: "auto_ligand".to_string(),
                total_ligands: 1,
                completed_ligands: 1,
                failed_ligands: 0,
                ..Default::default()
            }],
            matrix_rows: vec![MultiProteinMatrixRow {
                ligand_id: "LIG_1".to_string(),
                ligand_name: "LigOne".to_string(),
                format: LigandFormat::Sdf,
                best_complex_id: Some("2HYY".to_string()),
                best_affinity_kcal: Some(-9.2),
                selectivity_delta_kcal: Some(1.6),
                scored_target_count: 1,
                total_target_count: 1,
                coverage_pct: 100.0,
                cells: vec![MultiProteinMatrixCell {
                    complex_id: "2HYY".to_string(),
                    ligand_id: "LIG_1".to_string(),
                    status: BatchItemStatus::Completed,
                    rank_in_target: 1,
                    best_affinity_kcal: Some(-9.2),
                    pose_count: 5,
                    ..Default::default()
                }],
            }],
            campaign_sha256: None,
            campaign_snapshot: None,
        };
        let rep_json = serde_json::to_string(&report).expect("serialize MultiProteinBatchReport");
        let rep_back: MultiProteinBatchReport =
            serde_json::from_str(&rep_json).expect("deserialize MultiProteinBatchReport");
        assert_eq!(rep_back, report);
    }

    #[test]
    fn batch_and_upload_proto_types_serde_round_trip() {
        assert_eq!(KiteErrorCode::UnsupportedFormat.as_str(), "UNSUPPORTED_FORMAT");
        assert_eq!(KiteErrorCode::EmptyLigandLibrary.as_str(), "EMPTY_LIGAND_LIBRARY");
        assert_eq!(KiteErrorCode::LigandNotFound.as_str(), "LIGAND_NOT_FOUND");
        assert_eq!(KiteErrorCode::BatchNotFound.as_str(), "BATCH_NOT_FOUND");
        assert_eq!(KiteErrorCode::BatchCancelled.as_str(), "BATCH_CANCELLED");

        let mut props = BTreeMap::new();
        props.insert("PUBCHEM_CID".to_string(), "2244".to_string());

        let lig = LigandLibraryItem {
            ligand_id: "LIG_1".to_string(),
            name: "aspirin".to_string(),
            source_file: "mini.sdf".to_string(),
            format: LigandFormat::Sdf,
            heavy_atom_count: 13,
            total_atom_count: 21,
            rotatable_bonds: 3,
            molecular_weight: 180.16,
            formula: "C9H8O4".to_string(),
            has_3d_coords: true,
            fnv1a_hex: "12345678".to_string(),
            properties: props,
            atoms: vec![LigandAtomPreview {
                name: "C1".to_string(),
                res_name: "LIG".to_string(),
                elem: "C".to_string(),
            }],
            bonds: vec![[0, 0]],
        };
        assert_eq!(lig.clone(), lig);
        assert!(format!("{lig:?}").contains("aspirin"));

        let batch_spec = BatchDockingSpec {
            complex_id: "2HYY".to_string(),
            ligand_ids: vec!["LIG_1".to_string()],
            ..Default::default()
        };
        assert_eq!(batch_spec.clone().num_modes, 10);

        let report = BatchDockingReport {
            batch_id: "batch-1".to_string(),
            complex_id: "2HYY".to_string(),
            status: BatchJobStatus::Completed,
            engine_mode: "kite-apex:apex".to_string(),
            pipeline: ApexPipeline::Dock,
            binary_path: "C:\\kite\\kite.exe".to_string(),
            binary_version: "1.0.0".to_string(),
            profile: KiteProfile::Apex,
            scoring_function: ScoringFunction::ApexConsensus,
            grid_box: GridBox::default(),
            ligand_centroid: [1.0, 2.0, 3.0],
            seed: 42,
            total_ligands: 1,
            completed_ligands: 1,
            failed_ligands: 0,
            elapsed_ms: 15,
            results: vec![BatchLigandResult {
                rank: 1,
                ligand_id: "LIG_1".to_string(),
                ligand_name: "aspirin".to_string(),
                source_file: "mini.sdf".to_string(),
                format: LigandFormat::Sdf,
                status: BatchItemStatus::Completed,
                heavy_atom_count: 13,
                rotatable_bonds: 3,
                molecular_weight: 180.16,
                best_affinity_kcal: Some(-8.4),
                best_cnn_score: Some(0.912),
                best_cnn_affinity_pk: Some(6.85),
                best_native_score: Some(-8.4),
                best_ligand_efficiency: Some(0.646),
                best_hbond_count: 2,
                best_source_engine: "kite3".to_string(),
                pose_count: 1,
                elapsed_ms: 12,
                poses: Vec::new(),
                log_tail: None,
                error: None,
                ..Default::default()
            }],
            ..Default::default()
        };
        assert_eq!(report.clone().results.len(), 1);
        assert_eq!(BatchExportFormat::Csv, BatchExportFormat::Csv);
        assert_ne!(BatchExportFormat::Csv, BatchExportFormat::Xlsx);
        assert_ne!(BatchExportFormat::AffinityCsv, BatchExportFormat::Csv);
    }
}
