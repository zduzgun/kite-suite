use serde::{Deserialize, Serialize};

use crate::docking::{DockingJobResult, GridBox, InlineFilePayload, InteractionKind, PrepConfig, RuntimeConfig};

/// Canonical capability tier for discovered external KITE / Affinity binaries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApexBinaryTier {
    #[default]
    ClassicApex,
    ApexAffinity,
    ApexPlusAffinity,
    AffinityOnly,
}

/// GPU affinity & structure diffusion engine metadata emitted by `doctor`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Boltz2GpuEngineInfo {
    pub device: String,
    #[serde(default)]
    pub payload_mb: f32,
    #[serde(default)]
    pub has_affinity_heads: bool,
    #[serde(default)]
    pub has_structure_diffusion: bool,
    #[serde(default)]
    pub cold_ready_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_mib: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_total_mib: Option<f32>,
}

/// Pose selection mode passed to Boltz-2 Affinity (`hybrid` physical-anchor consensus vs `standard` CNN Top-K).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityMode {
    #[default]
    Hybrid,
    Standard,
}

impl AffinityMode {
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            Self::Standard => "standard",
        }
    }
}

/// Multiple-sequence alignment source policy for Boltz-2 GPU Affinity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityMsaMode {
    /// Offline single-sequence (`query_only_single_seq`) fallback — zero external network calls.
    #[default]
    QueryOnly,
    /// User-provided local `.a3m` / `.a3m.gz` alignments (with optional `CHAIN:` prefix).
    LocalA3m,
    /// Explicit ColabFold MMseqs2 API retrieval (`--auto-msa`).
    AutoMmseqs2,
}

fn default_affinity_top_k() -> Option<u32> {
    Some(3)
}

/// User configuration controlling Boltz-2 GPU fixed-pose affinity prediction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AffinityConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub mode: AffinityMode,
    /// Number of candidate poses to rescore (`None` = `--affinity-top-k all`).
    #[serde(default = "default_affinity_top_k")]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub msa_mode: AffinityMsaMode,
    /// Inline `.a3m` or base64-encoded `.a3m.gz` payloads supplied by browser/desktop UI.
    #[serde(default)]
    pub msa_files: Vec<InlineFilePayload>,
    /// Local filesystem `.a3m` / `.a3m.gz` (optionally `CHAIN:path`) references.
    #[serde(default)]
    pub msa_paths: Vec<String>,
    #[serde(default)]
    pub ignore_hetatm: bool,
    #[serde(default)]
    pub no_augment: bool,
    /// Optional cap on how many top Stage-A batch hits Stage-B Boltz-2 Affinity rescores (`None` = all completed ligands).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_n_ligands: Option<u32>,
    /// Optional external weight bundle override (`--weights <bundle.kaff|.kaff2>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_path: Option<String>,
    /// Optional deterministic seed (`--affinity-seed` on `dock`/`rescore-batch`, `--seed` on `rescore`/`score`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affinity_seed: Option<u64>,
    /// Optional persistent MSA cache directory (`--msa-cache <dir>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_cache_dir: Option<String>,
    /// Optional maximum MSA sequences (`--max-msa-seqs <usize>`, forwarded when `AffinityOnly`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_msa_seqs: Option<u32>,
    /// Optional ligand residue name for complex PDB pose inputs (`--ligand-resname <RES>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_resname: Option<String>,
}

impl Default for AffinityConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mode: AffinityMode::Hybrid,
            top_k: default_affinity_top_k(),
            msa_mode: AffinityMsaMode::QueryOnly,
            msa_files: Vec::new(),
            msa_paths: Vec::new(),
            ignore_hetatm: false,
            no_augment: false,
            top_n_ligands: None,
            weights_path: None,
            affinity_seed: None,
            msa_cache_dir: None,
            max_msa_seqs: None,
            ligand_resname: None,
        }
    }
}

/// Origin provenance of a pose row inside [`DockingJobResult`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoseOrigin {
    /// Pose exported natively in `poses.sdf` within `--output-poses`.
    #[default]
    ExportedTopN,
    /// Scored hybrid candidate (e.g. `physical_anchor` at CNN rank 12) appended cleanly from `hybrid_candidates.sdf`.
    AppendedHybridCandidate,
    /// Affinity pose whose source candidate could not be unambiguously matched to any `poses.sdf` record.
    UnmatchedHybridCandidate,
}

/// Per-pose Boltz-2 GPU fixed-pose affinity prediction & ensemble head telemetry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PoseAffinityMetrics {
    #[serde(default)]
    pub affinity_rank: u32,
    #[serde(default, alias = "pose_rank_input")]
    pub input_pose_rank: u32,
    #[serde(alias = "ranking_score")]
    pub s_rank: f32,
    #[serde(alias = "affinity_pred_value")]
    pub y_hat_log10_um: f32,
    /// Estimated affinity on human-readable pK scale (`6.0 - y_hat_log10_um`).
    #[serde(default)]
    pub est_pk: f32,
    #[serde(alias = "binder_probability")]
    pub p_bind: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head2: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob2: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmsd_to_anchor_a: Option<f32>,
    #[serde(default)]
    pub in_anchor_basin: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_msa: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub featurize_ms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_docker_tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_docker_score: Option<f32>,
}

/// Physically-anchored 2.0 Å basin consensus summary emitted in hybrid affinity mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridConsensusSummary {
    pub anchor_input_rank: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_title: Option<String>,
    pub anchor_s_rank: f32,
    pub anchor_p_bind: f32,
    pub basin_cutoff_a: f32,
    pub n_poses_in_basin: usize,
    pub basin_max_s_rank: f32,
    pub basin_mean_s_rank: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basin_best_input_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basin_best_title: Option<String>,
    pub hybrid_s_rank: f32,
    pub hybrid_pk: f32,
    #[serde(default)]
    pub decoy_inflation_suppressed: f32,
    #[serde(default)]
    pub distant_rescue_credit: f32,
}

impl Default for HybridConsensusSummary {
    fn default() -> Self {
        Self {
            anchor_input_rank: 1,
            anchor_title: None,
            anchor_s_rank: 0.0,
            anchor_p_bind: 0.0,
            basin_cutoff_a: 2.0,
            n_poses_in_basin: 0,
            basin_max_s_rank: 0.0,
            basin_mean_s_rank: 0.0,
            basin_best_input_rank: None,
            basin_best_title: None,
            hybrid_s_rank: 0.0,
            hybrid_pk: 0.0,
            decoy_inflation_suppressed: 0.0,
            distant_rescue_credit: 0.0,
        }
    }
}

/// Run-level Boltz-2 GPU Affinity summary reconciled onto [`DockingJobResult`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Boltz2AffinityRunSummary {
    pub affinity_mode: AffinityMode,
    #[serde(default)]
    pub poses_source_file: String,
    #[serde(default)]
    pub gpu_device: String,
    #[serde(default)]
    pub payload_mb: f32,
    #[serde(default)]
    pub cold_ready_s: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_used_mib: Option<f32>,
    #[serde(default)]
    pub n_poses_scored: usize,
    #[serde(default)]
    pub msa_source: String,
    #[serde(default)]
    pub n_tokens: u32,
    #[serde(default)]
    pub n_msa: u32,
    #[serde(default)]
    pub anchor_radius_a: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_s_rank: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_pk: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_affinity_pose_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physical_anchor_pose_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cnn_top1_pose_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_s_rank: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_p_bind: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_consensus: Option<HybridConsensusSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_version: Option<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Request payload for universal fixed-pose Boltz-2 GPU rescoring (Vina/GNINA/Apex/uploaded files).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ApexRescoreRequest {
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poses_file: Option<InlineFilePayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_ref: Option<InlineFilePayload>,
    #[serde(default)]
    pub affinity: AffinityConfig,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kite_bin_path: Option<String>,
}

/// Outcome returned by universal fixed-pose Boltz-2 GPU rescoring.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ApexRescoreReport {
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_run: Option<DockingJobResult>,
    pub source_format: String,
    pub binary_path: String,
    pub binary_version: String,
    pub summary: Boltz2AffinityRunSummary,
    #[serde(default)]
    pub poses: Vec<PoseAffinityMetrics>,
    #[serde(default)]
    pub affinity_results_csv: String,
    #[serde(default)]
    pub raw_json: String,
}

fn default_top_n_ligands() -> u32 {
    10
}

/// Request payload for Stage B warm-GPU Boltz-2 rescoring of top screening hits (`rescore-batch`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchRescoreTopRequest {
    pub batch_id: String,
    #[serde(default = "default_top_n_ligands")]
    pub top_n_ligands: u32,
    #[serde(default)]
    pub affinity: AffinityConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kite_bin_path: Option<String>,
}

impl Default for BatchRescoreTopRequest {
    fn default() -> Self {
        Self {
            batch_id: String::new(),
            top_n_ligands: default_top_n_ligands(),
            affinity: AffinityConfig {
                enabled: true,
                ..AffinityConfig::default()
            },
            kite_bin_path: None,
        }
    }
}

/// Input descriptor selecting one pose or reference structure for Comparative Pose & IFP analysis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PoseComparisonCandidateInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_id: Option<u32>,
    #[serde(default)]
    pub is_crystal: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centered_coords: Option<Vec<f32>>,
}

/// Request payload for deterministic Rust Comparative Pose & Residue Interaction Fingerprint (IFP) Explorer.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PoseComparisonRequest {
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default)]
    pub candidates: Vec<PoseComparisonCandidateInput>,
}

/// Summary metadata & merged selection roles for one candidate conformation in a comparison set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComparedPoseSummary {
    pub candidate_index: usize,
    pub label: String,
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_id: Option<u32>,
    pub is_crystal: bool,
    #[serde(default)]
    pub source_engine: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cnn_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cnn_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affinity_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_rank: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub est_pk: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p_bind: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crystal_rmsd_angstrom: Option<f32>,
    pub total_contacts: usize,
    pub hbond_count: usize,
    pub hydrophobic_count: usize,
    pub salt_bridge_count: usize,
    pub metal_count: usize,
    #[serde(default)]
    pub halogen_bond_count: usize,
    #[serde(default)]
    pub pi_stacking_count: usize,
}

/// Pairwise symmetry-RMSD & residue-interaction-fingerprint Tanimoto comparison between two candidates.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PosePairComparison {
    pub cand_a: usize,
    pub cand_b: usize,
    pub sym_rmsd_angstrom: f32,
    pub raw_rmsd_angstrom: f32,
    #[serde(default)]
    pub symmetry_search_capped: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ifp_tanimoto: Option<f32>,
    pub shared_contacts: usize,
    pub unique_a: usize,
    pub unique_b: usize,
}

/// Single pocket residue row across all compared candidates showing interaction kinds per candidate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidueIfpRow {
    pub chain: String,
    pub res_seq: i32,
    #[serde(default)]
    pub ins_code: String,
    pub res_name: String,
    /// For each candidate (indexed by `candidate_index`), the distinct interaction kinds observed.
    #[serde(default)]
    pub cells: Vec<Vec<InteractionKind>>,
    pub is_conserved: bool,
}

/// Deterministic Comparative Pose & Residue Interaction Fingerprint (IFP) Explorer report.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PoseComparisonReport {
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u32>,
    pub cutoff_schema: String,
    #[serde(default)]
    pub candidates: Vec<ComparedPoseSummary>,
    #[serde(default)]
    pub pairwise: Vec<PosePairComparison>,
    #[serde(default)]
    pub residue_matrix: Vec<ResidueIfpRow>,
}

fn default_true() -> bool {
    true
}

fn default_active_cutoff_pk() -> f64 {
    7.0
}

/// One external pose file (SDF / PDBQT / MOL2 / PDB) queued for warm-GPU universal `score-batch`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UniversalPoseFilePayload {
    pub case_id: String,
    pub filename: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_resname: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_ref: Option<InlineFilePayload>,
}

/// Request payload for warm single-GPU multi-file fixed-pose affinity rescoring (`score-batch`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UniversalScoreBatchRequest {
    pub complex_id: String,
    #[serde(default)]
    pub items: Vec<UniversalPoseFilePayload>,
    #[serde(default)]
    pub affinity: AffinityConfig,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kite_bin_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeConfig>,
}

/// One scored pose-file result row produced by `score-batch`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UniversalScoreBatchItemResult {
    pub case_id: String,
    pub filename: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_source: Option<String>,
    pub n_poses_scored: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_pose_input_rank: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ranking_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affinity_pred_value: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_pk: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binder_probability: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_s_rank: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_pk: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head2: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob1: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob2: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmsd_to_anchor_a: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_msa: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Summary report emitted by warm single-GPU universal `score-batch`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UniversalScoreBatchReport {
    pub batch_id: String,
    pub binary_path: String,
    pub binary_version: String,
    pub total_items: usize,
    pub completed_items: usize,
    pub failed_items: usize,
    pub elapsed_ms: f64,
    #[serde(default)]
    pub items: Vec<UniversalScoreBatchItemResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jsonl_raw: Option<String>,
}

/// Supported external docking engines for one-step `kite-affinity run-docker`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalDockerDriver {
    #[default]
    Vina,
    Qvina2,
    Smina,
    Gnina,
    Kite,
    CustomTemplate,
}

impl ExternalDockerDriver {
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Vina => "vina",
            Self::Qvina2 => "qvina2",
            Self::Smina => "smina",
            Self::Gnina => "gnina",
            Self::Kite => "kite",
            Self::CustomTemplate => "custom_template",
        }
    }
}

/// Request payload for one-step external docker + Boltz-2 GPU rescoring (`run-docker`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunExternalDockerAffinityRequest {
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    pub grid_box: GridBox,
    #[serde(default)]
    pub driver: ExternalDockerDriver,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub docker_bin_path: Option<String>,
    #[serde(default)]
    pub extra_docker_args: Vec<String>,
    #[serde(default)]
    pub affinity: AffinityConfig,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kite_bin_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeConfig>,
}

/// Result returned by `kite-affinity run-docker` with synchronized RunStore entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunExternalDockerAffinityReport {
    pub binary_path: String,
    pub binary_version: String,
    pub docker_command: String,
    pub docker_elapsed_s: f64,
    pub summary: Boltz2AffinityRunSummary,
    pub updated_run: DockingJobResult,
}

/// Per-sample stereo/RMSD diagnostics emitted by standalone `kite2 apex-support`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ApexSupportSampleDiag {
    pub sample: usize,
    pub fixed_x0_rmsd: f32,
    pub filter: String,
}

/// Request payload for standalone `kite2` RePaint AtomDiffusion pose generation (`apex-support`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApexSupportRequest {
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    pub grid_box: GridBox,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_path: Option<String>,
    #[serde(default = "default_true")]
    pub rescore_with_affinity: bool,
    #[serde(default)]
    pub affinity: AffinityConfig,
    #[serde(default)]
    pub prep: PrepConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kite_bin_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime: Option<RuntimeConfig>,
}

/// Result returned by standalone `kite-apex-plus-aff apex-support` (`kite2` diffusion).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ApexSupportReport {
    pub binary_path: String,
    pub binary_version: String,
    pub exported_pose_count: usize,
    pub wall_s_in_process: f64,
    pub status: String,
    #[serde(default)]
    pub samples: Vec<ApexSupportSampleDiag>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_result_json: Option<String>,
    pub updated_run: DockingJobResult,
}

/// Supported experimental binding potency units converted deterministically to pK.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperimentalActivityUnit {
    #[default]
    Pk,
    KiNm,
    KdNm,
    Ic50Nm,
    KiUm,
    KdUm,
    Ic50Um,
    DeltaGKcalMol,
}

/// One experimental assay data point paired to a compound ID.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExperimentalAffinityEntry {
    pub compound_id: String,
    pub raw_value: f64,
    #[serde(default)]
    pub unit: ExperimentalActivityUnit,
}

/// Request payload for pure-Rust statistical affinity benchmark evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AffinityValidationRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_id: Option<String>,
    #[serde(default)]
    pub run_ids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experimental_csv: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experimental_sdf: Option<String>,
    #[serde(default)]
    pub experimental_entries: Vec<ExperimentalAffinityEntry>,
    #[serde(default)]
    pub default_unit: ExperimentalActivityUnit,
    #[serde(default = "default_active_cutoff_pk")]
    pub active_cutoff_pk: f64,
    #[serde(default)]
    pub paired_common_only: bool,
}

impl Default for AffinityValidationRequest {
    fn default() -> Self {
        Self {
            batch_id: None,
            run_ids: Vec::new(),
            experimental_csv: None,
            experimental_sdf: None,
            experimental_entries: Vec::new(),
            default_unit: ExperimentalActivityUnit::Pk,
            active_cutoff_pk: default_active_cutoff_pk(),
            paired_common_only: false,
        }
    }
}

/// Deterministic rank, linear, error, and enrichment statistics for one scoring method.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AffinityMethodStats {
    pub method_id: String,
    pub label: String,
    pub higher_is_better: bool,
    pub unit: String,
    pub n_matched: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spearman_rho: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pearson_r: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kendall_tau_b: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmse_pk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mae_pk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centered_rmse_pk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ols_slope: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ols_intercept: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
    pub n_actives: usize,
    pub n_inactives: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ef_1pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ef_5pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ef_10pct: Option<f64>,
}

/// One matched compound combining experimental pK and all predicted scoring/dual-head metrics.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AffinityValidationPoint {
    pub compound_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_id: Option<u32>,
    pub experimental_pk: f64,
    pub is_active: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_pk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hybrid_s_rank: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_top1_pk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_s_rank: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binder_probability: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cnn_affinity_pk: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cnn_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_score_kcal: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob1: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prob2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rmsd_to_anchor_a: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoy_inflation_suppressed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distant_rescue_credit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub msa_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_msa: Option<u32>,
}

/// Complete statistical validation report linking predictions, experimental assays, and 3D runs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AffinityValidationReport {
    pub source_label: String,
    pub total_predictions: usize,
    pub total_experimental: usize,
    pub matched_count: usize,
    #[serde(default)]
    pub unmatched_compounds: Vec<String>,
    pub active_cutoff_pk: f64,
    pub primary_method_id: String,
    #[serde(default)]
    pub duplicate_experimental_keys: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub duplicate_compound_ids: Vec<String>,
    #[serde(default)]
    pub common_n_matched: usize,
    #[serde(default)]
    pub methods: Vec<AffinityMethodStats>,
    #[serde(default)]
    pub points: Vec<AffinityValidationPoint>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affinity_and_comparison_types_serde_round_trip() {
        let cfg = AffinityConfig {
            enabled: true,
            mode: AffinityMode::Hybrid,
            top_k: Some(3),
            msa_mode: AffinityMsaMode::QueryOnly,
            ignore_hetatm: true,
            no_augment: true,
            top_n_ligands: Some(20),
            ..Default::default()
        };
        let rt: AffinityConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(rt, cfg);

        let default_cfg = AffinityConfig::default();
        let default_json = serde_json::to_string(&default_cfg).unwrap();
        assert!(!default_json.contains("top_n_ligands"));

        let pose_aff: PoseAffinityMetrics = serde_json::from_str(
            r#"{"affinity_rank":1,"pose_rank_input":3,"ranking_score":1.6827,"affinity_pred_value":-1.6827,"binder_probability":0.9923,"rmsd_to_anchor_a":1.25,"n_tokens":136,"n_msa":8192,"msa_source":"local_a3m"}"#,
        )
        .unwrap();
        assert_eq!(pose_aff.affinity_rank, 1);
        assert_eq!(pose_aff.input_pose_rank, 3);
        assert!((pose_aff.s_rank - 1.6827).abs() < 1e-4);
        assert!((pose_aff.p_bind - 0.9923).abs() < 1e-4);
        assert_eq!(ApexBinaryTier::ApexPlusAffinity, ApexBinaryTier::ApexPlusAffinity);
        assert_ne!(PoseOrigin::ExportedTopN, PoseOrigin::AppendedHybridCandidate);

        let cmp = PoseComparisonReport {
            complex_id: "3HTB".to_string(),
            run_id: Some(1),
            cutoff_schema: "kite-ifp-v2".to_string(),
            candidates: vec![ComparedPoseSummary {
                candidate_index: 0,
                label: "CNN #1".to_string(),
                roles: vec!["CNN Top-1".to_string()],
                pose_id: Some(1),
                hbond_count: 2,
                ..Default::default()
            }],
            pairwise: vec![PosePairComparison {
                cand_a: 0,
                cand_b: 1,
                sym_rmsd_angstrom: 0.42,
                raw_rmsd_angstrom: 0.42,
                symmetry_search_capped: false,
                ifp_tanimoto: Some(0.75),
                shared_contacts: 3,
                unique_a: 1,
                unique_b: 0,
            }],
            residue_matrix: vec![ResidueIfpRow {
                chain: "A".to_string(),
                res_seq: 102,
                ins_code: String::new(),
                res_name: "GLN".to_string(),
                cells: vec![vec![InteractionKind::HydrogenBond]],
                is_conserved: true,
            }],
        };
        let cmp_rt: PoseComparisonReport =
            serde_json::from_str(&serde_json::to_string(&cmp).unwrap()).unwrap();
        assert_eq!(cmp_rt, cmp);

        let full_aff_cfg = AffinityConfig {
            enabled: true,
            mode: AffinityMode::Hybrid,
            top_k: Some(5),
            msa_mode: AffinityMsaMode::LocalA3m,
            ignore_hetatm: true,
            no_augment: true,
            top_n_ligands: Some(25),
            weights_path: Some("weights/bf16_fast.kaff2".to_string()),
            affinity_seed: Some(20261201),
            msa_cache_dir: Some("msa_cache".to_string()),
            max_msa_seqs: Some(1024),
            ligand_resname: Some("LIG".to_string()),
            ..Default::default()
        };
        let full_aff_rt: AffinityConfig =
            serde_json::from_str(&serde_json::to_string(&full_aff_cfg).unwrap()).unwrap();
        assert_eq!(full_aff_rt, full_aff_cfg);

        let val_req = AffinityValidationRequest {
            batch_id: Some("batch_0001".to_string()),
            experimental_csv: Some("compound_id,pKi\nCHEMBL1,8.5".to_string()),
            default_unit: ExperimentalActivityUnit::KiNm,
            active_cutoff_pk: 7.5,
            ..Default::default()
        };
        let val_rt: AffinityValidationRequest =
            serde_json::from_str(&serde_json::to_string(&val_req).unwrap()).unwrap();
        assert_eq!(val_rt, val_req);
    }
}
