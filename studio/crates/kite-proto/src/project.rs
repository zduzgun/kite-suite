use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::batch::BatchDockingReport;
use crate::campaign::CampaignSpec;
use crate::docking::{ApexPipeline, ComplexSummary, DockingJobResult, GridBox, KiteProfile};
use crate::frame::PROTOCOL_VERSION;
use crate::md::{MdAnalysisReport, MdSessionSummary};

pub const KITEPROJ_SCHEMA_VERSION: &str = "kiteproj-v1";
pub const KITE_RUN_MANIFEST_VERSION: &str = "kite-run-v1";

fn default_kiteproj_schema_version() -> String {
    KITEPROJ_SCHEMA_VERSION.to_string()
}

fn default_run_manifest_version() -> String {
    KITE_RUN_MANIFEST_VERSION.to_string()
}

fn default_protocol_version() -> u16 {
    PROTOCOL_VERSION
}

/// Determinism / reproducibility classification for a docking or affinity run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReproducibilityGrade {
    ExactDeterministic,
    #[default]
    GpuStochasticSeeded,
    ExternalUnpinned,
}

/// Cryptographic SHA-256 and host environment fingerprint for an external executable.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryFingerprint {
    pub role: String,
    #[serde(default)]
    pub binary_path: String,
    #[serde(default)]
    pub binary_version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file_bytes: Option<u64>,
    #[serde(default)]
    pub host_os: String,
    #[serde(default)]
    pub host_arch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_device: Option<String>,
}

/// Immutable per-run provenance & SHA-256 manifest locking inputs, binaries, seeds, and poses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunManifest {
    #[serde(default = "default_run_manifest_version")]
    pub manifest_version: String,
    pub run_id: u32,
    #[serde(default)]
    pub captured_at_ms: u64,
    pub complex_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default)]
    pub pipeline: ApexPipeline,
    #[serde(default)]
    pub profile: KiteProfile,
    #[serde(default)]
    pub receptor_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_sha256: Option<String>,
    #[serde(default)]
    pub prep_sha256: String,
    #[serde(default)]
    pub grid_box_sha256: String,
    #[serde(default)]
    pub output_poses_sha256: String,
    #[serde(default)]
    pub effective_seed: u64,
    #[serde(default)]
    pub reproducibility_grade: ReproducibilityGrade,
    #[serde(default)]
    pub binaries: Vec<BinaryFingerprint>,
}

impl Default for RunManifest {
    fn default() -> Self {
        Self {
            manifest_version: KITE_RUN_MANIFEST_VERSION.to_string(),
            run_id: 0,
            captured_at_ms: 0,
            complex_id: String::new(),
            ligand_id: None,
            pipeline: ApexPipeline::default(),
            profile: KiteProfile::default(),
            receptor_sha256: String::new(),
            ligand_sha256: None,
            prep_sha256: String::new(),
            grid_box_sha256: String::new(),
            output_poses_sha256: String::new(),
            effective_seed: 0,
            reproducibility_grade: ReproducibilityGrade::default(),
            binaries: Vec::new(),
        }
    }
}

/// Storage policy controlling whether large MD trajectory files are embedded in `.kiteproj` or referenced by SHA-256.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MdTrajectoryPolicy {
    #[default]
    AutoThreshold,
    AlwaysEmbed,
    ExternalRefOnly,
}

/// Storage descriptor for an archived MD trajectory inside `.kiteproj`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum MdTrajectoryStorage {
    EmbeddedBlob {
        filename: String,
        sha256: String,
        bytes: u64,
        frame_count: usize,
    },
    ExternalFileRef {
        original_filename: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        original_path: Option<String>,
        sha256: String,
        bytes: u64,
        frame_count: usize,
    },
}

/// Canonical entry in the content-addressed `blobs/<sha256>` manifest table.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobDescriptor {
    pub sha256: String,
    pub bytes: u64,
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// Optional UI workbench state bookmark restored after `.kiteproj` loading.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectViewBookmark {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_tab: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_complex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_run_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_pose_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_batch_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_md_session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub studio_preset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_optics: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_overrides: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_appearance: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residue_label_config: Option<serde_json::Value>,
}

/// Entity counts captured in [`ProjectManifest`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectCounts {
    pub uploaded_receptors: usize,
    pub ligands: usize,
    pub docking_runs: usize,
    pub batch_reports: usize,
    pub md_sessions: usize,
    pub provenance_entries: usize,
    pub blobs: usize,
}

/// Root `kiteproj.json` manifest stored inside a `.kiteproj` v1 bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectManifest {
    #[serde(default = "default_kiteproj_schema_version")]
    pub schema_version: String,
    pub project_id: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default)]
    pub created_at_ms: u64,
    #[serde(default)]
    pub kite_studio_version: String,
    #[serde(default = "default_protocol_version")]
    pub protocol_version: u16,
    #[serde(default)]
    pub counts: ProjectCounts,
    #[serde(default)]
    pub fixture_digests: BTreeMap<String, String>,
    #[serde(default)]
    pub blobs: Vec<BlobDescriptor>,
    #[serde(default)]
    pub entry_digests: BTreeMap<String, String>,
    #[serde(default)]
    pub manifest_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bookmark: Option<ProjectViewBookmark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign: Option<CampaignSpec>,
}

impl Default for ProjectManifest {
    fn default() -> Self {
        Self {
            schema_version: KITEPROJ_SCHEMA_VERSION.to_string(),
            project_id: String::new(),
            title: String::new(),
            notes: None,
            created_at_ms: 0,
            kite_studio_version: String::new(),
            protocol_version: PROTOCOL_VERSION,
            counts: ProjectCounts::default(),
            fixture_digests: BTreeMap::new(),
            blobs: Vec::new(),
            entry_digests: BTreeMap::new(),
            manifest_sha256: String::new(),
            bookmark: None,
            campaign: None,
        }
    }
}

/// SHA-256 verification and host environment drift report for a `.kiteproj` bundle.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectIntegrityReport {
    pub verified: bool,
    pub manifest_sha256_ok: bool,
    pub verified_blob_count: usize,
    #[serde(default)]
    pub tampered_blobs: Vec<String>,
    #[serde(default)]
    pub fixture_drift_warnings: Vec<String>,
    #[serde(default)]
    pub binary_drift_warnings: Vec<String>,
    #[serde(default)]
    pub missing_external_trajectories: Vec<String>,
}

/// Request payload to capture and save the current session into a `.kiteproj` archive.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectSaveRequest {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub md_trajectory_policy: MdTrajectoryPolicy,
    #[serde(default)]
    pub auto_embed_max_bytes: Option<u64>,
    #[serde(default)]
    pub bookmark: Option<ProjectViewBookmark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign: Option<CampaignSpec>,
}

/// Summary metadata returned alongside raw `.kiteproj` archive bytes.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectSaveSummary {
    pub manifest: ProjectManifest,
    pub archive_bytes: usize,
    pub archive_sha256: String,
    #[serde(default)]
    pub run_manifests: Vec<RunManifest>,
}

/// Non-mutating verification report produced by inspecting a `.kiteproj` archive.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectInspectReport {
    pub manifest: ProjectManifest,
    pub integrity: ProjectIntegrityReport,
    #[serde(default)]
    pub run_manifests: Vec<RunManifest>,
    #[serde(default)]
    pub batch_ids: Vec<String>,
    #[serde(default)]
    pub md_sessions: Vec<MdSessionSummary>,
}

/// Complete restored state and integrity summary returned after atomically loading a `.kiteproj` bundle.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectLoadResponse {
    pub manifest: ProjectManifest,
    pub integrity: ProjectIntegrityReport,
    #[serde(default)]
    pub run_manifests: Vec<RunManifest>,
    #[serde(default)]
    pub restored_complexes: Vec<ComplexSummary>,
    pub restored_ligands_count: usize,
    #[serde(default)]
    pub restored_run_ids: Vec<u32>,
    #[serde(default)]
    pub restored_batch_ids: Vec<String>,
    #[serde(default)]
    pub restored_md_sessions: Vec<MdSessionSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_grid_box: Option<GridBox>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_docking_result: Option<DockingJobResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_batch_report: Option<BatchDockingReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_md_report: Option<MdAnalysisReport>,
}

/// Live project & RunManifest audit snapshot surfaced to desktop UI, daemon, and CLI/MCP.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProjectAuditSnapshot {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_project: Option<ProjectManifest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub integrity: Option<ProjectIntegrityReport>,
    #[serde(default)]
    pub run_manifests: Vec<RunManifest>,
    pub uploaded_receptors: usize,
    pub ligands: usize,
    pub batch_reports: usize,
    pub md_sessions: usize,
    pub provenance_entries: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::KiteErrorCode;

    #[test]
    fn project_and_run_manifest_proto_types_round_trip_serde() {
        assert_eq!(
            KiteErrorCode::InvalidProjectArchive.as_str(),
            "INVALID_PROJECT_ARCHIVE"
        );
        assert_eq!(
            KiteErrorCode::ProjectIntegrityFailed.as_str(),
            "PROJECT_INTEGRITY_FAILED"
        );

        let run_manifest = RunManifest {
            manifest_version: KITE_RUN_MANIFEST_VERSION.to_string(),
            run_id: 7,
            captured_at_ms: 1_765_000_000_000,
            complex_id: "2HYY".to_string(),
            ligand_id: Some("STI".to_string()),
            pipeline: ApexPipeline::Dock,
            profile: KiteProfile::ApexPlus,
            receptor_sha256: "a".repeat(64),
            ligand_sha256: Some("b".repeat(64)),
            prep_sha256: "c".repeat(64),
            grid_box_sha256: "d".repeat(64),
            output_poses_sha256: "e".repeat(64),
            effective_seed: 42,
            reproducibility_grade: ReproducibilityGrade::GpuStochasticSeeded,
            binaries: vec![BinaryFingerprint {
                role: "docking".to_string(),
                binary_path: "C:\\kite\\kite.exe".to_string(),
                binary_version: "kite2-apex-plus".to_string(),
                sha256: Some("f".repeat(64)),
                file_bytes: Some(516_910_000),
                host_os: "windows".to_string(),
                host_arch: "x86_64".to_string(),
                gpu_device: Some("NVIDIA GeForce RTX 4070 Laptop GPU".to_string()),
            }],
        };
        let rt_run: RunManifest =
            serde_json::from_str(&serde_json::to_string(&run_manifest).unwrap()).unwrap();
        assert_eq!(rt_run, run_manifest);

        let save_req = ProjectSaveRequest {
            title: Some("2HYY Apex+ Reproducibility Bundle".to_string()),
            notes: Some("Verified with Boltz-2 GPU affinity".to_string()),
            md_trajectory_policy: MdTrajectoryPolicy::AutoThreshold,
            auto_embed_max_bytes: Some(64 * 1024 * 1024),
            bookmark: Some(ProjectViewBookmark {
                active_tab: Some("analyze".to_string()),
                active_complex: Some("2HYY".to_string()),
                active_run_id: Some(7),
                selected_pose_id: Some(1),
                scene_appearance: Some(serde_json::json!({
                    "presetId": "active-scene",
                    "components": {
                        "cartoon": { "visible": false },
                        "surface": { "visible": true, "material": "satin-studio" }
                    }
                })),
                residue_label_config: Some(serde_json::json!({
                    "scope": "interacting",
                    "showInStudio": true
                })),
                ..Default::default()
            }),
            campaign: None,
        };
        let rt_req: ProjectSaveRequest =
            serde_json::from_str(&serde_json::to_string(&save_req).unwrap()).unwrap();
        assert_eq!(rt_req, save_req);

        // Legacy bookmark JSON omitting `scene_appearance` and `residue_label_config`
        // must deserialize cleanly with `None`.
        let legacy_bm: ProjectViewBookmark = serde_json::from_value(serde_json::json!({
            "active_tab": "studio",
            "active_complex": "2HYY",
            "studio_preset": "waxy-sss"
        }))
        .unwrap();
        assert_eq!(legacy_bm.studio_preset.as_deref(), Some("waxy-sss"));
        assert_eq!(legacy_bm.scene_appearance, None);
        assert_eq!(legacy_bm.residue_label_config, None);

        let storage_ext = MdTrajectoryStorage::ExternalFileRef {
            original_filename: "traj.xtc".to_string(),
            original_path: Some("D:\\md\\traj.xtc".to_string()),
            sha256: "1".repeat(64),
            bytes: 2_500_000_000,
            frame_count: 1001,
        };
        let rt_storage: MdTrajectoryStorage =
            serde_json::from_str(&serde_json::to_string(&storage_ext).unwrap()).unwrap();
        assert_eq!(rt_storage, storage_ext);

        let manifest = ProjectManifest {
            schema_version: KITEPROJ_SCHEMA_VERSION.to_string(),
            project_id: "proj_001".to_string(),
            title: "2HYY Benchmark".to_string(),
            counts: ProjectCounts {
                docking_runs: 1,
                blobs: 2,
                ..Default::default()
            },
            blobs: vec![BlobDescriptor {
                sha256: "2".repeat(64),
                bytes: 1234,
                kind: "receptor".to_string(),
                label: Some("2HYY".to_string()),
            }],
            manifest_sha256: "3".repeat(64),
            ..Default::default()
        };
        let load_resp = ProjectLoadResponse {
            manifest,
            integrity: ProjectIntegrityReport {
                verified: true,
                manifest_sha256_ok: true,
                verified_blob_count: 2,
                ..Default::default()
            },
            run_manifests: vec![run_manifest],
            restored_run_ids: vec![7],
            ..Default::default()
        };
        let rt_load: ProjectLoadResponse =
            serde_json::from_str(&serde_json::to_string(&load_resp).unwrap()).unwrap();
        assert_eq!(rt_load, load_resp);
    }
}
