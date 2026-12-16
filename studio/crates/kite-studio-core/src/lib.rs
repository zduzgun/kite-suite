// SPDX-License-Identifier: Apache-2.0
//! Core PDB parsing, fixture management, benchmark generation, and KITE Apex docking engine.

pub mod analysis;
pub mod apex;
pub mod blender;
pub mod bundle;
pub mod campaign;
pub mod compare;
pub mod diagram2d;
pub mod export;
pub mod formats;
pub mod project;
pub mod registry;
pub(crate) mod runtime;
pub mod sha256;
pub mod superpose;
pub mod surface;
pub mod zip_archive;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use kite_md::{export_md_csv, MdError, MdSession};
use kite_proto::{
    encode_frame, encode_pose_frame, fnv1a32, ApexCalibrateRequest, ApexCalibrationReport,
    ApexCiteRequest, ApexCiteResponse, ApexDoctorReport, ApexDoctorRequest, ApexLicensesRequest,
    ApexLicensesResponse, ApexScoreReport, ApexScoreRequest, ApexTypeRawReport,
    ApexTypeRawRequest, ApexVerifyScoresReport, ApexVerifyScoresRequest, BatchDockingReport,
    BatchDockingSpec, BatchExportFormat, BatchProgressEvent, ComplexSequenceReport, ComplexSummary,
    DockingCapabilities, DockingJobResult, DockingJobSpec, DockingProgressEvent, FrameKind,
    GridBox, InteractionDiagram2dReport, InteractionKind, InteractionRow, KiteErrorCode,
    LigandLibraryItem, MdAlignMode, MdAnalysisReport, MdAnalyzeRequest, MdExportKind,
    MdOpenRequest, MdSessionSummary, MdUploadRequest, MeasureGeometryRequest, MeasurementResult,
    MolecularSurfaceRequest, MultiProteinBatchProgressEvent, MultiProteinBatchReport,
    MultiProteinBatchSpec, PosePayload, PrepConfig, ProvenanceActor, ProvenanceEntry,
    ReceptorFormat, ReceptorPrepReport, ResolvedMatrixPlan, RuntimeManifest, StructuredError,
    SuperposeRequest,
    SuperposeResult, SurfaceSasaMetrics, UploadLigandsRequest, UploadLigandsResponse,
    UploadReceptorRequest, UploadedReceptorResponse, PROTOCOL_VERSION,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use project::archive::ExternalReferencePolicy;

/// Canonical PDB atom identifier tuple `(model, chain, res_seq, ins_code, res_name, atom_name, alt_loc)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CanonicalAtomId {
    pub model: u16,
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: char,
    pub res_name: String,
    pub atom_name: String,
    pub alt_loc: char,
}

/// A parsed heavy atom from a PDB file, with coordinates centered at the ligand centroid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedAtom {
    pub id: CanonicalAtomId,
    pub serial: i32,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub elem: String,
    pub is_hetatm: bool,
}

/// Secondary structure span extracted from PDB `HELIX` or `SHEET` records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SecondaryStructureSpan {
    pub kind: char,
    pub chain: String,
    pub start: i32,
    pub end: i32,
}

/// Complete parsed protein-ligand complex ready for serialization into `TopologyBytes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedComplex {
    pub summary: ComplexSummary,
    pub centroid: [f64; 3],
    pub protein_atoms: Vec<ParsedAtom>,
    pub ligand_atoms: Vec<ParsedAtom>,
    pub helices: Vec<SecondaryStructureSpan>,
    pub sheets: Vec<SecondaryStructureSpan>,
}

/// Errors returned by [`StudioCore`].
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid complex identifier: {0:?}")]
    InvalidComplexId(String),

    #[error("complex fixture {id:?} not found in {dir}")]
    ComplexNotFound { id: String, dir: String },

    #[error("complex {0:?} contains no ligand atoms")]
    NoLigandAtoms(String),

    #[error("failed to read PDB fixture {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to parse PDB fixture {id:?}: {reason}")]
    Parse { id: String, reason: String },

    #[error(
        "invalid centered ligand coordinates for {id:?}: expected {expected} floats ({atoms} atoms), got {actual}"
    )]
    InvalidLigandCoords {
        id: String,
        atoms: usize,
        expected: usize,
        actual: usize,
    },

    #[error("invalid grid box configuration: {0}")]
    InvalidGridBox(String),

    #[error("invalid docking configuration for {field}: {reason}")]
    InvalidDockingConfig { field: String, reason: String },

    #[error("no search engines selected in KITE Apex configuration")]
    NoSearchEnginesSelected,

    #[error("unavailable KITE binary: {0}")]
    UnavailableKiteBinary(String),

    #[error("external KITE binary failed: {message}")]
    ExternalBinaryFailed {
        message: String,
        detail: Option<String>,
    },

    #[error("unsupported compute device: {0}")]
    UnsupportedComputeDevice(String),

    #[error("failed to serialize topology payload: {0}")]
    Serialize(#[from] serde_json::Error),

    #[error("unsupported molecular format: {0}")]
    UnsupportedFormat(String),

    #[error("ligand screening library is empty: {0}")]
    EmptyLigandLibrary(String),

    #[error("ligand {0:?} not found in session library")]
    LigandNotFound(String),

    #[error("batch screening job {0:?} not found")]
    BatchNotFound(String),

    #[error("batch screening job {0:?} was cancelled")]
    BatchCancelled(String),

    #[error("invalid geometry measurement: {0}")]
    InvalidMeasurement(String),

    #[error("invalid structural superposition: {0}")]
    InvalidSuperpose(String),

    #[error("MD session {0:?} not found")]
    MdSessionNotFound(String),

    #[error("invalid MD trajectory or topology input: {0}")]
    InvalidMdInput(String),

    #[error("action requires an active live KITE Studio window: {0}")]
    RequiresLiveWindow(String),

    #[error("access denied: {0}")]
    AccessDenied(String),

    #[error("agent or workbench session lost: {0}")]
    SessionLost(String),

    #[error("UI revision conflict: {0}")]
    RevisionConflict(String),

    #[error("invalid .kiteproj project archive: {0}")]
    InvalidProjectArchive(String),

    #[error("project archive integrity verification failed: {0}")]
    ProjectIntegrityFailed(String),

    #[error("campaign target has no assigned ligands: {0}")]
    CampaignEmptyTarget(String),

    #[error("apo protein target requires explicit Custom Box or Blind confirmation: {0}")]
    CampaignApoBlindUnconfirmed(String),

    #[error("campaign assignment references unresolved ligand set or protein group: {0}")]
    CampaignUnresolvedSet(String),
}

impl CoreError {
    /// Converts a [`CoreError`] into a wire-safe [`StructuredError`] with canonical [`KiteErrorCode`].
    pub fn to_structured_error(&self) -> StructuredError {
        match self {
            Self::InvalidComplexId(_) => StructuredError {
                code: KiteErrorCode::InvalidComplexId,
                message: self.to_string(),
                field: Some("complex_id".to_string()),
                detail: None,
            },
            Self::ComplexNotFound { id, dir } => StructuredError {
                code: KiteErrorCode::ComplexNotFound,
                message: self.to_string(),
                field: Some("complex_id".to_string()),
                detail: Some(format!("id={id}, dir={dir}")),
            },
            Self::NoLigandAtoms(_) => StructuredError {
                code: KiteErrorCode::NoLigandAtoms,
                message: self.to_string(),
                field: Some("complex_id".to_string()),
                detail: None,
            },
            Self::Io { path, .. } => StructuredError {
                code: KiteErrorCode::IoError,
                message: self.to_string(),
                field: None,
                detail: Some(path.clone()),
            },
            Self::Parse { id, reason } => StructuredError {
                code: KiteErrorCode::ParseError,
                message: self.to_string(),
                field: None,
                detail: Some(format!("{id}: {reason}")),
            },
            Self::InvalidLigandCoords { .. } => StructuredError {
                code: KiteErrorCode::InvalidLigandCoords,
                message: self.to_string(),
                field: Some("coords_centered".to_string()),
                detail: None,
            },
            Self::InvalidGridBox(_) => StructuredError {
                code: KiteErrorCode::InvalidGridBox,
                message: self.to_string(),
                field: Some("grid_box".to_string()),
                detail: None,
            },
            Self::InvalidDockingConfig { field, reason } => StructuredError {
                code: KiteErrorCode::InvalidDockingConfig,
                message: self.to_string(),
                field: Some(field.clone()),
                detail: Some(reason.clone()),
            },
            Self::NoSearchEnginesSelected => StructuredError {
                code: KiteErrorCode::NoSearchEnginesSelected,
                message: self.to_string(),
                field: Some("search".to_string()),
                detail: None,
            },
            Self::UnavailableKiteBinary(detail) => StructuredError {
                code: KiteErrorCode::UnavailableKiteBinary,
                message: self.to_string(),
                field: Some("execution.kite_bin_path".to_string()),
                detail: Some(detail.clone()),
            },
            Self::ExternalBinaryFailed { message, detail } => StructuredError {
                code: KiteErrorCode::ExternalBinaryFailed,
                message: message.clone(),
                field: Some("execution.kite_bin_path".to_string()),
                detail: detail.clone(),
            },
            Self::UnsupportedComputeDevice(detail) => StructuredError {
                code: KiteErrorCode::UnsupportedComputeDevice,
                message: self.to_string(),
                field: Some("runtime.compute_device".to_string()),
                detail: Some(detail.clone()),
            },
            Self::Serialize(err) => StructuredError {
                code: KiteErrorCode::InternalError,
                message: self.to_string(),
                field: None,
                detail: Some(err.to_string()),
            },
            Self::UnsupportedFormat(detail) => StructuredError {
                code: KiteErrorCode::UnsupportedFormat,
                message: self.to_string(),
                field: Some("format".to_string()),
                detail: Some(detail.clone()),
            },
            Self::EmptyLigandLibrary(detail) => StructuredError {
                code: KiteErrorCode::EmptyLigandLibrary,
                message: self.to_string(),
                field: Some("ligand_ids".to_string()),
                detail: Some(detail.clone()),
            },
            Self::LigandNotFound(id) => StructuredError {
                code: KiteErrorCode::LigandNotFound,
                message: self.to_string(),
                field: Some("ligand_id".to_string()),
                detail: Some(id.clone()),
            },
            Self::BatchNotFound(id) => StructuredError {
                code: KiteErrorCode::BatchNotFound,
                message: self.to_string(),
                field: Some("batch_id".to_string()),
                detail: Some(id.clone()),
            },
            Self::BatchCancelled(id) => StructuredError {
                code: KiteErrorCode::BatchCancelled,
                message: self.to_string(),
                field: Some("batch_id".to_string()),
                detail: Some(id.clone()),
            },
            Self::InvalidMeasurement(reason) => StructuredError {
                code: KiteErrorCode::InvalidMeasurement,
                message: self.to_string(),
                field: Some("atoms".to_string()),
                detail: Some(reason.clone()),
            },
            Self::InvalidSuperpose(reason) => StructuredError {
                code: KiteErrorCode::InvalidSuperpose,
                message: self.to_string(),
                field: Some("superpose".to_string()),
                detail: Some(reason.clone()),
            },
            Self::MdSessionNotFound(id) => StructuredError {
                code: KiteErrorCode::MdSessionNotFound,
                message: self.to_string(),
                field: Some("session_id".to_string()),
                detail: Some(id.clone()),
            },
            Self::InvalidMdInput(reason) => StructuredError {
                code: KiteErrorCode::InvalidMdInput,
                message: self.to_string(),
                field: Some("md".to_string()),
                detail: Some(reason.clone()),
            },
            Self::RequiresLiveWindow(detail) => StructuredError {
                code: KiteErrorCode::RequiresLiveWindow,
                message: self.to_string(),
                field: None,
                detail: Some(detail.clone()),
            },
            Self::AccessDenied(detail) => StructuredError {
                code: KiteErrorCode::AccessDenied,
                message: self.to_string(),
                field: None,
                detail: Some(detail.clone()),
            },
            Self::SessionLost(detail) => StructuredError {
                code: KiteErrorCode::SessionLost,
                message: self.to_string(),
                field: None,
                detail: Some(detail.clone()),
            },
            Self::RevisionConflict(detail) => StructuredError {
                code: KiteErrorCode::RevisionConflict,
                message: self.to_string(),
                field: Some("expected_revision".to_string()),
                detail: Some(detail.clone()),
            },
            Self::InvalidProjectArchive(detail) => StructuredError {
                code: KiteErrorCode::InvalidProjectArchive,
                message: self.to_string(),
                field: Some("project".to_string()),
                detail: Some(detail.clone()),
            },
            Self::ProjectIntegrityFailed(detail) => StructuredError {
                code: KiteErrorCode::ProjectIntegrityFailed,
                message: self.to_string(),
                field: Some("manifest_sha256".to_string()),
                detail: Some(detail.clone()),
            },
            Self::CampaignEmptyTarget(detail) => StructuredError {
                code: KiteErrorCode::CampaignEmptyTarget,
                message: self.to_string(),
                field: Some("targets".to_string()),
                detail: Some(detail.clone()),
            },
            Self::CampaignApoBlindUnconfirmed(detail) => StructuredError {
                code: KiteErrorCode::CampaignApoBlindUnconfirmed,
                message: self.to_string(),
                field: Some("targets".to_string()),
                detail: Some(detail.clone()),
            },
            Self::CampaignUnresolvedSet(detail) => StructuredError {
                code: KiteErrorCode::CampaignUnresolvedSet,
                message: self.to_string(),
                field: Some("campaign".to_string()),
                detail: Some(detail.clone()),
            },
        }
    }
}

fn map_md_error(err: MdError) -> CoreError {
    match err {
        MdError::SessionNotFound(id) => CoreError::MdSessionNotFound(id),
        MdError::InvalidInput(msg) => CoreError::InvalidMdInput(msg),
        MdError::Io { path, source } => CoreError::Io { path, source },
        MdError::Proto(e) => CoreError::InvalidMdInput(e.to_string()),
    }
}

/// Decodes standard Base64 ASCII text (ignoring ASCII whitespace) into raw bytes.
pub fn decode_base64_standard(input: &str) -> Result<Vec<u8>, CoreError> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err(CoreError::InvalidMdInput(
            "invalid base64 trajectory payload length".to_string(),
        ));
    }
    let decode_char = |c: u8| -> Result<u8, CoreError> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(CoreError::InvalidMdInput(format!(
                "invalid base64 character {:?}",
                c as char
            ))),
        }
    };
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for (idx, chunk) in clean.as_chunks::<4>().0.iter().enumerate() {
        let is_last = (idx + 1) * 4 == clean.len();
        let a = decode_char(chunk[0])?;
        let b = decode_char(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 || pad3) && !is_last {
            return Err(CoreError::InvalidMdInput(
                "unexpected '=' padding in base64 payload".to_string(),
            ));
        }
        if pad2 && !pad3 {
            return Err(CoreError::InvalidMdInput(
                "malformed '=' padding in base64 payload".to_string(),
            ));
        }
        let c = if pad2 { 0 } else { decode_char(chunk[2])? };
        let d = if pad3 { 0 } else { decode_char(chunk[3])? };
        out.push((a << 2) | (b >> 4));
        if !pad2 {
            out.push((b << 4) | (c >> 2));
        }
        if !pad3 {
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

/// Encodes raw bytes using RFC 4648 standard Base64 (`+`, `/`, `=` padding).
pub fn encode_base64_standard(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as usize;
        let b1 = chunk.get(1).copied().unwrap_or(0) as usize;
        let b2 = chunk.get(2).copied().unwrap_or(0) as usize;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[(triple >> 18) & 0x3F] as char);
        out.push(TABLE[(triple >> 12) & 0x3F] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(triple >> 6) & 0x3F] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[triple & 0x3F] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Completed single-ligand docking execution retained in [`StudioCore`] (`RunStore`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredDockingRun {
    pub run_id: u32,
    pub spec: DockingJobSpec,
    pub result: DockingJobResult,
    pub created_at_ms: u64,
    #[serde(default)]
    pub run_manifest: kite_proto::RunManifest,
}

const MAX_STORED_DOCKING_RUNS: usize = 64;
const MAX_PROVENANCE_ENTRIES: usize = 2000;

/// Returns current Unix timestamp in milliseconds.
pub fn current_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Returns the user-local directory for AI bridge session discovery (`live-session.json` / `headless-session.json`).
pub fn agent_state_dir() -> PathBuf {
    if let Ok(ovr) = std::env::var("KITE_AGENT_STATE_DIR") {
        let trimmed = ovr.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(windows)]
    {
        for key in ["LOCALAPPDATA", "APPDATA"] {
            if let Ok(base) = std::env::var(key) {
                let trimmed = base.trim();
                if !trimmed.is_empty() {
                    return PathBuf::from(trimmed).join("KITE-STUDIO").join("agent");
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(".kite-studio").join("agent");
        }
    }
    std::env::temp_dir().join("kite-studio-agent")
}

/// Returns the default directory used for managed AI agent artifacts and exports.
pub fn default_agent_artifact_dir() -> PathBuf {
    if let Ok(ovr) = std::env::var("KITE_AGENT_ARTIFACT_DIR") {
        let trimmed = ovr.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    agent_state_dir().join("artifacts")
}

/// Sanitizes an artifact filename stem for safe, non-traversing cross-platform file creation.
pub fn sanitize_artifact_stem(raw: &str, fallback: &str, max_len: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_len));
    let mut prev_sep = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_sep = false;
        } else if (ch == '-' || ch == '_') && !out.is_empty() && !prev_sep {
            out.push(ch);
            prev_sep = true;
        } else if !out.is_empty() && !prev_sep {
            out.push('_');
            prev_sep = true;
        }
        if out.len() >= max_len {
            break;
        }
    }
    let trimmed = out.trim_matches(|c| c == '_' || c == '-' || c == '.');
    let candidate = if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    };
    let upper = candidate.to_ascii_uppercase();
    let is_reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || ((upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.len() == 4
            && upper.as_bytes()[3].is_ascii_digit());
    if is_reserved {
        format!("kite_{candidate}")
    } else {
        candidate
    }
}

/// Main engine coordinating PDB/mmCIF fixtures, session registry, batch docking, binary frames, and manifest reporting.
#[derive(Debug, Clone)]
pub struct StudioCore {
    fixtures_dir: PathBuf,
    bundled_bin_dir: Option<PathBuf>,
    bundled_bridge_script: Option<PathBuf>,
    prefs_path: PathBuf,
    registry: Arc<RwLock<registry::SessionRegistry>>,
    batch_state: Arc<apex::batch::BatchRuntimeState>,
    blender_state: Arc<blender::BlenderBridgeState>,
    md_sessions: Arc<RwLock<BTreeMap<String, Arc<MdSession>>>>,
    md_counter: Arc<AtomicU64>,
    run_counter: Arc<AtomicU64>,
    runs: Arc<RwLock<BTreeMap<u32, StoredDockingRun>>>,
    active_boxes: Arc<RwLock<BTreeMap<String, GridBox>>>,
    provenance: Arc<RwLock<Vec<ProvenanceEntry>>>,
    prov_counter: Arc<AtomicU64>,
    last_project_state: Arc<RwLock<Option<(kite_proto::ProjectManifest, kite_proto::ProjectIntegrityReport)>>>,
}

impl StudioCore {
    /// Creates a new [`StudioCore`] pointing at `fixtures_dir`.
    pub fn new(fixtures_dir: PathBuf) -> Self {
        Self {
            fixtures_dir,
            bundled_bin_dir: None,
            bundled_bridge_script: None,
            prefs_path: blender::default_user_prefs_path(),
            registry: Arc::new(RwLock::new(registry::SessionRegistry::new())),
            batch_state: Arc::new(apex::batch::BatchRuntimeState::new()),
            blender_state: Arc::new(blender::BlenderBridgeState::new()),
            md_sessions: Arc::new(RwLock::new(BTreeMap::new())),
            md_counter: Arc::new(AtomicU64::new(1)),
            run_counter: Arc::new(AtomicU64::new(1)),
            runs: Arc::new(RwLock::new(BTreeMap::new())),
            active_boxes: Arc::new(RwLock::new(BTreeMap::new())),
            provenance: Arc::new(RwLock::new(Vec::new())),
            prov_counter: Arc::new(AtomicU64::new(1)),
            last_project_state: Arc::new(RwLock::new(None)),
        }
    }

    /// Configures an optional bundled executable resource directory (e.g. Tauri `resources/bin`).
    pub fn with_bundled_bin_dir(mut self, dir: PathBuf) -> Self {
        self.bundled_bin_dir = Some(dir);
        self
    }

    /// Configures the packaged readable `kite_blender_bridge.py` resource file path.
    pub fn with_bundled_bridge_script(mut self, path: PathBuf) -> Self {
        self.bundled_bridge_script = Some(path);
        self
    }

    /// Configures an explicit user preferences JSON path (isolated for tests).
    pub fn with_prefs_path(mut self, path: PathBuf) -> Self {
        self.prefs_path = path;
        self
    }

    /// Returns the optional bundled binary directory, if configured.
    pub fn bundled_bin_dir(&self) -> Option<&Path> {
        self.bundled_bin_dir.as_deref()
    }

    /// Returns the optional bundled `kite_blender_bridge.py` path, if configured.
    pub fn bundled_bridge_script(&self) -> Option<&Path> {
        self.bundled_bridge_script.as_deref()
    }

    /// Returns the configured user preferences JSON path.
    pub fn prefs_path(&self) -> &Path {
        &self.prefs_path
    }

    /// Returns the configured fixtures directory path.
    pub fn fixtures_dir(&self) -> &Path {
        &self.fixtures_dir
    }

    /// Returns a reference to the shared session registry.
    pub fn registry(&self) -> &Arc<RwLock<registry::SessionRegistry>> {
        &self.registry
    }

    /// Returns a reference to the shared batch runtime state.
    pub fn batch_state(&self) -> &apex::batch::BatchRuntimeState {
        &self.batch_state
    }

    fn list_fixture_complexes(&self) -> Vec<ComplexSummary> {
        let Ok(entries) = fs::read_dir(&self.fixtures_dir) else {
            return Vec::new();
        };

        let mut pdb_paths: Vec<(String, PathBuf)> = entries
            .filter_map(|entry| entry.ok())
            .filter_map(|entry| {
                let path = entry.path();
                if !path.is_file() {
                    return None;
                }
                let ext = path.extension()?.to_str()?;
                if !ext.eq_ignore_ascii_case("pdb") {
                    return None;
                }
                let stem = path.file_stem()?.to_str()?.to_ascii_uppercase();
                Some((stem, path))
            })
            .collect();

        pdb_paths.sort_by(|a, b| a.0.cmp(&b.0));

        pdb_paths
            .into_iter()
            .filter_map(|(id, path)| parse_pdb_file(&id, &path).ok().map(|c| c.summary))
            .collect()
    }

    /// Lists all valid `.pdb` fixtures plus user-uploaded receptors in deterministic order.
    pub fn list_complexes(&self) -> Vec<ComplexSummary> {
        let mut list = self.list_fixture_complexes();
        if let Ok(reg) = self.registry.read() {
            list.extend(reg.list_receptor_summaries());
        }
        list
    }

    pub(crate) fn load_receptor_bundle(
        &self,
        id: &str,
    ) -> Result<registry::LoadedReceptorBundle, CoreError> {
        validate_complex_id(id)?;
        if let Ok(reg) = self.registry.read() {
            if let Some(stored) = reg.get_receptor(id) {
                return Ok(registry::LoadedReceptorBundle {
                    complex: stored.complex.clone(),
                    aux: stored.aux.clone(),
                    raw_pdb_path: None,
                    format: stored.format,
                });
            }
        }

        let path = self.resolve_pdb_path(id)?;
        let canonical_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_else(|| id.to_ascii_uppercase());
        let raw_bytes = fs::read(&path).map_err(|source| CoreError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let fnv1a_hex = format!("{:08x}", fnv1a32(&raw_bytes));
        let text = String::from_utf8_lossy(&raw_bytes);
        let complex = parse_pdb_text(&canonical_id, &text, fnv1a_hex)?;
        let aux = formats::parse_pdb_aux_records(&text, &complex.summary.ligand_res, complex.centroid);
        Ok(registry::LoadedReceptorBundle {
            complex,
            aux,
            raw_pdb_path: Some(path),
            format: ReceptorFormat::Pdb,
        })
    }

    /// Loads and parses a single complex fixture or user-uploaded receptor by ID (case-insensitive).
    pub fn load_complex(&self, id: &str) -> Result<ParsedComplex, CoreError> {
        Ok(self.load_receptor_bundle(id)?.complex)
    }

    /// Loads complex `id` and encodes its parsed topology as a [`FrameKind::TopologyBytes`] binary frame.
    pub fn load_complex_frame(&self, id: &str, request_id: u64) -> Result<Vec<u8>, CoreError> {
        let complex = self.load_complex(id)?;
        let element_count = (complex.protein_atoms.len() + complex.ligand_atoms.len()) as u32;
        let payload = serde_json::to_vec(&complex)?;
        Ok(encode_frame(
            FrameKind::TopologyBytes,
            request_id,
            element_count,
            &payload,
        ))
    }

    /// Generates a deterministic [`FrameKind::BenchBlob`] frame of `size_bytes` payload bytes.
    pub fn generate_bench_frame(&self, size_bytes: usize, request_id: u64) -> Vec<u8> {
        let mut payload = vec![0u8; size_bytes];
        for (i, slot) in payload.iter_mut().enumerate() {
            *slot = ((i.wrapping_mul(31) ^ (i >> 7)).wrapping_add(0xA5)) as u8;
        }
        let element_count = u32::try_from(size_bytes).unwrap_or(u32::MAX);
        encode_frame(FrameKind::BenchBlob, request_id, element_count, &payload)
    }

    /// Generates a synthetic preview/benchmark rigid-body oscillation pose stream (`PoseFrame`)
    /// around the reference crystal ligand for WebSocket throughput tests (never used by docking).
    pub fn generate_pose_frames(
        &self,
        id: &str,
        run_id: u32,
        count: u32,
    ) -> Result<Vec<Vec<u8>>, CoreError> {
        let complex = self.load_complex(id)?;
        if complex.ligand_atoms.is_empty() {
            return Err(CoreError::NoLigandAtoms(complex.summary.id));
        }

        let mut frames = Vec::with_capacity(count as usize);
        let atom_count = complex.ligand_atoms.len();
        let run_phase = (run_id as f64) * 0.73;

        for idx in 0..count {
            let phase = if count <= 1 {
                0.0
            } else {
                (idx as f64) * std::f64::consts::TAU / (count as f64)
            };

            // Smooth periodic docking oscillation around the centered crystal pose.
            let excursion = 0.5 - 0.5 * phase.cos();
            let synthetic_bench_metric = (-11.4 + 2.8 * excursion) as f32;
            let _ = synthetic_bench_metric;

            // Rigid-body rotation + pocket translation.
            let yaw = 0.14 * (phase + run_phase).sin() * excursion;
            let pitch = 0.10 * (phase * 2.0 + run_phase).cos() * excursion;
            let roll = 0.08 * (phase * 1.5 - run_phase).sin() * excursion;

            let tx = 0.42 * (phase + run_phase * 0.5).sin() * excursion;
            let ty = 0.30 * (phase * 2.0 + 0.4).sin() * excursion;
            let tz = 0.36 * (phase - run_phase * 0.3).cos() * excursion;

            let (sy, cy) = yaw.sin_cos();
            let (sp, cp) = pitch.sin_cos();
            let (sr, cr) = roll.sin_cos();

            let mut coords = Vec::with_capacity(atom_count * 3);
            for (atom_idx, atom) in complex.ligand_atoms.iter().enumerate() {
                let x0 = atom.x as f64;
                let y0 = atom.y as f64;
                let z0 = atom.z as f64;

                // Rotate around Z (roll), X (pitch), Y (yaw)
                let x1 = x0 * cr - y0 * sr;
                let y1 = x0 * sr + y0 * cr;
                let z1 = z0;

                let x2 = x1;
                let y2 = y1 * cp - z1 * sp;
                let z2 = y1 * sp + z1 * cp;

                let x3 = x2 * cy + z2 * sy;
                let y3 = y2;
                let z3 = -x2 * sy + z2 * cy;

                // Subtle local torsional breathing (~0.06 A) preserving covalent bond lengths
                let flex_scale = 0.06 * excursion;
                let atom_phase = phase + (atom_idx as f64) * 0.45 + run_phase;
                let fx = flex_scale * atom_phase.sin();
                let fy = flex_scale * (atom_phase * 1.3).cos();
                let fz = flex_scale * (atom_phase * 0.7).sin();

                coords.push((x3 + tx + fx) as f32);
                coords.push((y3 + ty + fy) as f32);
                coords.push((z3 + tz + fz) as f32);
            }

            let pose = PosePayload {
                run_id,
                pose_id: idx + 1,
                score_kcal: synthetic_bench_metric,
                coords,
            };
            frames.push(encode_pose_frame(u64::from(idx) + 1, &pose));
        }

        Ok(frames)
    }

    /// Returns supported KITE Apex CLI profiles, discovered binaries, pipelines, and detected host info.
    pub fn docking_capabilities(&self) -> DockingCapabilities {
        let detected_cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 64);
        let kite_bin_path_env_set = std::env::var("KITE_BIN_PATH")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        let mut discovered_binaries = apex::external::discover_kite_binaries();
        let affinity_discovered = apex::external::discover_affinity_binaries(self.bundled_bin_dir());
        for cand in affinity_discovered {
            if !discovered_binaries
                .iter()
                .any(|d| d.path.eq_ignore_ascii_case(&cand.path))
            {
                discovered_binaries.push(cand);
            }
        }
        let resolved = apex::external::resolve_kite_binary(None).ok();
        let resolved_kite_bin_path = resolved
            .as_ref()
            .map(|b| apex::external::clean_display_path(&b.path));
        let binary_version = resolved.as_ref().map(|b| b.version.clone());
        let resolved_affinity =
            apex::external::resolve_affinity_binary(None, self.bundled_bin_dir()).ok();
        let resolved_affinity_bin_path = resolved_affinity
            .as_ref()
            .map(|b| apex::external::clean_display_path(&b.path));
        let affinity_binary_version = resolved_affinity.as_ref().map(|b| b.version.clone());
        let supports_apex_plus = resolved.as_ref().is_some_and(|b| b.supports_apex_plus)
            || discovered_binaries.iter().any(|b| b.supports_apex_plus);
        let supports_boltz2_affinity = resolved_affinity
            .as_ref()
            .is_some_and(|b| b.supports_boltz2_affinity);
        let supports_universal_rescore = resolved_affinity
            .as_ref()
            .is_some_and(|b| b.supports_universal_rescore);

        let discovered_vina_binaries = apex::vina::discover_vina_binaries(self.bundled_bin_dir());
        let resolved_vina = apex::vina::resolve_vina_binary(None, self.bundled_bin_dir()).ok();
        let resolved_vina_bin_path = resolved_vina
            .as_ref()
            .map(|b| apex::external::clean_display_path(&b.path));
        let vina_binary_version = resolved_vina.as_ref().map(|b| b.version.clone());
        let mut profiles_detail = resolved
            .as_ref()
            .map(|b| b.profiles.clone())
            .unwrap_or_else(apex::external::default_profiles_detail);
        if supports_apex_plus
            && !profiles_detail
                .iter()
                .any(|p| p.id == "apex+" || p.id == "apex_plus")
        {
            profiles_detail.push(kite_proto::ApexProfileDescriptor {
                id: "apex+".to_string(),
                label: "Apex+ (4 physical + Boltz-2 RePaint diffusion)".to_string(),
                engines: vec![
                    "kite3".to_string(),
                    "qvina2".to_string(),
                    "gnina".to_string(),
                    "kite_ga".to_string(),
                    "kite2".to_string(),
                ],
                is_default: false,
            });
        }
        let cal_path = apex::external::default_calibration_cache_path();
        let calibration_available = cal_path.is_file();

        let mut defaults = DockingCapabilities::default();
        if supports_apex_plus && !defaults.profiles.contains(&kite_proto::KiteProfile::ApexPlus) {
            defaults.profiles.push(kite_proto::KiteProfile::ApexPlus);
        }
        if supports_apex_plus && !defaults.search_engines.iter().any(|e| e == "kite2") {
            defaults.search_engines.push("kite2".to_string());
        }

        DockingCapabilities {
            detected_cpu_cores,
            kite_bin_path_env_set,
            builtin_apex: false,
            resolved_kite_bin_path,
            binary_version,
            discovered_binaries,
            resolved_vina_bin_path,
            vina_binary_version,
            discovered_vina_binaries,
            resolved_affinity_bin_path,
            affinity_binary_version,
            supports_apex_plus,
            supports_boltz2_affinity,
            supports_universal_rescore,
            profiles_detail,
            default_calibration_path: Some(cal_path.display().to_string()),
            calibration_available,
            ..defaults
        }
    }

    /// Returns runtime metadata, protocol version, and fixture inventory summary.
    pub fn runtime_manifest(&self) -> RuntimeManifest {
        RuntimeManifest {
            app: "KITE Studio".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            license: "Apache-2.0".to_string(),
            protocol_version: PROTOCOL_VERSION,
            zero_gpl: true,
            fixtures_count: self.list_complexes().len(),
            capabilities: Some(self.docking_capabilities()),
        }
    }

    /// Serializes both [`RuntimeManifest`] and complex summaries as pretty JSON for CLI inspection.
    pub fn inspect_json(&self) -> Result<String, CoreError> {
        #[derive(Serialize)]
        struct InspectReport {
            manifest: RuntimeManifest,
            complexes: Vec<ComplexSummary>,
        }

        let complexes = self.list_complexes();
        let manifest = RuntimeManifest {
            app: "KITE Studio".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            license: "Apache-2.0".to_string(),
            protocol_version: PROTOCOL_VERSION,
            zero_gpl: true,
            fixtures_count: complexes.len(),
            capabilities: Some(self.docking_capabilities()),
        };
        Ok(serde_json::to_string_pretty(&InspectReport {
            manifest,
            complexes,
        })?)
    }

    /// Inspects receptor preparation status using default [`PrepConfig`].
    pub fn inspect_receptor_prep(&self, id: &str) -> Result<ReceptorPrepReport, CoreError> {
        self.inspect_receptor_prep_with_config(id, &PrepConfig::default())
    }

    /// Inspects receptor and ligand preparation status under an explicit [`PrepConfig`].
    pub fn inspect_receptor_prep_with_config(
        &self,
        id: &str,
        prep: &PrepConfig,
    ) -> Result<ReceptorPrepReport, CoreError> {
        let bundle = self.load_receptor_bundle(id)?;
        apex::prep::inspect_receptor_prep_with_aux(&bundle.complex, &bundle.aux, prep)
    }

    /// Computes a crystal-coordinate 3D docking grid box around the ligand (or active site / protein center for apo receptors).
    pub fn auto_grid_box(&self, id: &str, padding_angstrom: f32) -> Result<GridBox, CoreError> {
        if !padding_angstrom.is_finite() || padding_angstrom < 0.0 {
            return Err(CoreError::InvalidGridBox(format!(
                "padding_angstrom must be finite and non-negative, got {padding_angstrom}"
            )));
        }
        let bundle = self.load_receptor_bundle(id)?;
        let complex = bundle.complex;
        if complex.ligand_atoms.is_empty() {
            if !bundle.aux.metal_atoms.is_empty() {
                let n = bundle.aux.metal_atoms.len() as f64;
                let mut sum = [0.0_f64; 3];
                for m in &bundle.aux.metal_atoms {
                    sum[0] += m.x + complex.centroid[0];
                    sum[1] += m.y + complex.centroid[1];
                    sum[2] += m.z + complex.centroid[2];
                }
                let span = (20.0_f32 + padding_angstrom).clamp(20.0, 40.0);
                return Ok(GridBox {
                    center: [
                        (sum[0] / n) as f32,
                        (sum[1] / n) as f32,
                        (sum[2] / n) as f32,
                    ],
                    size: [span, span, span],
                    padding_angstrom,
                });
            }
            if !complex.protein_atoms.is_empty() {
                let mut min_xyz = [f64::INFINITY; 3];
                let mut max_xyz = [f64::NEG_INFINITY; 3];
                let mut sum = [0.0_f64; 3];
                for atom in &complex.protein_atoms {
                    let cx = f64::from(atom.x) + complex.centroid[0];
                    let cy = f64::from(atom.y) + complex.centroid[1];
                    let cz = f64::from(atom.z) + complex.centroid[2];
                    sum[0] += cx;
                    sum[1] += cy;
                    sum[2] += cz;
                    min_xyz[0] = min_xyz[0].min(cx);
                    min_xyz[1] = min_xyz[1].min(cy);
                    min_xyz[2] = min_xyz[2].min(cz);
                    max_xyz[0] = max_xyz[0].max(cx);
                    max_xyz[1] = max_xyz[1].max(cy);
                    max_xyz[2] = max_xyz[2].max(cz);
                }
                let n = complex.protein_atoms.len() as f64;
                let pad2 = 2.0 * f64::from(padding_angstrom);
                let size = [
                    ((max_xyz[0] - min_xyz[0]) * 0.4 + pad2).clamp(20.0, 40.0) as f32,
                    ((max_xyz[1] - min_xyz[1]) * 0.4 + pad2).clamp(20.0, 40.0) as f32,
                    ((max_xyz[2] - min_xyz[2]) * 0.4 + pad2).clamp(20.0, 40.0) as f32,
                ];
                return Ok(GridBox {
                    center: [
                        (sum[0] / n) as f32,
                        (sum[1] / n) as f32,
                        (sum[2] / n) as f32,
                    ],
                    size,
                    padding_angstrom,
                });
            }
            return Err(CoreError::NoLigandAtoms(complex.summary.id));
        }

        let mut min_xyz = [f64::INFINITY; 3];
        let mut max_xyz = [f64::NEG_INFINITY; 3];
        for atom in &complex.ligand_atoms {
            let cx = f64::from(atom.x) + complex.centroid[0];
            let cy = f64::from(atom.y) + complex.centroid[1];
            let cz = f64::from(atom.z) + complex.centroid[2];

            min_xyz[0] = min_xyz[0].min(cx);
            min_xyz[1] = min_xyz[1].min(cy);
            min_xyz[2] = min_xyz[2].min(cz);

            max_xyz[0] = max_xyz[0].max(cx);
            max_xyz[1] = max_xyz[1].max(cy);
            max_xyz[2] = max_xyz[2].max(cz);
        }

        let pad2 = 2.0 * f64::from(padding_angstrom);
        let center = [
            ((min_xyz[0] + max_xyz[0]) * 0.5) as f32,
            ((min_xyz[1] + max_xyz[1]) * 0.5) as f32,
            ((min_xyz[2] + max_xyz[2]) * 0.5) as f32,
        ];
        let size = [
            (max_xyz[0] - min_xyz[0] + pad2).max(12.0) as f32,
            (max_xyz[1] - min_xyz[1] + pad2).max(12.0) as f32,
            (max_xyz[2] - min_xyz[2] + pad2).max(12.0) as f32,
        ];

        Ok(GridBox {
            center,
            size,
            padding_angstrom,
        })
    }

    /// Computes a whole-receptor blind docking grid box covering all heavy protein + metal/cofactor atoms plus padding.
    pub fn whole_receptor_grid_box(
        &self,
        id: &str,
        padding_angstrom: f32,
    ) -> Result<GridBox, CoreError> {
        if !padding_angstrom.is_finite() || padding_angstrom < 0.0 || padding_angstrom > 40.0 {
            return Err(CoreError::InvalidGridBox(format!(
                "padding_angstrom must be finite and in [0, 40], got {padding_angstrom}"
            )));
        }
        let bundle = self.load_receptor_bundle(id)?;
        let complex = bundle.complex;
        let mut min_xyz = [f64::INFINITY; 3];
        let mut max_xyz = [f64::NEG_INFINITY; 3];
        let mut count = 0usize;

        for atom in &complex.protein_atoms {
            let cx = f64::from(atom.x) + complex.centroid[0];
            let cy = f64::from(atom.y) + complex.centroid[1];
            let cz = f64::from(atom.z) + complex.centroid[2];
            min_xyz[0] = min_xyz[0].min(cx);
            min_xyz[1] = min_xyz[1].min(cy);
            min_xyz[2] = min_xyz[2].min(cz);
            max_xyz[0] = max_xyz[0].max(cx);
            max_xyz[1] = max_xyz[1].max(cy);
            max_xyz[2] = max_xyz[2].max(cz);
            count += 1;
        }
        for m in &bundle.aux.metal_atoms {
            let cx = m.x + complex.centroid[0];
            let cy = m.y + complex.centroid[1];
            let cz = m.z + complex.centroid[2];
            min_xyz[0] = min_xyz[0].min(cx);
            min_xyz[1] = min_xyz[1].min(cy);
            min_xyz[2] = min_xyz[2].min(cz);
            max_xyz[0] = max_xyz[0].max(cx);
            max_xyz[1] = max_xyz[1].max(cy);
            max_xyz[2] = max_xyz[2].max(cz);
            count += 1;
        }

        if count == 0 {
            return Err(CoreError::InvalidGridBox(format!(
                "complex {:?} contains no receptor atoms for blind grid box sizing",
                complex.summary.id
            )));
        }

        let pad2 = 2.0 * f64::from(padding_angstrom);
        let center = [
            ((min_xyz[0] + max_xyz[0]) * 0.5) as f32,
            ((min_xyz[1] + max_xyz[1]) * 0.5) as f32,
            ((min_xyz[2] + max_xyz[2]) * 0.5) as f32,
        ];
        let size = [
            (max_xyz[0] - min_xyz[0] + pad2).clamp(12.0, 200.0) as f32,
            (max_xyz[1] - min_xyz[1] + pad2).clamp(12.0, 200.0) as f32,
            (max_xyz[2] - min_xyz[2] + pad2).clamp(12.0, 200.0) as f32,
        ];

        Ok(GridBox {
            center,
            size,
            padding_angstrom,
        })
    }

    /// Analyzes non-covalent interactions between receptor and crystal or custom centered ligand coordinates.
    pub fn analyze_interactions(
        &self,
        id: &str,
        centered_ligand_coords: Option<&[f32]>,
    ) -> Result<Vec<InteractionRow>, CoreError> {
        self.analyze_ligand_interactions(id, None, centered_ligand_coords)
    }

    /// Analyzes non-covalent interactions using either the bound crystal ligand or an uploaded library `ligand_id`.
    pub fn analyze_ligand_interactions(
        &self,
        id: &str,
        ligand_id: Option<&str>,
        centered_ligand_coords: Option<&[f32]>,
    ) -> Result<Vec<InteractionRow>, CoreError> {
        let bundle = self.load_receptor_bundle(id)?;
        let mut complex = bundle.complex;
        let metals = formats::aux_metals_to_parsed_atoms(&bundle.aux);

        if let Some(lid) = ligand_id.map(str::trim).filter(|s| !s.is_empty()) {
            let stored = {
                let reg = self.registry.read().map_err(|_| {
                    CoreError::LigandNotFound(format!("session registry lock poisoned ({lid})"))
                })?;
                reg.get_ligand(lid)
                    .cloned()
                    .ok_or_else(|| CoreError::LigandNotFound(lid.to_string()))?
            };
            complex.ligand_atoms = stored.parsed.atoms;
            for atom in &mut complex.ligand_atoms {
                atom.x = (f64::from(atom.x) - complex.centroid[0]) as f32;
                atom.y = (f64::from(atom.y) - complex.centroid[1]) as f32;
                atom.z = (f64::from(atom.z) - complex.centroid[2]) as f32;
            }
        }

        if complex.ligand_atoms.is_empty() {
            return Err(CoreError::NoLigandAtoms(complex.summary.id));
        }

        let expected = complex.ligand_atoms.len() * 3;
        if let Some(coords) = centered_ligand_coords {
            if coords.len() != expected || !coords.iter().all(|v| v.is_finite()) {
                return Err(CoreError::InvalidLigandCoords {
                    id: complex.summary.id,
                    atoms: complex.ligand_atoms.len(),
                    expected,
                    actual: coords.len(),
                });
            }
        }

        Ok(analyze_interactions_on_parsed(
            &complex,
            &metals,
            centered_ligand_coords,
        ))
    }

    fn allocate_run_id(&self) -> u32 {
        loop {
            let seq = self.run_counter.fetch_add(1, Ordering::SeqCst);
            let id = ((seq % u64::from(i32::MAX as u32)) as u32).max(1);
            if id != 0 {
                return id;
            }
        }
    }

    pub(crate) fn store_docking_run(&self, spec: DockingJobSpec, mut result: DockingJobResult) -> DockingJobResult {
        let run_id = self.allocate_run_id();
        result.run_id = run_id;
        self.set_cached_grid_box(&result.complex_id, &result.grid_box);
        let run_manifest = project::manifest::build_run_manifest(self, run_id, &spec, &result);
        let entry = StoredDockingRun {
            run_id,
            spec,
            result: result.clone(),
            created_at_ms: current_epoch_ms(),
            run_manifest,
        };
        if let Ok(mut guard) = self.runs.write() {
            guard.insert(run_id, entry);
            while guard.len() > MAX_STORED_DOCKING_RUNS {
                if let Some(&oldest) = guard.keys().next() {
                    guard.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        result
    }

    /// Executes docking via the external `kite` (`KITE Apex`) or bundled AutoDock Vina CLI binary
    /// and retains the result in the shared `RunStore`.
    pub fn run_docking_job(&self, spec: DockingJobSpec) -> Result<DockingJobResult, CoreError> {
        self.run_docking_job_with_progress(spec, |_| {})
    }

    /// Executes docking while streaming live stage & percent updates and retaining the run in `RunStore`.
    pub fn run_docking_job_with_progress<F>(
        &self,
        spec: DockingJobSpec,
        on_progress: F,
    ) -> Result<DockingJobResult, CoreError>
    where
        F: FnMut(DockingProgressEvent),
    {
        let raw = apex::run_docking_job_with_progress_impl(self, spec.clone(), on_progress)?;
        Ok(self.store_docking_run(spec, raw))
    }

    /// Updates a stored docking run result in place after post-hoc Boltz-2 GPU rescoring.
    pub(crate) fn replace_docking_run_result(&self, run_id: u32, updated: DockingJobResult) {
        let updated_manifest = self.runs.read().ok().and_then(|g| {
            g.get(&run_id)
                .map(|entry| project::manifest::build_run_manifest(self, run_id, &entry.spec, &updated))
        });
        if let Ok(mut guard) = self.runs.write() {
            if let Some(entry) = guard.get_mut(&run_id) {
                entry.result = updated;
                if let Some(m) = updated_manifest {
                    entry.run_manifest = m;
                }
            }
        }
    }

    /// Retrieves a stored single-docking execution by `run_id`.
    pub fn get_docking_run(&self, run_id: u32) -> Option<StoredDockingRun> {
        self.runs
            .read()
            .ok()
            .and_then(|g| g.get(&run_id).cloned())
    }

    /// Returns metadata for all stored single-docking executions ordered newest-last.
    pub fn list_docking_runs(&self) -> Vec<StoredDockingRun> {
        self.runs
            .read()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Stores the active canonical docking [`GridBox`] for a complex.
    pub fn set_cached_grid_box(&self, complex_id: &str, gbox: &GridBox) {
        if let Ok(mut guard) = self.active_boxes.write() {
            guard.insert(complex_id.trim().to_ascii_uppercase(), gbox.clone());
        }
    }

    /// Retrieves the cached docking [`GridBox`] for a complex, if set.
    pub fn get_cached_grid_box(&self, complex_id: &str) -> Option<GridBox> {
        self.active_boxes
            .read()
            .ok()
            .and_then(|g| g.get(&complex_id.trim().to_ascii_uppercase()).cloned())
    }

    /// Analyzes 3D contacts for either a crystal ligand or a specific stored `(run_id, pose_id)`.
    pub fn analyze_stored_pose_interactions(
        &self,
        complex_id: &str,
        run_id: Option<u32>,
        pose_id: Option<u32>,
    ) -> Result<Vec<InteractionRow>, CoreError> {
        if let Some(rid) = run_id {
            let stored = self.get_docking_run(rid).ok_or_else(|| {
                CoreError::InvalidDockingConfig {
                    field: "run_id".to_string(),
                    reason: format!("docking run {rid} not found in RunStore"),
                }
            })?;
            let pose = match pose_id {
                Some(pid) => stored
                    .result
                    .poses
                    .iter()
                    .find(|p| p.pose_id == pid)
                    .ok_or_else(|| CoreError::InvalidDockingConfig {
                        field: "pose_id".to_string(),
                        reason: format!("pose {pid} not found in run {rid}"),
                    })?,
                None => stored.result.poses.first().ok_or_else(|| {
                    CoreError::NoLigandAtoms(stored.result.complex_id.clone())
                })?,
            };
            return self.analyze_ligand_interactions(
                &stored.result.complex_id,
                stored.result.ligand_id.as_deref(),
                Some(&pose.coords_centered),
            );
        }
        self.analyze_interactions(complex_id, None)
    }

    /// Generates a 2D pocket interaction diagram report for either a crystal ligand or stored `(run_id, pose_id)`.
    pub fn interaction_diagram_2d_for_run_pose(
        &self,
        complex_id: &str,
        run_id: Option<u32>,
        pose_id: Option<u32>,
    ) -> Result<InteractionDiagram2dReport, CoreError> {
        if let Some(rid) = run_id {
            let stored = self.get_docking_run(rid).ok_or_else(|| {
                CoreError::InvalidDockingConfig {
                    field: "run_id".to_string(),
                    reason: format!("docking run {rid} not found in RunStore"),
                }
            })?;
            let pose = match pose_id {
                Some(pid) => stored
                    .result
                    .poses
                    .iter()
                    .find(|p| p.pose_id == pid)
                    .ok_or_else(|| CoreError::InvalidDockingConfig {
                        field: "pose_id".to_string(),
                        reason: format!("pose {pid} not found in run {rid}"),
                    })?,
                None => stored.result.poses.first().ok_or_else(|| {
                    CoreError::NoLigandAtoms(stored.result.complex_id.clone())
                })?,
            };
            return self.generate_interaction_diagram_2d(
                &stored.result.complex_id,
                stored.result.ligand_id.as_deref(),
                Some(&pose.coords_centered),
            );
        }
        self.generate_interaction_diagram_2d(complex_id, None, None)
    }

    /// Appends a provenance event to the unified `recipe.kite.jsonl` ledger.
    pub fn append_provenance(
        &self,
        actor: ProvenanceActor,
        action: impl Into<String>,
        params: serde_json::Value,
        input_sha256: Option<String>,
        output_sha256: Option<String>,
        verification: Option<serde_json::Value>,
    ) -> ProvenanceEntry {
        let seq = self.prov_counter.fetch_add(1, Ordering::SeqCst);
        let entry = ProvenanceEntry {
            seq,
            timestamp_ms: current_epoch_ms(),
            actor,
            action: action.into(),
            params,
            input_sha256,
            output_sha256,
            verification,
        };
        if let Ok(mut guard) = self.provenance.write() {
            guard.push(entry.clone());
            if guard.len() > MAX_PROVENANCE_ENTRIES {
                let excess = guard.len() - MAX_PROVENANCE_ENTRIES;
                guard.drain(0..excess);
            }
        }
        entry
    }

    /// Returns a snapshot of recorded provenance entries.
    pub fn list_provenance(&self) -> Vec<ProvenanceEntry> {
        self.provenance
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Serializes recorded provenance entries into newline-delimited JSON (`recipe.kite.jsonl`).
    pub fn export_provenance_jsonl(&self) -> String {
        let entries = self.list_provenance();
        let mut out = String::new();
        for entry in entries {
            if let Ok(line) = serde_json::to_string(&entry) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        out
    }

    /// Runs `kite doctor --json` hardware and CNN smoke diagnostics.
    pub fn run_apex_doctor(&self, req: ApexDoctorRequest) -> Result<ApexDoctorReport, CoreError> {
        apex::external::run_apex_doctor_impl(req)
    }

    /// Runs `kite calibrate` and stores the validated local recommendation.
    pub fn run_apex_calibrate(
        &self,
        req: ApexCalibrateRequest,
    ) -> Result<ApexCalibrationReport, CoreError> {
        apex::external::run_apex_calibrate_impl(self, req)
    }

    /// Runs `kite score` or `kite score-reference` without re-docking.
    pub fn run_apex_score(&self, req: ApexScoreRequest) -> Result<ApexScoreReport, CoreError> {
        apex::external::run_apex_score_impl(self, req)
    }

    /// Runs `kite type-raw` to inspect 28-channel CNN voxel typing for receptor and ligand poses.
    pub fn run_apex_type_raw(
        &self,
        req: ApexTypeRawRequest,
    ) -> Result<ApexTypeRawReport, CoreError> {
        apex::external::run_apex_type_raw_impl(self, req)
    }

    /// Runs `kite verify-scores` parity comparison on two score JSON payloads.
    pub fn run_apex_verify_scores(
        &self,
        req: ApexVerifyScoresRequest,
    ) -> Result<ApexVerifyScoresReport, CoreError> {
        apex::external::run_apex_verify_scores_impl(req)
    }

    /// Executes universal fixed-pose Boltz-2 GPU Affinity rescoring for any stored run or uploaded poses.
    pub fn run_apex_rescore(
        &self,
        req: kite_proto::ApexRescoreRequest,
    ) -> Result<kite_proto::ApexRescoreReport, CoreError> {
        apex::commands::rescore::run_apex_rescore_with_cancel(self, req, None)
    }

    /// Executes universal fixed-pose Boltz-2 GPU Affinity rescoring with external cancellation support.
    pub fn run_apex_rescore_cancellable(
        &self,
        req: kite_proto::ApexRescoreRequest,
        cancel_flag: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<kite_proto::ApexRescoreReport, CoreError> {
        apex::commands::rescore::run_apex_rescore_with_cancel(self, req, cancel_flag)
    }

    /// Executes universal fixed-pose Boltz-2 GPU Affinity rescoring with live stage progress callbacks.
    pub fn run_apex_rescore_with_progress<F>(
        &self,
        req: kite_proto::ApexRescoreRequest,
        on_progress: F,
    ) -> Result<kite_proto::ApexRescoreReport, CoreError>
    where
        F: FnMut(DockingProgressEvent),
    {
        apex::commands::rescore::run_apex_rescore_with_progress(self, req, None, on_progress)
    }

    /// Runs warm single-GPU universal multi-format fixed-pose rescoring (`score-batch` / `rescore`).
    pub fn run_universal_score_batch(
        &self,
        req: kite_proto::UniversalScoreBatchRequest,
    ) -> Result<kite_proto::UniversalScoreBatchReport, CoreError> {
        apex::commands::score_batch::run_universal_score_batch_impl(self, req)
    }

    /// Runs warm single-GPU universal multi-format fixed-pose rescoring with live progress callbacks.
    pub fn run_universal_score_batch_with_progress<F>(
        &self,
        req: kite_proto::UniversalScoreBatchRequest,
        on_progress: F,
    ) -> Result<kite_proto::UniversalScoreBatchReport, CoreError>
    where
        F: FnMut(DockingProgressEvent),
    {
        apex::commands::score_batch::run_universal_score_batch_with_progress(self, req, on_progress)
    }

    /// Executes an external docking CLI (`vina`, `qvina2`, `smina`, `gnina`, `kite`, template)
    /// followed immediately by Boltz-2 GPU Affinity rescoring (`kite-affinity run-docker`).
    pub fn run_external_docker_affinity(
        &self,
        req: kite_proto::RunExternalDockerAffinityRequest,
    ) -> Result<kite_proto::RunExternalDockerAffinityReport, CoreError> {
        apex::commands::docker_bridge::run_external_docker_affinity_impl(self, req)
    }

    /// Runs `run-docker` + Boltz-2 GPU Affinity rescoring with live progress callbacks.
    pub fn run_external_docker_affinity_with_progress<F>(
        &self,
        req: kite_proto::RunExternalDockerAffinityRequest,
        on_progress: F,
    ) -> Result<kite_proto::RunExternalDockerAffinityReport, CoreError>
    where
        F: FnMut(DockingProgressEvent),
    {
        apex::commands::docker_bridge::run_external_docker_affinity_with_progress(
            self,
            req,
            on_progress,
        )
    }

    /// Runs standalone `kite2` RePaint AtomDiffusion pose generation (`kite-apex-plus-aff apex-support`).
    pub fn run_apex_support(
        &self,
        req: kite_proto::ApexSupportRequest,
    ) -> Result<kite_proto::ApexSupportReport, CoreError> {
        apex::commands::apex_support::run_apex_support_impl(self, req)
    }

    /// Runs standalone `kite2` RePaint AtomDiffusion pose generation with live progress callbacks.
    pub fn run_apex_support_with_progress<F>(
        &self,
        req: kite_proto::ApexSupportRequest,
        on_progress: F,
    ) -> Result<kite_proto::ApexSupportReport, CoreError>
    where
        F: FnMut(DockingProgressEvent),
    {
        apex::commands::apex_support::run_apex_support_with_progress(self, req, on_progress)
    }

    /// Evaluates deterministic correlation, error, ROC-AUC, and enrichment metrics against experimental pK.
    pub fn evaluate_affinity_benchmark(
        &self,
        req: kite_proto::AffinityValidationRequest,
    ) -> Result<kite_proto::AffinityValidationReport, CoreError> {
        apex::affinity_stats::evaluate_affinity_benchmark_impl(self, req)
    }

    /// Runs deterministic Comparative Pose & Residue Interaction Fingerprint (IFP) Explorer (`kite-ifp-v2`).
    pub fn compare_poses(
        &self,
        req: kite_proto::PoseComparisonRequest,
    ) -> Result<kite_proto::PoseComparisonReport, CoreError> {
        compare::compare_poses_impl(self, req)
    }

    /// Retrieves formatted citations via `kite cite`.
    pub fn get_apex_citations(
        &self,
        req: ApexCiteRequest,
    ) -> Result<ApexCiteResponse, CoreError> {
        apex::external::get_apex_citations_impl(req)
    }

    /// Retrieves open-source third-party notices via `kite licenses`.
    pub fn get_apex_licenses(
        &self,
        req: ApexLicensesRequest,
    ) -> Result<ApexLicensesResponse, CoreError> {
        apex::external::get_apex_licenses_impl(req)
    }

    /// Parses and registers a user-uploaded `.pdb` or `.cif` receptor in the active session.
    pub fn register_receptor(
        &self,
        req: UploadReceptorRequest,
    ) -> Result<UploadedReceptorResponse, CoreError> {
        let format = formats::detect_receptor_format(&req.filename, &req.content, req.format)?;
        let stem = Path::new(&req.filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("UPLOADED");
        let desired_raw = req
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(stem);
        let desired = formats::sanitize_identifier(desired_raw, "RECEPTOR", 48).to_ascii_uppercase();
        validate_complex_id(&desired)?;

        let reserved_fixtures: BTreeSet<String> = self
            .list_fixture_complexes()
            .into_iter()
            .map(|c| c.id.to_ascii_uppercase())
            .collect();

        let allocated_id = {
            let reg = self.registry.read().map_err(|_| CoreError::Parse {
                id: desired.clone(),
                reason: "session registry lock poisoned".to_string(),
            })?;
            reg.allocate_unique_receptor_id(&desired, &reserved_fixtures)
        };

        let fnv1a_hex = formats::fnv1a_hex_bytes(req.content.as_bytes());
        let (complex, aux) = formats::parse_receptor_text(&allocated_id, &req.content, format, fnv1a_hex)?;
        let prep_report =
            apex::prep::inspect_receptor_prep_with_aux(&complex, &aux, &PrepConfig::default())?;
        let summary = complex.summary.clone();

        let mut reg = self.registry.write().map_err(|_| CoreError::Parse {
            id: allocated_id.clone(),
            reason: "session registry lock poisoned".to_string(),
        })?;
        reg.insert_receptor(registry::StoredReceptor {
            summary: summary.clone(),
            complex,
            aux,
            format,
            raw_text: req.content,
            is_user_uploaded: true,
        });

        Ok(UploadedReceptorResponse {
            summary,
            format,
            is_user_uploaded: true,
            prep_report,
        })
    }

    /// Parses and appends one or more ligands (`.sdf`/`.mol2`) to the session screening library.
    pub fn register_ligands(
        &self,
        req: UploadLigandsRequest,
    ) -> Result<UploadLigandsResponse, CoreError> {
        let format = formats::detect_ligand_format(&req.filename, &req.content, req.format)?;
        let source_file = Path::new(&req.filename)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("library")
            .to_string();
        let (parsed, skipped) = formats::parse_ligands_text(&source_file, &req.content, format)?;
        let mut reg = self.registry.write().map_err(|_| CoreError::Parse {
            id: source_file.clone(),
            reason: "session registry lock poisoned".to_string(),
        })?;
        Ok(reg.register_ligands(&source_file, parsed, skipped))
    }

    /// Lists all ligands currently registered in the session screening library.
    pub fn list_ligands(&self) -> Vec<LigandLibraryItem> {
        self.registry
            .read()
            .map(|r| r.list_ligands())
            .unwrap_or_default()
    }

    /// Removes a single ligand by ID from the session library.
    pub fn remove_ligand(&self, ligand_id: &str) -> Result<bool, CoreError> {
        let mut reg = self
            .registry
            .write()
            .map_err(|_| CoreError::LigandNotFound(ligand_id.to_string()))?;
        Ok(reg.remove_ligand(ligand_id))
    }

    /// Clears all ligands from the session library and returns the count removed.
    pub fn clear_ligands(&self) -> usize {
        self.registry
            .write()
            .map(|mut r| r.clear_ligands())
            .unwrap_or(0)
    }

    /// Executes a PyRx-style batch virtual screening queue across the specified ligands.
    pub fn run_batch_docking<F>(
        &self,
        spec: BatchDockingSpec,
        on_progress: F,
    ) -> Result<BatchDockingReport, CoreError>
    where
        F: FnMut(BatchProgressEvent) + Send,
    {
        apex::batch::run_batch_docking_impl(self, spec, on_progress)
    }

    /// Runs Stage B warm-GPU Boltz-2 Affinity rescoring over the Top-N hits of a completed batch run.
    pub fn run_batch_rescore_top<F>(
        &self,
        req: kite_proto::BatchRescoreTopRequest,
        on_progress: F,
    ) -> Result<BatchDockingReport, CoreError>
    where
        F: FnMut(BatchProgressEvent) + Send,
    {
        apex::batch::run_batch_rescore_top_impl(self, req, on_progress)
    }

    /// Signals cancellation for a running batch job (or all active batches if `batch_id` is `None`).
    pub fn cancel_batch_docking(&self, batch_id: Option<&str>) -> bool {
        self.batch_state.request_cancel(batch_id)
    }

    /// Retrieves a completed or cancelled batch docking report by `batch_id`.
    pub fn get_batch_report(&self, batch_id: &str) -> Result<BatchDockingReport, CoreError> {
        self.batch_state
            .get_report(batch_id)
            .ok_or_else(|| CoreError::BatchNotFound(batch_id.to_string()))
    }

    /// Exports a stored batch docking report as `(filename, mime_type, raw_bytes)`.
    pub fn export_batch_results(
        &self,
        batch_id: &str,
        format: BatchExportFormat,
    ) -> Result<(String, String, Vec<u8>), CoreError> {
        let report = self.get_batch_report(batch_id)?;
        export::export_batch_report(&report, format)
    }

    /// Deterministically resolves a multi-protein campaign specification into a preflight dry-run
    /// and execution plan (shared identically between UI dry-run preview and execution).
    pub fn resolve_campaign(
        &self,
        spec: &MultiProteinBatchSpec,
    ) -> Result<ResolvedMatrixPlan, CoreError> {
        campaign::resolve_campaign_impl(self, spec)
    }

    /// Executes multi-protein (`M × N`) selectivity matrix docking where each target receptor is
    /// docked inside its own binding pocket (`custom`, crystal `auto`, or `blind`).
    pub fn run_multi_protein_batch_docking<F>(
        &self,
        spec: MultiProteinBatchSpec,
        on_progress: F,
    ) -> Result<MultiProteinBatchReport, CoreError>
    where
        F: FnMut(MultiProteinBatchProgressEvent) + Send,
    {
        apex::batch::run_multi_protein_batch_docking_impl(self, spec, on_progress)
    }

    /// Retrieves a stored multi-protein matrix report by `matrix_id`.
    pub fn get_multi_protein_report(
        &self,
        matrix_id: &str,
    ) -> Result<MultiProteinBatchReport, CoreError> {
        self.batch_state
            .get_matrix_report(matrix_id)
            .ok_or_else(|| CoreError::BatchNotFound(matrix_id.to_string()))
    }

    /// Exports a stored multi-protein matrix report as `(filename, mime_type, raw_bytes)`.
    pub fn export_multi_protein_results(
        &self,
        matrix_id: &str,
        format: BatchExportFormat,
    ) -> Result<(String, String, Vec<u8>), CoreError> {
        let report = self.get_multi_protein_report(matrix_id)?;
        export::export_multi_protein_report(&report, format)
    }

    /// Writes a full multi-protein campaign output folder (Top-1 PDBs, SDFs, tables, interactions, scripts, manifest).
    pub fn export_multi_protein_bundle(
        &self,
        req: &kite_proto::CampaignBundleExportRequest,
    ) -> Result<kite_proto::CampaignBundleExportReport, CoreError> {
        bundle::export_multi_protein_bundle_impl(self, req)
    }

    /// Writes one validated frontend-rendered artifact (2D SVG/PNG, 3D PNG, GLB, HTML report) into a campaign bundle.
    pub fn write_bundle_visual_artifact(
        &self,
        req: &kite_proto::CampaignBundleArtifactWriteRequest,
    ) -> Result<kite_proto::CampaignBundleFileEntry, CoreError> {
        bundle::write_bundle_visual_artifact_impl(req)
    }

    /// Extracts polymer chain sequence, secondary structure, 5 A pocket flags, and selectable crystal atoms.
    pub fn get_complex_sequence(
        &self,
        id: &str,
        ligand_id: Option<&str>,
        centered_ligand_coords: Option<&[f32]>,
    ) -> Result<ComplexSequenceReport, CoreError> {
        analysis::extract_complex_sequence(self, id, ligand_id, centered_ligand_coords)
    }

    /// Computes a deterministic Euclidean distance (A) or vertex angle (deg) from resolved crystal atoms.
    pub fn measure_geometry(
        &self,
        req: MeasureGeometryRequest,
    ) -> Result<MeasurementResult, CoreError> {
        analysis::measure_geometry(self, req)
    }

    /// Superposes `req.mobile_id` onto `req.reference_id` using Horn/Kabsch rigid alignment.
    pub fn superpose_complexes(
        &self,
        req: &SuperposeRequest,
    ) -> Result<SuperposeResult, CoreError> {
        superpose::superpose_complexes(self, req)
    }

    /// Generates a deterministic 2D protein-ligand interaction diagram payload for Tab 2 visualization.
    pub fn generate_interaction_diagram_2d(
        &self,
        id: &str,
        ligand_id: Option<&str>,
        centered_ligand_coords: Option<&[f32]>,
    ) -> Result<InteractionDiagram2dReport, CoreError> {
        diagram2d::generate_interaction_diagram_2d(self, id, ligand_id, centered_ligand_coords)
    }

    /// Serializes a deterministic 2D interaction diagram payload as JSON (used by CLI diagnostics).
    pub fn interaction_diagram_2d_json(&self, id: &str) -> Result<String, CoreError> {
        let report = self.generate_interaction_diagram_2d(id, None, None)?;
        Ok(serde_json::to_string_pretty(&report)?)
    }

    /// Computes an exact pure-Rust molecular surface (`SES` / `SAS` / `vdW`) + Shrake-Rupley SASA
    /// and returns a 32-byte-framed binary `MeshChunk` packet alongside metrics.
    pub fn compute_molecular_surface(
        &self,
        req: &MolecularSurfaceRequest,
        request_id: u64,
    ) -> Result<(Vec<u8>, SurfaceSasaMetrics), CoreError> {
        surface::compute_molecular_surface_for_core(self, req, request_id)
    }

    fn next_md_session_id(&self, hint: &str) -> String {
        let seq = self.md_counter.fetch_add(1, Ordering::SeqCst);
        let stem = Path::new(hint)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("traj");
        let slug = formats::sanitize_identifier(stem, "traj", 24).to_ascii_lowercase();
        format!("md_{slug}_{seq}")
    }

    fn get_md_session(&self, session_id: &str) -> Result<Arc<MdSession>, CoreError> {
        let key = session_id.trim();
        let guard = self
            .md_sessions
            .read()
            .map_err(|_| CoreError::InvalidMdInput("MD session map lock poisoned".into()))?;
        guard
            .get(key)
            .cloned()
            .ok_or_else(|| CoreError::MdSessionNotFound(key.to_string()))
    }

    /// Opens a disk-backed streaming MD topology + trajectory session.
    pub fn open_md_session(&self, req: MdOpenRequest) -> Result<MdSessionSummary, CoreError> {
        let top_raw = req.topology_path.trim();
        if top_raw.is_empty() {
            return Err(CoreError::InvalidMdInput(
                "topology_path must not be empty".to_string(),
            ));
        }
        let top_path = Path::new(top_raw);
        let traj_path_opt = req
            .trajectory_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let session_id = self.next_md_session_id(top_raw);
        let session = Arc::new(
            MdSession::open_files(
                session_id.clone(),
                top_path,
                traj_path_opt.as_deref(),
                req.strip_solvent,
                req.ligand_res.as_deref(),
            )
            .map_err(map_md_error)?,
        );
        let summary = session.summary();
        let mut guard = self
            .md_sessions
            .write()
            .map_err(|_| CoreError::InvalidMdInput("MD session map lock poisoned".into()))?;
        guard.insert(session_id, session);
        Ok(summary)
    }

    /// Opens an in-memory MD session from uploaded topology text + optional base64 trajectory bytes.
    pub fn upload_md_session(&self, req: MdUploadRequest) -> Result<MdSessionSummary, CoreError> {
        if req.topology_content.trim().is_empty() {
            return Err(CoreError::InvalidMdInput(
                "uploaded MD topology content is empty".to_string(),
            ));
        }
        let traj_bytes = match req
            .trajectory_base64
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(b64) => Some(decode_base64_standard(b64)?),
            None => None,
        };
        let session_id = self.next_md_session_id(&req.topology_filename);
        let session = Arc::new(
            MdSession::open_memory(
                session_id.clone(),
                &req.topology_filename,
                &req.topology_content,
                req.trajectory_filename.as_deref(),
                traj_bytes,
                req.strip_solvent,
                req.ligand_res.as_deref(),
            )
            .map_err(map_md_error)?,
        );
        let summary = session.summary();
        let mut guard = self
            .md_sessions
            .write()
            .map_err(|_| CoreError::InvalidMdInput("MD session map lock poisoned".into()))?;
        guard.insert(session_id, session);
        Ok(summary)
    }

    /// Lists active MD sessions in deterministic order.
    pub fn list_md_sessions(&self) -> Vec<MdSessionSummary> {
        self.md_sessions
            .read()
            .map(|g| g.values().map(|s| s.summary()).collect())
            .unwrap_or_default()
    }

    /// Closes and releases an active MD session.
    pub fn close_md_session(&self, session_id: &str) -> Result<bool, CoreError> {
        let key = session_id.trim();
        let mut guard = self
            .md_sessions
            .write()
            .map_err(|_| CoreError::InvalidMdInput("MD session map lock poisoned".into()))?;
        Ok(guard.remove(key).is_some())
    }

    /// Returns canonical solute PDB records matching streamed MD coordinate indices.
    pub fn get_md_topology_pdb(&self, session_id: &str) -> Result<String, CoreError> {
        let session = self.get_md_session(session_id)?;
        session.topology_pdb().map_err(map_md_error)
    }

    /// Reads one MD frame and returns a binary [`FrameKind::TrajectoryFrame`] packet.
    pub fn read_md_frame(
        &self,
        session_id: &str,
        frame_index: usize,
        align_mode: MdAlignMode,
        request_id: u64,
    ) -> Result<Vec<u8>, CoreError> {
        self.read_md_frame_smoothed(session_id, frame_index, align_mode, 0, request_id)
    }

    /// Reads one MD frame optionally smoothed over `[i - w ..= i + w]` and returns a binary [`FrameKind::TrajectoryFrame`] packet.
    pub fn read_md_frame_smoothed(
        &self,
        session_id: &str,
        frame_index: usize,
        align_mode: MdAlignMode,
        smooth_window: usize,
        request_id: u64,
    ) -> Result<Vec<u8>, CoreError> {
        let session = self.get_md_session(session_id)?;
        session
            .read_frame_packet_smoothed(frame_index, align_mode, smooth_window, request_id)
            .map_err(map_md_error)
    }

    /// Computes RMSD, RMSF, Rg, Shrake-Rupley SASA, H-bond occupancy, and metal coordination metrics.
    pub fn analyze_md_trajectory(&self, req: MdAnalyzeRequest) -> Result<MdAnalysisReport, CoreError> {
        let session = self.get_md_session(&req.session_id)?;
        session.analyze(&req).map_err(map_md_error)
    }

    /// Exports cached (or freshly computed) MD analysis tables as `(filename, mime, csv_bytes)`.
    pub fn export_md_csv(
        &self,
        session_id: &str,
        kind: MdExportKind,
    ) -> Result<(String, String, Vec<u8>), CoreError> {
        let session = self.get_md_session(session_id)?;
        let report = match session.last_report() {
            Some(r) => r,
            None => session
                .analyze(&MdAnalyzeRequest {
                    session_id: session.session_id.clone(),
                    ..Default::default()
                })
                .map_err(map_md_error)?,
        };
        Ok(export_md_csv(&report, kind))
    }

    /// Snapshots an MD frame as a canonical receptor complex registered in the main KITE session.
    pub fn snapshot_md_frame_to_complex(
        &self,
        session_id: &str,
        frame_index: usize,
        align_mode: MdAlignMode,
    ) -> Result<ComplexSummary, CoreError> {
        let session = self.get_md_session(session_id)?;
        let pdb_text = session
            .snapshot_pdb(frame_index, align_mode)
            .map_err(map_md_error)?;
        let raw_id = format!("{}_f{}", session.session_id, frame_index);
        let uploaded = self.register_receptor(UploadReceptorRequest {
            filename: format!("{raw_id}.pdb"),
            content: pdb_text,
            id: Some(raw_id),
            format: Some(ReceptorFormat::Pdb),
        })?;
        Ok(uploaded.summary)
    }

    fn resolve_pdb_path(&self, id: &str) -> Result<PathBuf, CoreError> {
        let direct = self.fixtures_dir.join(format!("{id}.pdb"));
        if direct.is_file() {
            return Ok(direct);
        }

        let target_upper = id.to_ascii_uppercase();
        if let Ok(entries) = fs::read_dir(&self.fixtures_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() {
                    let is_pdb = path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("pdb"));
                    let matches_stem = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case(&target_upper));
                    if is_pdb && matches_stem {
                        return Ok(path);
                    }
                }
            }
        }

        Err(CoreError::ComplexNotFound {
            id: id.to_string(),
            dir: self.fixtures_dir.display().to_string(),
        })
    }
}

fn validate_complex_id(id: &str) -> Result<(), CoreError> {
    if id.is_empty()
        || id.len() > 64
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(CoreError::InvalidComplexId(id.to_string()));
    }
    Ok(())
}

fn known_complex_metadata(id: &str) -> Option<(&'static str, &'static str)> {
    match id {
        "2HYY" => Some(("STI", "Human ABL1 Kinase + Imatinib (2HYY)")),
        "3HTB" => Some(("JZ4", "T4 Lysozyme L99A + 2-Propylphenol (3HTB)")),
        "4DFR" => Some(("MTX", "E. coli DHFR + Methotrexate (4DFR)")),
        _ => None,
    }
}

fn is_solvent_or_buffer_res(res_name: &str) -> bool {
    matches!(
        res_name,
        "HOH"
            | "DOD"
            | "WAT"
            | "SO4"
            | "PO4"
            | "BME"
            | "GOL"
            | "EDO"
            | "PEG"
            | "PG4"
            | "PGE"
            | "1PE"
            | "BOG"
            | "BGC"
            | "LMT"
            | "DMU"
            | "EPE"
            | "ACT"
            | "CIT"
            | "FMT"
            | "IMD"
            | "UNX"
            | "HED"
            | "CL"
            | "NA"
            | "MG"
            | "ZN"
            | "CA"
            | "FE"
            | "K"
            | "BR"
            | "IOD"
            | "DMS"
            | "MPD"
            | "TRS"
            | "MES"
            | "ACE"
            | "NH2"
    )
}

pub(crate) type PrimaryLigandCandidate<'a> = (u16, &'a str, i32, char, &'a str, &'a str, f64, f64, f64);
type LigandInstanceKey = (u16, String, i32, char, String);

pub(crate) fn pick_primary_ligand_instance(
    protein_coords_by_model: &[(u16, f64, f64, f64)],
    candidates: &[PrimaryLigandCandidate<'_>],
    preferred_res: Option<&str>,
) -> Option<LigandInstanceKey> {
    let primary_model = protein_coords_by_model
        .first()
        .map(|p| p.0)
        .or_else(|| candidates.iter().map(|c| c.0).min())
        .unwrap_or(1);

    let mut groups: BTreeMap<LigandInstanceKey, Vec<[f64; 3]>> = BTreeMap::new();
    for &(model, chain, res_seq, ins_code, res_name, elem, x, y, z) in candidates {
        if model != primary_model || elem == "H" || elem == "D" {
            continue;
        }
        if is_solvent_or_buffer_res(res_name) || detect_cofactor_symbol(res_name, elem).is_some() {
            continue;
        }
        if let Some(pref) = preferred_res {
            if res_name != pref {
                continue;
            }
        }
        groups
            .entry((model, chain.to_string(), res_seq, ins_code, res_name.to_string()))
            .or_default()
            .push([x, y, z]);
    }
    if groups.is_empty() && preferred_res.is_some() {
        return pick_primary_ligand_instance(protein_coords_by_model, candidates, None);
    }

    let mut best_key: Option<(u16, String, i32, char, String)> = None;
    let mut best_score: Option<(bool, usize, usize)> = None;

    for (key, pts) in groups {
        let count = pts.len();
        let min_x = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min) - 4.5;
        let max_x = pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max) + 4.5;
        let min_y = pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min) - 4.5;
        let max_y = pts.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max) + 4.5;
        let min_z = pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min) - 4.5;
        let max_z = pts.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max) + 4.5;

        let mut contacts = 0usize;
        for &(pm, px, py, pz) in protein_coords_by_model {
            if pm != primary_model || px < min_x || px > max_x || py < min_y || py > max_y || pz < min_z || pz > max_z {
                continue;
            }
            if pts.iter().any(|p| {
                let dx = p[0] - px;
                let dy = p[1] - py;
                let dz = p[2] - pz;
                dx * dx + dy * dy + dz * dz <= 20.25
            }) {
                contacts += 1;
            }
        }

        let score = (count >= 5, count, contacts);
        let better = match (&best_score, &best_key) {
            (None, _) => true,
            (Some(bs), Some(bk)) => score > *bs || (score == *bs && key < *bk),
            _ => true,
        };
        if better {
            best_score = Some(score);
            best_key = Some(key);
        }
    }

    best_key
}

fn slice_ascii(bytes: &[u8], start: usize, end: usize) -> &str {
    if start >= bytes.len() {
        return "";
    }
    let clamped_end = end.min(bytes.len());
    std::str::from_utf8(&bytes[start..clamped_end]).unwrap_or("")
}

fn byte_char_or_space(bytes: &[u8], idx: usize) -> char {
    bytes
        .get(idx)
        .copied()
        .filter(|b| b.is_ascii())
        .map(char::from)
        .unwrap_or(' ')
}

fn infer_element(raw_elem: &str, atom_name: &str) -> String {
    let trimmed = raw_elem.trim();
    if !trimmed.is_empty() {
        return trimmed.to_ascii_uppercase();
    }
    for ch in atom_name.chars() {
        if ch.is_ascii_alphabetic() {
            return ch.to_ascii_uppercase().to_string();
        }
    }
    "C".to_string()
}

/// Parses a PDB file on disk into a [`ParsedComplex`] centered on its ligand centroid.
pub fn parse_pdb_file(id: &str, path: &Path) -> Result<ParsedComplex, CoreError> {
    let raw_bytes = fs::read(path).map_err(|source| CoreError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let fnv1a_hex = format!("{:08x}", fnv1a32(&raw_bytes));
    let text = String::from_utf8_lossy(&raw_bytes);
    parse_pdb_text(id, &text, fnv1a_hex)
}

/// Parses PDB text into a [`ParsedComplex`] centered on its ligand centroid.
pub fn parse_pdb_text(id: &str, pdb_text: &str, fnv1a_hex: String) -> Result<ParsedComplex, CoreError> {
    let canonical_id = id.to_ascii_uppercase();
    let known = known_complex_metadata(&canonical_id);

    let mut current_model: u16 = 1;
    let mut title_parts: Vec<String> = Vec::new();
    let mut helices: Vec<SecondaryStructureSpan> = Vec::new();
    let mut sheets: Vec<SecondaryStructureSpan> = Vec::new();
    let mut protein_atoms: Vec<ParsedAtom> = Vec::new();
    let mut het_atoms: Vec<ParsedAtom> = Vec::new();
    let mut chain_set: BTreeSet<String> = BTreeSet::new();

    for line in pdb_text.lines() {
        let bytes = line.as_bytes();
        let rec = slice_ascii(bytes, 0, 6).trim();

        match rec {
            "TITLE" => {
                let fragment = slice_ascii(bytes, 10, 80).trim();
                if !fragment.is_empty() {
                    title_parts.push(fragment.to_string());
                }
            }
            "MODEL" => {
                if let Ok(model_num) = slice_ascii(bytes, 6, 14).trim().parse::<u16>() {
                    current_model = model_num;
                }
            }
            "HELIX" => {
                let chain_raw = slice_ascii(bytes, 19, 20).trim();
                let chain = if chain_raw.is_empty() { "A" } else { chain_raw };
                if let (Ok(start), Ok(end)) = (
                    slice_ascii(bytes, 21, 25).trim().parse::<i32>(),
                    slice_ascii(bytes, 33, 37).trim().parse::<i32>(),
                ) {
                    helices.push(SecondaryStructureSpan {
                        kind: 'H',
                        chain: chain.to_string(),
                        start,
                        end,
                    });
                }
            }
            "SHEET" => {
                let chain_raw = slice_ascii(bytes, 21, 22).trim();
                let chain = if chain_raw.is_empty() { "A" } else { chain_raw };
                if let (Ok(start), Ok(end)) = (
                    slice_ascii(bytes, 22, 26).trim().parse::<i32>(),
                    slice_ascii(bytes, 33, 37).trim().parse::<i32>(),
                ) {
                    sheets.push(SecondaryStructureSpan {
                        kind: 'E',
                        chain: chain.to_string(),
                        start,
                        end,
                    });
                }
            }
            "ATOM" | "HETATM" => {
                let alt_loc = byte_char_or_space(bytes, 16);
                if alt_loc != ' ' && alt_loc != 'A' {
                    continue;
                }

                let atom_name = slice_ascii(bytes, 12, 16).trim();
                let elem = infer_element(slice_ascii(bytes, 76, 78), atom_name);
                if elem == "H" {
                    continue;
                }

                let res_name = slice_ascii(bytes, 17, 20).trim().to_string();
                let chain_raw = slice_ascii(bytes, 21, 22).trim();
                let chain = if chain_raw.is_empty() {
                    "A".to_string()
                } else {
                    chain_raw.to_string()
                };
                let res_seq = slice_ascii(bytes, 22, 26)
                    .trim()
                    .parse::<i32>()
                    .map_err(|_| CoreError::Parse {
                        id: canonical_id.clone(),
                        reason: format!("invalid resSeq in line: {line}"),
                    })?;
                let ins_code = byte_char_or_space(bytes, 26);
                let serial = slice_ascii(bytes, 6, 11).trim().parse::<i32>().unwrap_or(0);

                let x = slice_ascii(bytes, 30, 38)
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| CoreError::Parse {
                        id: canonical_id.clone(),
                        reason: format!("invalid X coordinate in line: {line}"),
                    })?;
                let y = slice_ascii(bytes, 38, 46)
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| CoreError::Parse {
                        id: canonical_id.clone(),
                        reason: format!("invalid Y coordinate in line: {line}"),
                    })?;
                let z = slice_ascii(bytes, 46, 54)
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| CoreError::Parse {
                        id: canonical_id.clone(),
                        reason: format!("invalid Z coordinate in line: {line}"),
                    })?;

                let is_hetatm = rec == "HETATM";
                let parsed = ParsedAtom {
                    id: CanonicalAtomId {
                        model: current_model,
                        chain: chain.clone(),
                        res_seq,
                        ins_code,
                        res_name,
                        atom_name: atom_name.to_string(),
                        alt_loc,
                    },
                    serial,
                    x,
                    y,
                    z,
                    elem,
                    is_hetatm,
                };

                if is_hetatm {
                    het_atoms.push(parsed);
                } else {
                    chain_set.insert(chain);
                    protein_atoms.push(parsed);
                }
            }
            _ => {}
        }
    }

    let protein_coords: Vec<(u16, f64, f64, f64)> = protein_atoms
        .iter()
        .map(|a| (a.id.model, f64::from(a.x), f64::from(a.y), f64::from(a.z)))
        .collect();
    let het_candidates: Vec<PrimaryLigandCandidate<'_>> = het_atoms
        .iter()
        .map(|a| {
            (
                a.id.model,
                a.id.chain.as_str(),
                a.id.res_seq,
                a.id.ins_code,
                a.id.res_name.as_str(),
                a.elem.as_str(),
                f64::from(a.x),
                f64::from(a.y),
                f64::from(a.z),
            )
        })
        .collect();

    let primary_instance = pick_primary_ligand_instance(
        &protein_coords,
        &het_candidates,
        known.map(|(lig, _)| lig),
    );
    let ligand_res = primary_instance
        .as_ref()
        .map(|k| k.4.clone())
        .or_else(|| known.map(|(lig, _)| lig.to_string()))
        .unwrap_or_default();

    let mut ligand_atoms: Vec<ParsedAtom> = het_atoms
        .into_iter()
        .filter(|a| {
            primary_instance.as_ref().is_some_and(|pk| {
                a.id.model == pk.0
                    && a.id.chain == pk.1
                    && a.id.res_seq == pk.2
                    && a.id.ins_code == pk.3
                    && a.id.res_name == pk.4
            })
        })
        .collect();

    let centroid = if !ligand_atoms.is_empty() {
        let mut sum = [0.0_f64; 3];
        for atom in &ligand_atoms {
            sum[0] += f64::from(atom.x);
            sum[1] += f64::from(atom.y);
            sum[2] += f64::from(atom.z);
        }
        let n = ligand_atoms.len() as f64;
        [sum[0] / n, sum[1] / n, sum[2] / n]
    } else {
        [0.0, 0.0, 0.0]
    };

    for atom in &mut protein_atoms {
        atom.x = (f64::from(atom.x) - centroid[0]) as f32;
        atom.y = (f64::from(atom.y) - centroid[1]) as f32;
        atom.z = (f64::from(atom.z) - centroid[2]) as f32;
    }
    for atom in &mut ligand_atoms {
        atom.x = (f64::from(atom.x) - centroid[0]) as f32;
        atom.y = (f64::from(atom.y) - centroid[1]) as f32;
        atom.z = (f64::from(atom.z) - centroid[2]) as f32;
    }

    let title = if let Some((_, known_title)) = known {
        known_title.to_string()
    } else if !title_parts.is_empty() {
        format!("{} ({canonical_id})", title_parts.join(" "))
    } else {
        canonical_id.clone()
    };

    let summary = ComplexSummary {
        id: canonical_id,
        title,
        ligand_res,
        protein_atom_count: protein_atoms.len(),
        ligand_atom_count: ligand_atoms.len(),
        chain_ids: chain_set.into_iter().collect(),
        fnv1a_hex,
    };

    Ok(ParsedComplex {
        summary,
        centroid,
        protein_atoms,
        ligand_atoms,
        helices,
        sheets,
    })
}

fn is_metal_element(elem: &str) -> bool {
    matches!(elem, "ZN" | "MG" | "FE" | "CU" | "CA" | "MN")
}

fn detect_cofactor_symbol<'a>(res_name: &'a str, raw_elem: &'a str) -> Option<&'a str> {
    match res_name {
        "ZN" | "MG" | "FE" | "CU" | "CA" | "MN" | "HEM" => Some(res_name),
        "FE2" => Some("FE"),
        "CU1" => Some("CU"),
        "HEC" => Some("HEM"),
        _ if is_metal_element(raw_elem) => Some(raw_elem),
        _ => None,
    }
}

/// Inspects raw PDB text for crystallographic HOH waters and ZN/MG/FE/CU/CA/MN/HEM cofactors.
pub fn inspect_receptor_prep_text(
    id: &str,
    pdb_text: &str,
    fnv1a_hex: String,
) -> Result<ReceptorPrepReport, CoreError> {
    apex::prep::inspect_receptor_prep_with_config_text(
        id,
        pdb_text,
        fnv1a_hex,
        &PrepConfig::default(),
    )
}

fn extract_centered_metal_atoms(
    pdb_text: &str,
    ligand_res: &str,
    centroid: [f64; 3],
) -> Vec<ParsedAtom> {
    let mut current_model: u16 = 1;
    let mut metals = Vec::new();

    for line in pdb_text.lines() {
        let bytes = line.as_bytes();
        let rec = slice_ascii(bytes, 0, 6).trim();
        match rec {
            "MODEL" => {
                if let Ok(m) = slice_ascii(bytes, 6, 14).trim().parse::<u16>() {
                    current_model = m;
                }
            }
            "HETATM" => {
                let alt_loc = byte_char_or_space(bytes, 16);
                if alt_loc != ' ' && alt_loc != 'A' {
                    continue;
                }
                let res_name = slice_ascii(bytes, 17, 20).trim().to_ascii_uppercase();
                if res_name == ligand_res || matches!(res_name.as_str(), "HOH" | "WAT" | "DOD") {
                    continue;
                }
                let atom_name = slice_ascii(bytes, 12, 16).trim();
                let raw_elem = slice_ascii(bytes, 76, 78).trim().to_ascii_uppercase();
                let elem = if !raw_elem.is_empty() {
                    raw_elem
                } else if is_metal_element(&res_name) {
                    res_name.clone()
                } else if matches!(res_name.as_str(), "HEM" | "HEC")
                    && atom_name.eq_ignore_ascii_case("FE")
                {
                    "FE".to_string()
                } else {
                    continue;
                };

                if !is_metal_element(&elem) {
                    continue;
                }

                let chain_raw = slice_ascii(bytes, 21, 22).trim();
                let chain = if chain_raw.is_empty() {
                    "A".to_string()
                } else {
                    chain_raw.to_string()
                };
                let Ok(res_seq) = slice_ascii(bytes, 22, 26).trim().parse::<i32>() else {
                    continue;
                };
                let ins_code = byte_char_or_space(bytes, 26);
                let serial = slice_ascii(bytes, 6, 11).trim().parse::<i32>().unwrap_or(0);
                let (Ok(x), Ok(y), Ok(z)) = (
                    slice_ascii(bytes, 30, 38).trim().parse::<f64>(),
                    slice_ascii(bytes, 38, 46).trim().parse::<f64>(),
                    slice_ascii(bytes, 46, 54).trim().parse::<f64>(),
                ) else {
                    continue;
                };

                metals.push(ParsedAtom {
                    id: CanonicalAtomId {
                        model: current_model,
                        chain,
                        res_seq,
                        ins_code,
                        res_name,
                        atom_name: atom_name.to_string(),
                        alt_loc,
                    },
                    serial,
                    x: (x - centroid[0]) as f32,
                    y: (y - centroid[1]) as f32,
                    z: (z - centroid[2]) as f32,
                    elem,
                    is_hetatm: true,
                });
            }
            _ => {}
        }
    }

    metals
}

/// Analyzes non-covalent receptor-ligand interactions directly from PDB text.
pub fn analyze_interactions_text(
    id: &str,
    pdb_text: &str,
    fnv1a_hex: String,
    centered_ligand_coords: Option<&[f32]>,
) -> Result<Vec<InteractionRow>, CoreError> {
    let complex = parse_pdb_text(id, pdb_text, fnv1a_hex)?;
    if complex.ligand_atoms.is_empty() {
        return Err(CoreError::NoLigandAtoms(complex.summary.id));
    }

    let expected = complex.ligand_atoms.len() * 3;
    if let Some(coords) = centered_ligand_coords {
        if coords.len() != expected || !coords.iter().all(|v| v.is_finite()) {
            return Err(CoreError::InvalidLigandCoords {
                id: complex.summary.id,
                atoms: complex.ligand_atoms.len(),
                expected,
                actual: coords.len(),
            });
        }
    }

    let metals =
        extract_centered_metal_atoms(pdb_text, &complex.summary.ligand_res, complex.centroid);
    Ok(analyze_interactions_on_parsed(
        &complex,
        &metals,
        centered_ligand_coords,
    ))
}

fn is_anionic_carboxylate_oxygen(atom: &ParsedAtom) -> bool {
    matches!(atom.id.res_name.as_str(), "ASP" | "GLU")
        && matches!(atom.id.atom_name.as_str(), "OD1" | "OD2" | "OE1" | "OE2")
}

fn is_cationic_sidechain_nitrogen(atom: &ParsedAtom) -> bool {
    (atom.id.res_name == "LYS" && atom.id.atom_name == "NZ")
        || (atom.id.res_name == "ARG"
            && matches!(atom.id.atom_name.as_str(), "NH1" | "NH2" | "NE"))
}

fn sort_rows_deterministically(rows: &mut [InteractionRow]) {
    rows.sort_by(|a, b| {
        a.kind
            .cmp(&b.kind)
            .then_with(|| a.distance_angstrom.total_cmp(&b.distance_angstrom))
            .then_with(|| a.chain.cmp(&b.chain))
            .then_with(|| a.res_seq.cmp(&b.res_seq))
            .then_with(|| a.protein_atom.cmp(&b.protein_atom))
            .then_with(|| a.ligand_atom.cmp(&b.ligand_atom))
    });
}

pub(crate) fn dist3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let dz = b[2] - a[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

pub(crate) fn vec3_dot_unit(a: [f64; 3], b: [f64; 3]) -> Option<f64> {
    let la = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let lb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if la <= 1e-6 || lb <= 1e-6 {
        return None;
    }
    Some(((a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (la * lb)).clamp(-1.0, 1.0))
}

pub(crate) fn newell_ring_plane(coords: &[[f64; 3]]) -> Option<([f64; 3], [f64; 3], f64)> {
    if coords.len() < 4 {
        return None;
    }
    let nf = coords.len() as f64;
    let mut center = [0.0_f64; 3];
    for p in coords {
        center[0] += p[0];
        center[1] += p[1];
        center[2] += p[2];
    }
    center[0] /= nf;
    center[1] /= nf;
    center[2] /= nf;
    let mut normal = [0.0_f64; 3];
    for k in 0..coords.len() {
        let a = coords[k];
        let b = coords[(k + 1) % coords.len()];
        normal[0] += (a[1] - b[1]) * (a[2] + b[2]);
        normal[1] += (a[2] - b[2]) * (a[0] + b[0]);
        normal[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if nlen <= 1e-6 {
        return None;
    }
    let unit = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];
    let max_dev = coords
        .iter()
        .map(|p| {
            ((p[0] - center[0]) * unit[0]
                + (p[1] - center[1]) * unit[1]
                + (p[2] - center[2]) * unit[2])
                .abs()
        })
        .fold(0.0_f64, f64::max);
    Some((center, unit, max_dev))
}

type RingPlane = ([f64; 3], [f64; 3]);

struct ProteinAromaticRing {
    chain: String,
    res_seq: i32,
    ins_code: char,
    res_name: String,
    anchor: String,
    center: [f64; 3],
    unit: [f64; 3],
}

fn extract_ligand_planar_rings(
    heavy_adj: &[Vec<usize>],
    lig_xyz64: &[[f64; 3]],
) -> (Vec<RingPlane>, Vec<bool>) {
    let n = heavy_adj.len();
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut ordered_rings: Vec<Vec<usize>> = Vec::new();
    let adj_sets: Vec<BTreeSet<usize>> = heavy_adj
        .iter()
        .map(|v| v.iter().copied().collect())
        .collect();
    for start in 0..n {
        for &n1 in &heavy_adj[start] {
            if n1 <= start {
                continue;
            }
            for &n2 in &heavy_adj[n1] {
                if n2 == start || n2 <= start {
                    continue;
                }
                for &n3 in &heavy_adj[n2] {
                    if n3 == n1 || n3 == start || n3 <= start {
                        continue;
                    }
                    for &n4 in &heavy_adj[n3] {
                        if n4 == n2 || n4 == n1 || n4 == start || n4 <= start {
                            continue;
                        }
                        if adj_sets[start].contains(&n4) {
                            let mut key = vec![start, n1, n2, n3, n4];
                            key.sort_unstable();
                            if seen.insert(key) {
                                ordered_rings.push(vec![start, n1, n2, n3, n4]);
                            }
                        }
                        for &n5 in &heavy_adj[n4] {
                            if n5 == n3 || n5 == n2 || n5 == n1 || n5 == start || n5 <= start {
                                continue;
                            }
                            if adj_sets[start].contains(&n5) {
                                let mut key = vec![start, n1, n2, n3, n4, n5];
                                key.sort_unstable();
                                if seen.insert(key) {
                                    ordered_rings.push(vec![start, n1, n2, n3, n4, n5]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut ring_planes = Vec::new();
    let mut in_planar_ring = vec![false; n];
    for ring in ordered_rings {
        let pts: Vec<[f64; 3]> = ring.iter().map(|&idx| lig_xyz64[idx]).collect();
        if let Some((center, unit, max_dev)) = newell_ring_plane(&pts) {
            if max_dev <= 0.18 {
                ring_planes.push((center, unit));
                for idx in ring {
                    in_planar_ring[idx] = true;
                }
            }
        }
    }
    (ring_planes, in_planar_ring)
}

fn protein_polar_roles(res_name: &str, atom_name: &str, elem: &str) -> (bool, bool) {
    let rn = res_name.trim().to_ascii_uppercase();
    let an = atom_name.trim().to_ascii_uppercase();
    if an == "N" {
        return (rn != "PRO", false);
    }
    if matches!(an.as_str(), "O" | "OXT") {
        return (false, true);
    }
    match (rn.as_str(), an.as_str()) {
        ("SER", "OG") | ("THR", "OG1") | ("TYR", "OH") | ("HIS" | "HID" | "HIE" | "HIP", "ND1" | "NE2") => (true, true),
        ("ASP" | "GLU", "OD1" | "OD2" | "OE1" | "OE2") => (false, true),
        ("ASH" | "GLH", "OD1" | "OD2" | "OE1" | "OE2") => (true, true),
        ("ASN", "OD1") | ("GLN", "OE1") => (false, true),
        ("ASN", "ND2") | ("GLN", "NE2") | ("LYS", "NZ") | ("ARG", "NE" | "NH1" | "NH2") | ("TRP", "NE1") => (true, false),
        _ => (matches!(elem, "N" | "O"), matches!(elem, "N" | "O")),
    }
}

fn protein_aromatic_rings(protein_atoms: &[ParsedAtom]) -> Vec<ProteinAromaticRing> {
    let mut by_res: BTreeMap<(String, i32, char, String), Vec<&ParsedAtom>> = BTreeMap::new();
    for p in protein_atoms {
        if matches!(p.id.res_name.as_str(), "PHE" | "TYR" | "PTR" | "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" | "TRP") {
            by_res
                .entry((p.id.chain.clone(), p.id.res_seq, p.id.ins_code, p.id.res_name.clone()))
                .or_default()
                .push(p);
        }
    }
    let mut out = Vec::new();
    for ((chain, res_seq, ins_code, res_name), atoms) in by_res {
        let specs: &[(&[&str], &str)] = match res_name.as_str() {
            "PHE" | "TYR" | "PTR" => &[(&["CG", "CD1", "CE1", "CZ", "CE2", "CD2"], "CG")],
            "HIS" | "HID" | "HIE" | "HIP" | "HSD" | "HSE" | "HSP" => &[(&["CG", "ND1", "CE1", "NE2", "CD2"], "CG")],
            "TRP" => &[
                (&["CG", "CD1", "NE1", "CE2", "CD2"], "CG"),
                (&["CD2", "CE2", "CZ2", "CH2", "CZ3", "CE3"], "CE2"),
            ],
            _ => &[],
        };
        for &(names, anchor) in specs {
            let mut pts = Vec::new();
            for nm in names {
                if let Some(a) = atoms.iter().find(|a| a.id.atom_name == *nm) {
                    pts.push([f64::from(a.x), f64::from(a.y), f64::from(a.z)]);
                }
            }
            if let Some((center, unit, max_dev)) = newell_ring_plane(&pts) {
                if max_dev <= 0.25 {
                    out.push(ProteinAromaticRing {
                        chain: chain.clone(),
                        res_seq,
                        ins_code,
                        res_name: res_name.clone(),
                        anchor: (*anchor).to_string(),
                        center,
                        unit,
                    });
                }
            }
        }
    }
    out
}

fn passes_directional_hbond(donor: [f64; 3], acceptor: [f64; 3], h_pts: &[[f64; 3]], heavy_pts: &[[f64; 3]]) -> bool {
    let d_to_a = [acceptor[0] - donor[0], acceptor[1] - donor[1], acceptor[2] - donor[2]];
    if !h_pts.is_empty() {
        return h_pts.iter().any(|h| {
            let h_to_d = [donor[0] - h[0], donor[1] - h[1], donor[2] - h[2]];
            let h_to_a = [acceptor[0] - h[0], acceptor[1] - h[1], acceptor[2] - h[2]];
            vec3_dot_unit(h_to_d, h_to_a).is_some_and(|cos_a| cos_a <= -0.5)
        });
    }
    if heavy_pts.is_empty() {
        return true;
    }
    heavy_pts.iter().any(|r| {
        let d_to_r = [r[0] - donor[0], r[1] - donor[1], r[2] - donor[2]];
        vec3_dot_unit(d_to_r, d_to_a).is_some_and(|cos_a| cos_a <= 0.05)
    })
}

fn analyze_interactions_on_parsed(
    complex: &ParsedComplex,
    metals: &[ParsedAtom],
    centered_ligand_coords: Option<&[f32]>,
) -> Vec<InteractionRow> {
    let lig_xyz: Vec<[f32; 3]> = complex
        .ligand_atoms
        .iter()
        .enumerate()
        .map(|(idx, atom)| {
            if let Some(c) = centered_ligand_coords {
                [c[idx * 3], c[idx * 3 + 1], c[idx * 3 + 2]]
            } else {
                [atom.x, atom.y, atom.z]
            }
        })
        .collect();
    let lig_xyz64: Vec<[f64; 3]> = lig_xyz
        .iter()
        .map(|&[x, y, z]| [f64::from(x), f64::from(y), f64::from(z)])
        .collect();
    let lig_n = complex.ligand_atoms.len();
    let mut lig_heavy_adj: Vec<Vec<usize>> = vec![Vec::new(); lig_n];
    let mut lig_h_adj: Vec<Vec<usize>> = vec![Vec::new(); lig_n];
    let lig_elems: Vec<String> = complex
        .ligand_atoms
        .iter()
        .map(|a| a.elem.trim().to_ascii_uppercase())
        .collect();
    for i in 0..lig_n {
        let ri = apex::prep::covalent_radius(&lig_elems[i]);
        for j in (i + 1)..lig_n {
            let rj = apex::prep::covalent_radius(&lig_elems[j]);
            let d = dist3_f64(lig_xyz64[i], lig_xyz64[j]);
            if d >= 0.40 && d <= ri + rj + 0.45 {
                if lig_elems[j] == "H" {
                    lig_h_adj[i].push(j);
                } else {
                    lig_heavy_adj[i].push(j);
                }
                if lig_elems[i] == "H" {
                    lig_h_adj[j].push(i);
                } else {
                    lig_heavy_adj[j].push(i);
                }
            }
        }
    }

    let (lig_ring_planes, in_planar_ring) = extract_ligand_planar_rings(&lig_heavy_adj, &lig_xyz64);

    let mut is_cationic_lig_n = vec![false; lig_n];
    let mut is_anionic_lig_o = vec![false; lig_n];
    let mut lig_can_donate = vec![false; lig_n];
    let mut lig_can_accept = vec![false; lig_n];

    for i in 0..lig_n {
        let deg = lig_heavy_adj[i].len();
        match lig_elems[i].as_str() {
            "N" => {
                let is_amide = lig_heavy_adj[i].iter().any(|&nb| {
                    lig_elems[nb] == "C"
                        && lig_heavy_adj[nb].iter().any(|&o| {
                            o != i
                                && matches!(lig_elems[o].as_str(), "O" | "S")
                                && lig_heavy_adj[o].len() == 1
                        })
                });
                let is_sulfonamide = lig_heavy_adj[i].iter().any(|&nb| {
                    lig_elems[nb] == "S"
                        && lig_heavy_adj[nb]
                            .iter()
                            .filter(|&&o| lig_elems[o] == "O")
                            .count()
                            >= 2
                });
                let is_nitrile = deg == 1
                    && lig_elems[lig_heavy_adj[i][0]] == "C"
                    && dist3_f64(lig_xyz64[i], lig_xyz64[lig_heavy_adj[i][0]]) < 1.22;
                let o_count = lig_heavy_adj[i]
                    .iter()
                    .filter(|&&nb| lig_elems[nb] == "O")
                    .count();
                is_cationic_lig_n[i] = deg == 0
                    || (deg <= 3
                        && !in_planar_ring[i]
                        && !is_amide
                        && !is_sulfonamide
                        && !is_nitrile
                        && o_count < 2);
                lig_can_donate[i] =
                    deg == 0 || !lig_h_adj[i].is_empty() || (deg <= 3 && !is_nitrile);
                lig_can_accept[i] = deg < 4;
            }
            "O" => {
                let is_anionic = if deg == 0 {
                    true
                } else if deg == 1 && lig_h_adj[i].is_empty() {
                    let nb = lig_heavy_adj[i][0];
                    let nbe = lig_elems[nb].as_str();
                    if nbe == "C" {
                        lig_heavy_adj[nb]
                            .iter()
                            .filter(|&&o| lig_elems[o] == "O" && lig_heavy_adj[o].len() == 1)
                            .count()
                            >= 2
                    } else if nbe == "P" {
                        lig_heavy_adj[nb]
                            .iter()
                            .filter(|&&o| lig_elems[o] == "O")
                            .count()
                            >= 2
                    } else if nbe == "S" {
                        lig_heavy_adj[nb]
                            .iter()
                            .filter(|&&o| lig_elems[o] == "O")
                            .count()
                            >= 3
                    } else {
                        false
                    }
                } else {
                    false
                };
                is_anionic_lig_o[i] = is_anionic;
                lig_can_accept[i] = true;
                lig_can_donate[i] = deg == 0
                    || !lig_h_adj[i].is_empty()
                    || (deg == 1
                        && !is_anionic
                        && dist3_f64(lig_xyz64[i], lig_xyz64[lig_heavy_adj[i][0]]) >= 1.29);
            }
            _ => {}
        }
    }

    // Pre-index intra-residue protein heavy and H neighbors for polar atoms
    let mut p_res_atoms: BTreeMap<(u16, String, i32, char), Vec<usize>> = BTreeMap::new();
    for (pi, p) in complex.protein_atoms.iter().enumerate() {
        p_res_atoms
            .entry((p.id.model, p.id.chain.clone(), p.id.res_seq, p.id.ins_code))
            .or_default()
            .push(pi);
    }
    let prot_n = complex.protein_atoms.len();
    let mut prot_heavy_nbrs: Vec<Vec<[f64; 3]>> = vec![Vec::new(); prot_n];
    let mut prot_h_nbrs: Vec<Vec<[f64; 3]>> = vec![Vec::new(); prot_n];
    for idxs in p_res_atoms.values() {
        for &pi in idxs {
            let p = &complex.protein_atoms[pi];
            if !matches!(p.elem.as_str(), "N" | "O") {
                continue;
            }
            let p_pt = [f64::from(p.x), f64::from(p.y), f64::from(p.z)];
            for &pj in idxs {
                if pj == pi {
                    continue;
                }
                let q = &complex.protein_atoms[pj];
                let q_pt = [f64::from(q.x), f64::from(q.y), f64::from(q.z)];
                let d = dist3_f64(p_pt, q_pt);
                if q.elem == "H" {
                    if (0.75..=1.28).contains(&d) {
                        prot_h_nbrs[pi].push(q_pt);
                    }
                } else if (1.05..=1.80).contains(&d) {
                    prot_heavy_nbrs[pi].push(q_pt);
                }
            }
        }
    }

    let fmt_ins = |c: char| -> String {
        if c == ' ' {
            String::new()
        } else {
            c.to_string()
        }
    };
    let mut hbonds = Vec::new();
    let mut salt_bridges = Vec::new();
    let mut metal_coords = Vec::new();
    let mut halogen_bonds = Vec::new();
    let mut pi_stackings = Vec::new();
    let mut best_hydrophobic_per_res: BTreeMap<(String, i32, char), InteractionRow> = BTreeMap::new();

    // 1. Metal coordination (<= 2.8 A)
    for m in metals {
        for (idx, lig) in complex.ligand_atoms.iter().enumerate() {
            if !matches!(
                lig_elems[idx].as_str(),
                "N" | "O" | "S" | "P" | "F" | "CL" | "BR" | "I"
            ) {
                continue;
            }
            let [lx, ly, lz] = lig_xyz[idx];
            let dx = m.x - lx;
            let dy = m.y - ly;
            let dz = m.z - lz;
            if dx.abs() > 2.8 || dy.abs() > 2.8 || dz.abs() > 2.8 {
                continue;
            }
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if (0.5..=2.8).contains(&dist) {
                metal_coords.push(InteractionRow {
                    kind: InteractionKind::MetalCoordination,
                    chain: m.id.chain.clone(),
                    res_seq: m.id.res_seq,
                    ins_code: fmt_ins(m.id.ins_code),
                    res_name: m.id.res_name.clone(),
                    protein_atom: m.id.atom_name.clone(),
                    ligand_atom: lig.id.atom_name.clone(),
                    distance_angstrom: dist,
                });
            }
        }
    }

    // 2. Salt bridges, directional H-bonds, Halogen bonds, and Hydrophobic contacts
    for (pi, p) in complex.protein_atoms.iter().enumerate() {
        if p.elem == "H" {
            continue;
        }
        let p_pt = [f64::from(p.x), f64::from(p.y), f64::from(p.z)];
        let (p_can_donate, p_can_accept) =
            protein_polar_roles(&p.id.res_name, &p.id.atom_name, &p.elem);
        let p_hal_acc = p_can_accept
            || (p.elem == "S" && matches!(p.id.res_name.as_str(), "CYS" | "MET"));

        for (idx, lig) in complex.ligand_atoms.iter().enumerate() {
            let le = lig_elems[idx].as_str();
            if le == "H" {
                continue;
            }
            let [lx, ly, lz] = lig_xyz[idx];
            let dx = p.x - lx;
            if dx.abs() > 4.2 {
                continue;
            }
            let dy = p.y - ly;
            if dy.abs() > 4.2 {
                continue;
            }
            let dz = p.z - lz;
            if dz.abs() > 4.2 {
                continue;
            }
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let l_pt = lig_xyz64[idx];

            let is_salt_pair = (is_anionic_carboxylate_oxygen(p) && is_cationic_lig_n[idx])
                || (is_cationic_sidechain_nitrogen(p) && is_anionic_lig_o[idx]);

            if is_salt_pair && (2.0..=4.0).contains(&dist) {
                salt_bridges.push(InteractionRow {
                    kind: InteractionKind::SaltBridge,
                    chain: p.id.chain.clone(),
                    res_seq: p.id.res_seq,
                    ins_code: fmt_ins(p.id.ins_code),
                    res_name: p.id.res_name.clone(),
                    protein_atom: p.id.atom_name.clone(),
                    ligand_atom: lig.id.atom_name.clone(),
                    distance_angstrom: dist,
                });
            } else if (2.4..=3.5).contains(&dist)
                && matches!(p.elem.as_str(), "N" | "O")
                && matches!(le, "N" | "O")
            {
                let lig_h_pts: Vec<[f64; 3]> =
                    lig_h_adj[idx].iter().map(|&h| lig_xyz64[h]).collect();
                let lig_heavy_pts: Vec<[f64; 3]> =
                    lig_heavy_adj[idx].iter().map(|&nb| lig_xyz64[nb]).collect();
                let p_donates_ok = p_can_donate
                    && lig_can_accept[idx]
                    && passes_directional_hbond(p_pt, l_pt, &prot_h_nbrs[pi], &prot_heavy_nbrs[pi]);
                let lig_donates_ok = lig_can_donate[idx]
                    && p_can_accept
                    && passes_directional_hbond(l_pt, p_pt, &lig_h_pts, &lig_heavy_pts);
                if p_donates_ok || lig_donates_ok {
                    hbonds.push(InteractionRow {
                        kind: InteractionKind::HydrogenBond,
                        chain: p.id.chain.clone(),
                        res_seq: p.id.res_seq,
                        ins_code: fmt_ins(p.id.ins_code),
                        res_name: p.id.res_name.clone(),
                        protein_atom: p.id.atom_name.clone(),
                        ligand_atom: lig.id.atom_name.clone(),
                        distance_angstrom: dist,
                    });
                }
            } else if p_hal_acc && matches!(le, "CL" | "BR" | "I") && lig_heavy_adj[idx].len() == 1 {
                let c_idx = lig_heavy_adj[idx][0];
                let max_d = match le {
                    "CL" => 3.65,
                    "BR" => 3.80,
                    _ => 4.00,
                };
                if lig_elems[c_idx] == "C" && dist >= 2.75 && dist <= max_d {
                    let x_to_c = [
                        lig_xyz64[c_idx][0] - l_pt[0],
                        lig_xyz64[c_idx][1] - l_pt[1],
                        lig_xyz64[c_idx][2] - l_pt[2],
                    ];
                    let x_to_a = [p_pt[0] - l_pt[0], p_pt[1] - l_pt[1], p_pt[2] - l_pt[2]];
                    if vec3_dot_unit(x_to_c, x_to_a).is_some_and(|cos_a| cos_a <= -0.7660444) {
                        halogen_bonds.push(InteractionRow {
                            kind: InteractionKind::HalogenBond,
                            chain: p.id.chain.clone(),
                            res_seq: p.id.res_seq,
                            ins_code: fmt_ins(p.id.ins_code),
                            res_name: p.id.res_name.clone(),
                            protein_atom: p.id.atom_name.clone(),
                            ligand_atom: lig.id.atom_name.clone(),
                            distance_angstrom: dist,
                        });
                    }
                }
            } else if (3.2..=4.2).contains(&dist) && p.elem == "C" && le == "C" {
                let candidate = InteractionRow {
                    kind: InteractionKind::Hydrophobic,
                    chain: p.id.chain.clone(),
                    res_seq: p.id.res_seq,
                    ins_code: fmt_ins(p.id.ins_code),
                    res_name: p.id.res_name.clone(),
                    protein_atom: p.id.atom_name.clone(),
                    ligand_atom: lig.id.atom_name.clone(),
                    distance_angstrom: dist,
                };
                let key = (p.id.chain.clone(), p.id.res_seq, p.id.ins_code);
                match best_hydrophobic_per_res.get_mut(&key) {
                    Some(existing) => {
                        let better = dist < existing.distance_angstrom
                            || (dist == existing.distance_angstrom
                                && (&candidate.protein_atom, &candidate.ligand_atom)
                                    < (&existing.protein_atom, &existing.ligand_atom));
                        if better {
                            *existing = candidate;
                        }
                    }
                    None => {
                        best_hydrophobic_per_res.insert(key, candidate);
                    }
                }
            }
        }
    }

    // 3. Aromatic Pi-Pi stacking (parallel-displaced or T-shaped)
    if !lig_ring_planes.is_empty() {
        let prot_rings = protein_aromatic_rings(&complex.protein_atoms);
        let mut best_pi_per_pair: BTreeMap<(String, i32, char, usize), InteractionRow> =
            BTreeMap::new();
        for pr in prot_rings {
            for (r_idx, &(l_center, l_unit)) in lig_ring_planes.iter().enumerate() {
                let dvec = [
                    l_center[0] - pr.center[0],
                    l_center[1] - pr.center[1],
                    l_center[2] - pr.center[2],
                ];
                let d = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
                if !(3.0..=5.5).contains(&d) {
                    continue;
                }
                let cos_gamma = (pr.unit[0] * l_unit[0]
                    + pr.unit[1] * l_unit[1]
                    + pr.unit[2] * l_unit[2])
                    .abs()
                    .clamp(0.0, 1.0);
                let gamma_deg = cos_gamma.acos().to_degrees();
                let proj = dvec[0] * pr.unit[0] + dvec[1] * pr.unit[1] + dvec[2] * pr.unit[2];
                let lat_offset = (d * d - proj * proj).max(0.0).sqrt();
                let is_parallel = d <= 4.8 && gamma_deg <= 30.0 && lat_offset <= 2.2;
                let is_t_shaped = d >= 3.4 && gamma_deg >= 55.0;
                if is_parallel || is_t_shaped {
                    let key = (pr.chain.clone(), pr.res_seq, pr.ins_code, r_idx);
                    let row = InteractionRow {
                        kind: InteractionKind::PiStacking,
                        chain: pr.chain.clone(),
                        res_seq: pr.res_seq,
                        ins_code: fmt_ins(pr.ins_code),
                        res_name: pr.res_name.clone(),
                        protein_atom: pr.anchor.clone(),
                        ligand_atom: format!("Ring{}", r_idx + 1),
                        distance_angstrom: d as f32,
                    };
                    if best_pi_per_pair
                        .get(&key)
                        .is_none_or(|prev| row.distance_angstrom < prev.distance_angstrom)
                    {
                        best_pi_per_pair.insert(key, row);
                    }
                }
            }
        }
        pi_stackings.extend(best_pi_per_pair.into_values());
    }

    let hydrophobics: Vec<InteractionRow> = best_hydrophobic_per_res.into_values().collect();
    let mut combined = Vec::with_capacity(
        hbonds.len()
            + hydrophobics.len()
            + salt_bridges.len()
            + metal_coords.len()
            + halogen_bonds.len()
            + pi_stackings.len(),
    );
    combined.extend(hbonds);
    combined.extend(hydrophobics);
    combined.extend(salt_bridges);
    combined.extend(metal_coords);
    combined.extend(halogen_bonds);
    combined.extend(pi_stackings);
    sort_rows_deterministically(&mut combined);
    combined
}

fn compute_rmsd_ub_and_lb(ref_coords: &[f32], pose_coords: &[f32], atoms: &[ParsedAtom]) -> (f32, f32) {
    let n = atoms.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;

    let mut sum_ub = 0.0_f64;
    for i in 0..n {
        let dx = f64::from(pose_coords[i * 3] - ref_coords[i * 3]);
        let dy = f64::from(pose_coords[i * 3 + 1] - ref_coords[i * 3 + 1]);
        let dz = f64::from(pose_coords[i * 3 + 2] - ref_coords[i * 3 + 2]);
        sum_ub += dx * dx + dy * dy + dz * dz;
    }
    let rmsd_ub = (sum_ub / nf).sqrt();

    // AutoDock Vina symmetry-aware lower-bound RMSD: max(mean_i min_j d_ij^2, mean_j min_i d_ij^2)
    let mut sum_p_to_r = 0.0_f64;
    for i in 0..n {
        let mut best = f64::INFINITY;
        for j in 0..n {
            if atoms[i].elem != atoms[j].elem {
                continue;
            }
            let dx = f64::from(pose_coords[i * 3] - ref_coords[j * 3]);
            let dy = f64::from(pose_coords[i * 3 + 1] - ref_coords[j * 3 + 1]);
            let dz = f64::from(pose_coords[i * 3 + 2] - ref_coords[j * 3 + 2]);
            best = best.min(dx * dx + dy * dy + dz * dz);
        }
        sum_p_to_r += best;
    }

    let mut sum_r_to_p = 0.0_f64;
    for j in 0..n {
        let mut best = f64::INFINITY;
        for i in 0..n {
            if atoms[i].elem != atoms[j].elem {
                continue;
            }
            let dx = f64::from(pose_coords[i * 3] - ref_coords[j * 3]);
            let dy = f64::from(pose_coords[i * 3 + 1] - ref_coords[j * 3 + 1]);
            let dz = f64::from(pose_coords[i * 3 + 2] - ref_coords[j * 3 + 2]);
            best = best.min(dx * dx + dy * dy + dz * dz);
        }
        sum_r_to_p += best;
    }

    let rmsd_lb = (sum_p_to_r.max(sum_r_to_p) / nf).sqrt().min(rmsd_ub);
    let round3 = |v: f64| ((v * 1000.0).round() / 1000.0) as f32;
    (round3(rmsd_lb), round3(rmsd_ub))
}

/// Extracts flattened `[x, y, z, ...]` centroid-centered coordinates from parsed ligand atoms.
pub(crate) fn extract_centered_ligand_coords(atoms: &[ParsedAtom]) -> Vec<f32> {
    let mut out = Vec::with_capacity(atoms.len() * 3);
    for a in atoms {
        out.push(a.x);
        out.push(a.y);
        out.push(a.z);
    }
    out
}

/// Computes `(symmetry_rmsd_angstrom, raw_1to1_rmsd_angstrom)` between a bound crystal
/// ligand conformation and a redocked pose without superimposition.
pub(crate) fn compute_crystal_redocking_rmsd(
    crystal_coords: &[f32],
    pose_coords: &[f32],
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
) -> (f32, f32) {
    let (sym, raw, _) = compute_crystal_redocking_rmsd_with_cap(crystal_coords, pose_coords, atoms, bonds);
    (sym, raw)
}

/// Computes `(symmetry_rmsd_angstrom, raw_1to1_rmsd_angstrom, search_capped)` with bounded DFS cap reporting.
pub(crate) fn compute_crystal_redocking_rmsd_with_cap(
    crystal_coords: &[f32],
    pose_coords: &[f32],
    atoms: &[ParsedAtom],
    bonds: &[(usize, usize)],
) -> (f32, f32, bool) {
    let n = atoms.len();
    if n == 0 || crystal_coords.len() < n * 3 || pose_coords.len() < n * 3 {
        return (0.0, 0.0, false);
    }

    let mut raw_sq_sum = 0.0_f64;
    for i in 0..n {
        let dx = f64::from(pose_coords[i * 3] - crystal_coords[i * 3]);
        let dy = f64::from(pose_coords[i * 3 + 1] - crystal_coords[i * 3 + 1]);
        let dz = f64::from(pose_coords[i * 3 + 2] - crystal_coords[i * 3 + 2]);
        raw_sq_sum += dx * dx + dy * dy + dz * dz;
    }

    let mut adj = vec![false; n * n];
    let mut deg = vec![0usize; n];
    for &(u, v) in bonds {
        if u < n && v < n && u != v && !adj[u * n + v] {
            adj[u * n + v] = true;
            adj[v * n + u] = true;
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    if bonds.is_empty() && n > 1 {
        let radii: Vec<f64> = atoms
            .iter()
            .map(|a| apex::prep::covalent_radius(&a.elem.trim().to_ascii_uppercase()))
            .collect();
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = f64::from(crystal_coords[i * 3] - crystal_coords[j * 3]);
                let dy = f64::from(crystal_coords[i * 3 + 1] - crystal_coords[j * 3 + 1]);
                let dz = f64::from(crystal_coords[i * 3 + 2] - crystal_coords[j * 3 + 2]);
                let d_sq = dx * dx + dy * dy + dz * dz;
                let max_d = radii[i] + radii[j] + 0.45;
                if d_sq >= 0.16 && d_sq <= max_d * max_d {
                    adj[i * n + j] = true;
                    adj[j * n + i] = true;
                    deg[i] += 1;
                    deg[j] += 1;
                }
            }
        }
    }

    let elems: Vec<String> = atoms
        .iter()
        .map(|a| a.elem.trim().to_ascii_uppercase())
        .collect();
    let mut colors: Vec<u64> = (0..n)
        .map(|i| {
            let mut h = fnv1a32(elems[i].as_bytes()) as u64;
            h = h.wrapping_mul(0x100_0000_01b3) ^ (deg[i] as u64);
            h
        })
        .collect();

    for _round in 0..4 {
        let mut next_colors = Vec::with_capacity(n);
        for i in 0..n {
            let mut nbr_colors: Vec<u64> = (0..n)
                .filter(|&j| adj[i * n + j])
                .map(|j| colors[j])
                .collect();
            nbr_colors.sort_unstable();
            let mut h = colors[i].wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for nc in nbr_colors {
                h = h.rotate_left(13) ^ nc.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            }
            next_colors.push(h);
        }
        colors = next_colors;
    }

    let mut class_map: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, &c) in colors.iter().enumerate() {
        class_map.entry(c).or_default().push(i);
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| {
        let csize = class_map.get(&colors[i]).map_or(n, |v| v.len());
        (csize, std::cmp::Reverse(deg[i]), i)
    });

    let dist_sq_pair = |p_idx: usize, c_idx: usize| -> f64 {
        let dx = f64::from(pose_coords[p_idx * 3] - crystal_coords[c_idx * 3]);
        let dy = f64::from(pose_coords[p_idx * 3 + 1] - crystal_coords[c_idx * 3 + 1]);
        let dz = f64::from(pose_coords[p_idx * 3 + 2] - crystal_coords[c_idx * 3 + 2]);
        dx * dx + dy * dy + dz * dz
    };
    let candidates_by_atom: Vec<Vec<(usize, f64)>> = (0..n)
        .map(|u| {
            let mut cands: Vec<(usize, f64)> = class_map
                .get(&colors[u])
                .into_iter()
                .flatten()
                .map(|&v| (v, dist_sq_pair(u, v)))
                .collect();
            cands.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            cands
        })
        .collect();

    struct AutoSearchCtx<'a> {
        n: usize,
        adj: &'a [bool],
        order: &'a [usize],
        candidates_by_atom: &'a [Vec<(usize, f64)>],
        mapped_target: Vec<usize>,
        used: Vec<bool>,
        best_sq_sum: f64,
        states_visited: usize,
    }

    fn dfs(ctx: &mut AutoSearchCtx<'_>, depth: usize, partial_sq_sum: f64) {
        if depth == ctx.n {
            if partial_sq_sum < ctx.best_sq_sum {
                ctx.best_sq_sum = partial_sq_sum;
            }
            return;
        }
        if ctx.states_visited >= 16_384 {
            return;
        }
        let u = ctx.order[depth];
        for &(v, d_sq) in &ctx.candidates_by_atom[u] {
            if ctx.used[v] {
                continue;
            }
            let next_sum = partial_sq_sum + d_sq;
            if next_sum >= ctx.best_sq_sum {
                break;
            }
            let mut valid = true;
            for prev_depth in 0..depth {
                let u_prev = ctx.order[prev_depth];
                let v_prev = ctx.mapped_target[u_prev];
                if ctx.adj[u * ctx.n + u_prev] != ctx.adj[v * ctx.n + v_prev] {
                    valid = false;
                    break;
                }
            }
            if !valid {
                continue;
            }
            ctx.states_visited += 1;
            ctx.used[v] = true;
            ctx.mapped_target[u] = v;
            dfs(ctx, depth + 1, next_sum);
            ctx.used[v] = false;
            if ctx.states_visited >= 16_384 {
                break;
            }
        }
    }

    let mut ctx = AutoSearchCtx {
        n,
        adj: &adj,
        order: &order,
        candidates_by_atom: &candidates_by_atom,
        mapped_target: vec![usize::MAX; n],
        used: vec![false; n],
        best_sq_sum: raw_sq_sum,
        states_visited: 0,
    };
    dfs(&mut ctx, 0, 0.0);

    let nf = n as f64;
    let round3 = |val: f64| ((val * 1000.0).round() / 1000.0) as f32;
    let sym_rmsd = round3((ctx.best_sq_sum / nf).sqrt());
    let raw_rmsd = round3((raw_sq_sum / nf).sqrt());
    (sym_rmsd.min(raw_rmsd), raw_rmsd, ctx.states_visited >= 16_384)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kite_proto::{decode_frame, decode_pose_payload};

    fn workspace_fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("fixtures")
    }

    #[test]
    fn parses_real_builtin_leukemia_and_lysozyme_fixtures_matching_canonical_counts() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let list = core.list_complexes();
        assert_eq!(list.len(), 3);
        assert_eq!(list[0].id, "2HYY");
        assert_eq!(list[0].ligand_res, "STI");
        assert_eq!(list[0].protein_atom_count, 2073);
        assert_eq!(list[0].ligand_atom_count, 37);
        assert_eq!(list[0].chain_ids, vec!["A".to_string()]);

        assert_eq!(list[1].id, "3HTB");
        assert_eq!(list[1].ligand_res, "JZ4");
        assert_eq!(list[1].protein_atom_count, 1300);
        assert_eq!(list[1].ligand_atom_count, 10);
        assert_eq!(list[1].chain_ids, vec!["A".to_string()]);

        assert_eq!(list[2].id, "4DFR");
        assert_eq!(list[2].ligand_res, "MTX");
        assert_eq!(list[2].protein_atom_count, 1262);
        assert_eq!(list[2].ligand_atom_count, 33);
        assert_eq!(list[2].chain_ids, vec!["B".to_string()]);
    }

    #[test]
    fn ligand_coordinates_are_centered_at_origin() {
        let core = StudioCore::new(workspace_fixtures_dir());

        for id in ["2HYY", "3HTB", "4DFR"] {
            let complex = core.load_complex(id).expect("fixture should load");
            let n = complex.ligand_atoms.len() as f64;
            let (sx, sy, sz) = complex.ligand_atoms.iter().fold((0.0, 0.0, 0.0), |acc, a| {
                (acc.0 + f64::from(a.x), acc.1 + f64::from(a.y), acc.2 + f64::from(a.z))
            });
            assert!((sx / n).abs() < 1e-4, "{id} x centroid not centered: {}", sx / n);
            assert!((sy / n).abs() < 1e-4, "{id} y centroid not centered: {}", sy / n);
            assert!((sz / n).abs() < 1e-4, "{id} z centroid not centered: {}", sz / n);
        }
    }

    #[test]
    fn load_complex_frame_round_trips_topology_bytes() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let frame = core
            .load_complex_frame("2hyy", 42)
            .expect("2HYY frame should encode");
        let (header, payload) = decode_frame(&frame).expect("frame should decode");
        assert_eq!(header.kind, FrameKind::TopologyBytes);
        assert_eq!(header.request_id, 42);
        assert_eq!(header.element_count, 2073 + 37);

        let parsed: ParsedComplex =
            serde_json::from_slice(payload).expect("topology payload should be valid JSON");
        assert_eq!(parsed.summary.id, "2HYY");
        assert_eq!(parsed.protein_atoms.len(), 2073);
        assert_eq!(parsed.ligand_atoms.len(), 37);
    }

    #[test]
    fn four_mib_bench_frame_decodes_cleanly() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let size = 4 * 1024 * 1024;
        let frame = core.generate_bench_frame(size, 999);
        assert_eq!(frame.len(), kite_proto::HEADER_SIZE + size);

        let (header, payload) = decode_frame(&frame).expect("4 MiB bench frame should validate");
        assert_eq!(header.kind, FrameKind::BenchBlob);
        assert_eq!(header.request_id, 999);
        assert_eq!(header.payload_len as usize, size);
        assert_eq!(header.element_count as usize, size);
        assert_eq!(payload.len(), size);
    }

    #[test]
    fn pose_stream_generation_produces_valid_plausible_frames() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let base = core.load_complex("2HYY").expect("2HYY should load");
        let frames = core
            .generate_pose_frames("2HYY", 7, 30)
            .expect("poses should generate");
        assert_eq!(frames.len(), 30);

        for (i, frame) in frames.iter().enumerate() {
            let (header, payload) = decode_frame(frame).expect("pose frame should decode");
            assert_eq!(header.kind, FrameKind::PoseFrame);
            assert_eq!(header.element_count, 37);

            let pose = decode_pose_payload(payload).expect("pose payload should decode");
            assert_eq!(pose.run_id, 7);
            assert_eq!(pose.pose_id, (i as u32) + 1);
            assert!(
                (-11.41..=-8.59).contains(&pose.score_kcal),
                "unexpected score: {}",
                pose.score_kcal
            );
            assert_eq!(pose.coords.len(), 37 * 3);

            // Check maximum displacement stays physically bounded near the pocket
            for (atom_idx, atom) in base.ligand_atoms.iter().enumerate() {
                let dx = pose.coords[atom_idx * 3] - atom.x;
                let dy = pose.coords[atom_idx * 3 + 1] - atom.y;
                let dz = pose.coords[atom_idx * 3 + 2] - atom.z;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                assert!(dist < 3.0, "pose {i} atom {atom_idx} drifted too far: {dist}");
            }
        }
    }

    #[test]
    fn rejects_path_traversal_complex_id() {
        let core = StudioCore::new(workspace_fixtures_dir());
        assert!(matches!(
            core.load_complex("../2HYY"),
            Err(CoreError::InvalidComplexId(_))
        ));
    }

    #[test]
    fn runtime_manifest_reports_zero_gpl_and_fixtures_count() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let manifest = core.runtime_manifest();
        assert_eq!(manifest.protocol_version, 1);
        assert!(manifest.zero_gpl);
        assert_eq!(manifest.fixtures_count, 3);
        assert_eq!(manifest.license, "Apache-2.0");
    }

    #[test]
    fn receptor_prep_counts_waters_and_detects_metal_cofactors() {
        let core = StudioCore::new(workspace_fixtures_dir());

        let prep_2hyy = core
            .inspect_receptor_prep("2HYY")
            .expect("2HYY prep report");
        assert_eq!(prep_2hyy.complex_id, "2HYY");
        assert_eq!(prep_2hyy.protein_atoms, 2073);
        assert_eq!(prep_2hyy.ligand_atoms, 37);
        assert_eq!(prep_2hyy.water_count, 51);
        assert!(prep_2hyy.metal_cofactors.is_empty());
        assert_eq!(prep_2hyy.warnings.len(), 1);
        assert!(prep_2hyy.warnings[0].contains("Clean receptor confirmed"));

        let prep_4dfr = core
            .inspect_receptor_prep("4DFR")
            .expect("4DFR prep report");
        assert_eq!(prep_4dfr.complex_id, "4DFR");
        assert_eq!(prep_4dfr.protein_atoms, 1262);
        assert_eq!(prep_4dfr.ligand_atoms, 33);
        assert_eq!(prep_4dfr.water_count, 189);
        assert_eq!(prep_4dfr.metal_cofactors, vec!["CA B:161".to_string()]);
        assert!(prep_4dfr.warnings[0].contains("Cofactor preservation required"));

        let prep_3htb = core
            .inspect_receptor_prep("3HTB")
            .expect("3HTB prep report");
        assert_eq!(prep_3htb.complex_id, "3HTB");
        assert_eq!(prep_3htb.protein_atoms, 1300);
        assert_eq!(prep_3htb.ligand_atoms, 10);
        assert_eq!(prep_3htb.water_count, 220);
        assert!(prep_3htb.metal_cofactors.is_empty());
        assert!(prep_3htb.warnings[0].contains("Clean receptor confirmed"));

        // Synthetic metalloenzyme with ATOM CA (alpha carbon, NOT calcium) + HETATM ZN & HEM + HOH
        let metal_pdb = "\
ATOM      1  N   HIS A  94      10.000  10.000  10.000  1.00 12.00           N  \n\
ATOM      2  CA  HIS A  94      11.200  10.400  10.100  1.00 12.00           C  \n\
ATOM      3  NE2 HIS A  94      12.100  11.900  10.000  1.00 12.00           N  \n\
HETATM   10 ZN    ZN A 301      12.000  14.000  10.000  1.00 10.00          ZN  \n\
HETATM   11 FE   HEM A 401      18.000  18.000  18.000  1.00 15.00          FE  \n\
HETATM   12  C1  LIG A 501      12.000  16.900  10.000  1.00 14.00           C  \n\
HETATM   13  N1  LIG A 501      12.000  16.100  10.000  1.00 14.00           N  \n\
HETATM   20  O   HOH A 601      22.000  22.000  22.000  1.00 25.00           O  \n";
        let metal_prep =
            inspect_receptor_prep_text("9ZNC", metal_pdb, "deadbeef".to_string()).expect("prep");
        assert_eq!(metal_prep.protein_atoms, 3);
        assert_eq!(metal_prep.ligand_atoms, 2);
        assert_eq!(metal_prep.water_count, 1);
        assert_eq!(
            metal_prep.metal_cofactors,
            vec!["ZN A:301".to_string(), "HEM A:401".to_string()]
        );
        assert!(metal_prep.warnings[0].contains("Cofactor preservation required"));
    }

    #[test]
    fn auto_grid_box_matches_crystal_coordinates_and_clamps_minimum_12a() {
        let core = StudioCore::new(workspace_fixtures_dir());

        let box_2hyy = core.auto_grid_box("2HYY", 4.0).expect("2HYY auto box");
        assert_eq!(box_2hyy.padding_angstrom, 4.0);
        // STI crystal bounds with 4.0 A padding on each side
        assert!((box_2hyy.center[0] - 14.8775).abs() < 0.02);
        assert!((box_2hyy.center[1] - 16.836).abs() < 0.02);
        assert!((box_2hyy.center[2] - 17.241).abs() < 0.02);
        assert!((box_2hyy.size[0] - 23.899).abs() < 0.02);
        assert!((box_2hyy.size[1] - 21.566).abs() < 0.02);
        assert!((box_2hyy.size[2] - 16.798).abs() < 0.02);

        let box_4dfr = core.auto_grid_box("4DFR", 4.0).expect("4DFR auto box");
        assert_eq!(box_4dfr.padding_angstrom, 4.0);
        assert!((box_4dfr.center[0] - 19.052).abs() < 0.02);
        assert!((box_4dfr.center[1] - 69.5535).abs() < 0.02);
        assert!((box_4dfr.center[2] - 42.3705).abs() < 0.02);
        assert!((box_4dfr.size[0] - 16.488).abs() < 0.02);
        assert!((box_4dfr.size[1] - 17.115).abs() < 0.02);
        assert!((box_4dfr.size[2] - 21.035).abs() < 0.02);

        // 3HTB has a compact 10-atom fragment JZ4; small padding must clamp cleanly to 12.0 A
        let box_3htb = core.auto_grid_box("3HTB", 1.0).expect("3HTB auto box");
        for &dim in &box_3htb.size {
            assert!(dim >= 12.0, "expected >= 12.0 A clamp, got {dim}");
        }
        assert!((box_3htb.center[0] - 22.8).abs() < 2.0);
        assert!((box_3htb.center[1] - (-25.0)).abs() < 2.0);

        assert!(matches!(
            core.auto_grid_box("2HYY", -1.0),
            Err(CoreError::InvalidGridBox(_))
        ));
    }

    #[test]
    fn analyze_interactions_detects_hbonds_hydrophobic_salt_bridges_and_metals() {
        let core = StudioCore::new(workspace_fixtures_dir());

        for id in ["2HYY", "4DFR", "3HTB"] {
            let rows = core
                .analyze_interactions(id, None)
                .expect("interactions should analyze");
            assert!(!rows.is_empty(), "{id} must have non-covalent interactions");

            let hbonds: Vec<&InteractionRow> = rows
                .iter()
                .filter(|r| r.kind == InteractionKind::HydrogenBond)
                .collect();
            let hydros: Vec<&InteractionRow> = rows
                .iter()
                .filter(|r| r.kind == InteractionKind::Hydrophobic)
                .collect();
            assert!(!hbonds.is_empty(), "{id} should have real H-bonds");
            assert!(!hydros.is_empty(), "{id} should have hydrophobic contacts");

            for hb in &hbonds {
                assert!(
                    (2.4..=3.5).contains(&hb.distance_angstrom),
                    "H-bond out of range: {}",
                    hb.distance_angstrom
                );
            }
            for hy in &hydros {
                assert!(
                    (3.2..=4.2).contains(&hy.distance_angstrom),
                    "Hydrophobic out of range: {}",
                    hy.distance_angstrom
                );
            }

            // Verify sorted by kind then distance
            for pair in rows.windows(2) {
                assert!(
                    (pair[0].kind, pair[0].distance_angstrom)
                        <= (pair[1].kind, pair[1].distance_angstrom),
                    "rows not sorted: {:?} vs {:?}",
                    pair[0],
                    pair[1]
                );
            }
        }

        // Verify hinge Met318 H-bond in 2HYY and catalytic Asp27 H-bond in 4DFR
        let rows_2hyy = core.analyze_interactions("2HYY", None).unwrap();
        assert!(rows_2hyy.iter().any(|r| {
            r.kind == InteractionKind::HydrogenBond && r.res_name == "MET" && r.res_seq == 318
        }));
        let rows_4dfr = core.analyze_interactions("4DFR", None).unwrap();
        assert!(rows_4dfr.iter().any(|r| {
            r.kind == InteractionKind::HydrogenBond && r.res_name == "ASP" && r.res_seq == 27
        }));

        // Verify invalid coord slice is rejected cleanly
        assert!(matches!(
            core.analyze_interactions("2HYY", Some(&[0.0, 1.0])),
            Err(CoreError::InvalidLigandCoords { .. })
        ));

        // Synthetic test covering SaltBridge and MetalCoordination explicitly
        let synth_pdb = "\
ATOM      1  OD1 ASP A  25      10.000  10.000  10.000  1.00 12.00           O  \n\
ATOM      2  NZ  LYS A  50      15.000  10.000  10.000  1.00 12.00           N  \n\
HETATM    3 ZN    ZN A 301      10.000  15.000  10.000  1.00 10.00          ZN  \n\
HETATM    4  N1  LIG A 401      10.000  10.000  13.200  1.00 14.00           N  \n\
HETATM    5  O1  LIG A 401      15.000  10.000  13.600  1.00 14.00           O  \n\
HETATM    6  S1  LIG A 401      10.000  15.000  12.300  1.00 14.00           S  \n";
        let synth_rows =
            analyze_interactions_text("9SYN", synth_pdb, "cafebabe".to_string(), None).unwrap();
        assert_eq!(
            synth_rows
                .iter()
                .filter(|r| r.kind == InteractionKind::SaltBridge)
                .count(),
            2
        );
        assert_eq!(
            synth_rows
                .iter()
                .filter(|r| r.kind == InteractionKind::MetalCoordination)
                .count(),
            1
        );

        // Amide N (C(=O)-NH-C) near ASP OD1 and ketone O (C-C(=O)-C) near LYS NZ must NOT be SaltBridges
        let amide_ketone_pdb = "\
ATOM      1  OD1 ASP A  25      10.000  10.000  10.000  1.00 12.00           O  \n\
ATOM      2  CG  ASP A  25      10.000  11.200  10.000  1.00 12.00           C  \n\
ATOM      3  NZ  LYS A  50      20.000  10.000  10.000  1.00 12.00           N  \n\
ATOM      4  CE  LYS A  50      20.000  11.450  10.000  1.00 12.00           C  \n\
HETATM    5  N1  LIG A 401      10.000  10.000  13.000  1.00 14.00           N  \n\
HETATM    6  C1  LIG A 401      11.350  10.000  13.000  1.00 14.00           C  \n\
HETATM    7  O1  LIG A 401      11.950  11.050  13.000  1.00 14.00           O  \n\
HETATM    8  C2  LIG A 401      12.000   8.700  13.000  1.00 14.00           C  \n\
HETATM    9  O2  LIG A 401      20.000  10.000  13.000  1.00 14.00           O  \n\
HETATM   10  C3  LIG A 401      20.000   8.780  13.000  1.00 14.00           C  \n";
        let amide_rows =
            analyze_interactions_text("9AMD", amide_ketone_pdb, "deadbeef".to_string(), None)
                .unwrap();
        assert_eq!(
            amide_rows
                .iter()
                .filter(|r| r.kind == InteractionKind::SaltBridge)
                .count(),
            0,
            "Neutral amide N and ketone O must never be typed as SaltBridge: {:?}",
            amide_rows
        );
        assert!(amide_rows.iter().any(|r| {
            r.kind == InteractionKind::HydrogenBond && r.res_name == "ASP" && r.ligand_atom == "N1"
        }));
        assert!(amide_rows.iter().any(|r| {
            r.kind == InteractionKind::HydrogenBond && r.res_name == "LYS" && r.ligand_atom == "O2"
        }));

        // Halogen bond C-Cl...O=C: collinear (180 deg) passes, bent (90 deg) fails
        let hal_ok_pdb = "\
ATOM      1  O   ASP A  30      10.000  10.000  10.000  1.00 12.00           O  \n\
HETATM    2  CL1 LIG A 401      10.000  10.000  13.200  1.00 14.00          CL  \n\
HETATM    3  C1  LIG A 401      10.000  10.000  14.940  1.00 14.00           C  \n";
        let hal_ok =
            analyze_interactions_text("9HAL1", hal_ok_pdb, "11112222".to_string(), None).unwrap();
        assert!(
            hal_ok
                .iter()
                .any(|r| r.kind == InteractionKind::HalogenBond && r.ligand_atom == "CL1"),
            "Collinear C-Cl...O at 3.2 A must emit HalogenBond"
        );
        let hal_bent_pdb = "\
ATOM      1  O   ASP A  30      10.000  10.000  10.000  1.00 12.00           O  \n\
HETATM    2  CL1 LIG A 401      10.000  10.000  13.200  1.00 14.00          CL  \n\
HETATM    3  C1  LIG A 401      11.740  10.000  13.200  1.00 14.00           C  \n";
        let hal_bent =
            analyze_interactions_text("9HAL2", hal_bent_pdb, "33334444".to_string(), None).unwrap();
        assert!(
            !hal_bent
                .iter()
                .any(|r| r.kind == InteractionKind::HalogenBond),
            "90-deg bent C-Cl...O must NOT emit HalogenBond"
        );

        // Verify >12 H-bonds are NOT truncated silently
        let mut many_hb_pdb = String::from(
            "HETATM    1  O1  LIG A 401      10.000  10.000  10.000  1.00 14.00           O  \n\
             HETATM    2  C1  LIG A 401      10.000  10.000  11.230  1.00 14.00           C  \n",
        );
        for k in 0..16 {
            let ang = (k as f64) * (std::f64::consts::TAU / 16.0);
            let px = 10.0 + 2.9 * ang.cos();
            let py = 10.0 + 2.9 * ang.sin();
            many_hb_pdb.push_str(&format!(
                "ATOM  {:5}  OG  SER A{:4}    {:8.3}{:8.3}{:8.3}  1.00 12.00           O  \n",
                k + 3,
                10 + k,
                px,
                py,
                10.0
            ));
        }
        let many_rows =
            analyze_interactions_text("9MNY", &many_hb_pdb, "55556666".to_string(), None).unwrap();
        assert_eq!(
            many_rows
                .iter()
                .filter(|r| r.kind == InteractionKind::HydrogenBond)
                .count(),
            16,
            "All 16 H-bonds must be returned without 12-row truncation"
        );

        // Unknown AD4 element must surface explicit warning instead of silent carbon fallback
        let unknown_elem_pdb = "\
ATOM      1  CA  ALA A  10      10.000  10.000  10.000  1.00 12.00           C  \n\
HETATM    2  RU1 LIG A 401      14.000  10.000  10.000  1.00 14.00          RU  \n";
        let complex = parse_pdb_text("9UNK", unknown_elem_pdb, "77778888".to_string()).unwrap();
        let aux = formats::ReceptorAuxData::default();
        let gbox = kite_proto::GridBox {
            center: [12.0, 10.0, 10.0],
            size: [20.0, 20.0, 20.0],
            padding_angstrom: 4.0,
        };
        let inputs = apex::prep::prepare_docking_inputs_from_parts(
            &complex,
            &aux,
            None,
            None,
            None,
            &gbox,
            &PrepConfig::default(),
        )
        .unwrap();
        assert!(
            inputs.prep_report.warnings.iter().any(|w| w.contains("RU")),
            "Expected explicit warning for unsupported AD4 element RU, got: {:?}",
            inputs.prep_report.warnings
        );
    }

    #[test]
    fn docking_rejects_builtin_and_custom_and_supports_whole_receptor_blind_box() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let caps = core.docking_capabilities();
        assert!(!caps.builtin_apex);
        let expected_profiles = if caps.supports_apex_plus { 5 } else { 4 };
        assert_eq!(caps.profiles.len(), expected_profiles);

        let blind_2hyy = core
            .whole_receptor_grid_box("2HYY", 4.0)
            .expect("2HYY whole receptor blind box");
        let focused_2hyy = core
            .auto_grid_box("2HYY", 4.0)
            .expect("2HYY auto ligand box");
        assert!(blind_2hyy.size[0] > focused_2hyy.size[0]);
        assert!(blind_2hyy.size[1] > focused_2hyy.size[1]);
        assert!(blind_2hyy.size[2] > focused_2hyy.size[2]);

        let mut builtin_spec = DockingJobSpec::with_defaults("2HYY", focused_2hyy.clone());
        builtin_spec.execution.profile = kite_proto::ExecutionProfile::BuiltinApex;
        assert!(matches!(
            core.run_docking_job(builtin_spec),
            Err(CoreError::InvalidDockingConfig { .. })
        ));

        let mut custom_spec = DockingJobSpec::with_defaults("2HYY", focused_2hyy.clone());
        custom_spec.profile = kite_proto::KiteProfile::Custom;
        assert!(matches!(
            core.run_docking_job(custom_spec),
            Err(CoreError::InvalidDockingConfig { .. })
        ));

        let mut missing_bin_spec = DockingJobSpec::with_defaults("2HYY", focused_2hyy);
        missing_bin_spec.execution.kite_bin_path = Some("Z:\\nonexistent\\kite.exe".to_string());
        assert!(matches!(
            core.run_docking_job(missing_bin_spec),
            Err(CoreError::UnavailableKiteBinary(_))
        ));
    }

    #[test]
    fn run_store_allocates_unique_ids_and_provenance_exports_jsonl() {
        let core = StudioCore::new(workspace_fixtures_dir());
        let gbox = core.auto_grid_box("2HYY", 4.0).expect("2HYY box");
        let spec = DockingJobSpec::with_defaults("2HYY", gbox.clone());
        let r1 = core.store_docking_run(
            spec.clone(),
            DockingJobResult {
                run_id: 99,
                complex_id: "2HYY".to_string(),
                ligand_id: None,
                engine_mode: "vina:vinardo".to_string(),
                pipeline: kite_proto::ApexPipeline::AutoDockVina,
                grid_box: gbox.clone(),
                ligand_centroid: [0.0, 0.0, 0.0],
                poses: Vec::new(),
                profile: kite_proto::KiteProfile::Apex,
                scoring_function: kite_proto::ScoringFunction::Vinardo,
                compute_backend: "cpu".to_string(),
                binary_path: "vina".to_string(),
                binary_version: "1.2.7".to_string(),
                cnn_device: "cpu".to_string(),
                cuda_fallback_reason: None,
                cpu_workers: Some(4),
                ligand_torsions: Some(6),
                seed: 42,
                elapsed_ms: 10,
                search_seconds: Some(0.01),
                cnn_seconds: None,
                candidate_pool_size: 0,
                scored_pose_count: 0,
                exported_pose_count: 0,
                pool_counts_by_engine: BTreeMap::new(),
                top1_cnn_score: None,
                top1_cnn_affinity_pk: None,
                active_engines: vec!["vinardo".to_string()],
                citations: Vec::new(),
                artifacts: None,
                prep_summary: None,
                ..Default::default()
            },
        );
        let r2 = core.store_docking_run(spec, r1.clone());
        assert_ne!(r1.run_id, r2.run_id);
        assert!(core.get_docking_run(r1.run_id).is_some());
        assert!(core.get_docking_run(r2.run_id).is_some());
        assert_eq!(core.get_cached_grid_box("2hyy"), Some(gbox));

        core.append_provenance(
            ProvenanceActor::Human,
            "select_residue",
            serde_json::json!({ "chain": "A", "res_seq": 318 }),
            None,
            None,
            None,
        );
        core.append_provenance(
            ProvenanceActor::Agent,
            "kite_set_box",
            serde_json::json!({ "complex_id": "2HYY", "padding_angstrom": 4.0 }),
            None,
            None,
            None,
        );
        let jsonl = core.export_provenance_jsonl();
        assert_eq!(jsonl.lines().count(), 2);
        assert_eq!(sanitize_artifact_stem("CON", "out", 32), "kite_CON");
        assert_eq!(sanitize_artifact_stem("../evil/name 1!", "out", 32), "evil_name_1");
    }

    fn make_ring_test_atom(idx: usize, elem: &str, x: f32, y: f32, z: f32) -> ParsedAtom {
        ParsedAtom {
            id: CanonicalAtomId {
                model: 1,
                chain: "L".to_string(),
                res_seq: 1,
                ins_code: ' ',
                res_name: "LIG".to_string(),
                atom_name: format!("{elem}{}", idx + 1),
                alt_loc: ' ',
            },
            serial: (idx as i32) + 1,
            x,
            y,
            z,
            elem: elem.to_string(),
            is_hetatm: true,
        }
    }

    #[test]
    fn compute_crystal_redocking_rmsd_handles_identical_shift_symmetry_and_asymmetry() {
        // Symmetric phenyl ring (C0..C5) attached to C6 at ortho-free Para position C0
        let coords_ref = vec![
            0.0_f32, 0.0, 0.0,   // C0 (ring ipso)
            1.2, 0.7, 0.0,       // C1
            1.2, 2.1, 0.0,       // C2
            0.0, 2.8, 0.0,       // C3
            -1.2, 2.1, 0.0,      // C4
            -1.2, 0.7, 0.0,      // C5
            0.0, -1.5, 0.0,      // C6 (tail on C0)
        ];
        let bonds = vec![
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 0),
            (0, 6),
        ];
        let sym_atoms: Vec<ParsedAtom> = (0..7)
            .map(|i| {
                make_ring_test_atom(
                    i,
                    "C",
                    coords_ref[i * 3],
                    coords_ref[i * 3 + 1],
                    coords_ref[i * 3 + 2],
                )
            })
            .collect();

        // 1. Identical coordinates
        let (sym0, raw0) =
            compute_crystal_redocking_rmsd(&coords_ref, &coords_ref, &sym_atoms, &bonds);
        assert_eq!(sym0, 0.0);
        assert_eq!(raw0, 0.0);

        // 2. Uniform +1.5 A X-shift
        let mut shifted = coords_ref.clone();
        for x in shifted.iter_mut().step_by(3) {
            *x += 1.5;
        }
        let (sym_s, raw_s) =
            compute_crystal_redocking_rmsd(&coords_ref, &shifted, &sym_atoms, &bonds);
        assert!((sym_s - 1.5).abs() < 1e-3);
        assert!((raw_s - 1.5).abs() < 1e-3);

        // 3. 180-deg phenyl flip: swap C1<->C5 and C2<->C4 in 3D
        let mut flipped = coords_ref.clone();
        for (a, b) in [(1usize, 5usize), (2usize, 4usize)] {
            for k in 0..3 {
                flipped[a * 3 + k] = coords_ref[b * 3 + k];
                flipped[b * 3 + k] = coords_ref[a * 3 + k];
            }
        }
        let (sym_flip, raw_flip) =
            compute_crystal_redocking_rmsd(&coords_ref, &flipped, &sym_atoms, &bonds);
        assert!(raw_flip > 1.5, "raw RMSD should detect ring flip, got {raw_flip}");
        assert_eq!(sym_flip, 0.0, "symmetry RMSD must collapse symmetric ring flip");

        // 4. Asymmetric heteroatom (N at index 1 vs C at index 5) forbids flip
        let mut asym_atoms = sym_atoms;
        asym_atoms[1].elem = "N".to_string();
        let (sym_asym, raw_asym) =
            compute_crystal_redocking_rmsd(&coords_ref, &flipped, &asym_atoms, &bonds);
        assert!((sym_asym - raw_asym).abs() < 1e-3);
        assert!(sym_asym > 1.5);
    }
}
