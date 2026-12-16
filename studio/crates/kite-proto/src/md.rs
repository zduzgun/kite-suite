use serde::{Deserialize, Serialize};

use crate::docking::default_true;

fn default_one_usize() -> usize {
    1
}

fn default_sasa_max_samples() -> usize {
    80
}

fn default_hbond_cutoff() -> f32 {
    3.5
}

fn default_metal_cutoff() -> f32 {
    2.8
}

/// Supported topology and trajectory file formats for Phase 3 MD analysis.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MdFormat {
    #[default]
    Xtc,
    Dcd,
    Pdb,
    Gro,
}

/// Structural alignment basis applied to trajectory frames prior to RMSD/RMSF calculation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MdAlignMode {
    #[default]
    Ca,
    Backbone,
    None,
}

/// Export table kind for MD CSV generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MdExportKind {
    #[default]
    TimeSeries,
    Rmsf,
    Contacts,
}

/// Request to open an MD topology + trajectory file pair from disk for streaming analysis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdOpenRequest {
    pub topology_path: String,
    #[serde(default)]
    pub trajectory_path: Option<String>,
    #[serde(default = "default_true")]
    pub strip_solvent: bool,
    #[serde(default)]
    pub ligand_res: Option<String>,
}

/// Request to open an in-memory MD session from uploaded topology and base64-encoded trajectory bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdUploadRequest {
    pub topology_filename: String,
    pub topology_content: String,
    #[serde(default)]
    pub trajectory_filename: Option<String>,
    #[serde(default)]
    pub trajectory_base64: Option<String>,
    #[serde(default = "default_true")]
    pub strip_solvent: bool,
    #[serde(default)]
    pub ligand_res: Option<String>,
}

/// Metadata summary returned when an MD trajectory session is opened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdSessionSummary {
    pub session_id: String,
    pub title: String,
    pub topology_format: MdFormat,
    pub trajectory_format: MdFormat,
    pub total_atoms: usize,
    pub solute_atoms: usize,
    pub protein_atoms: usize,
    pub ligand_atoms: usize,
    pub metal_atoms: usize,
    pub solvent_stripped: bool,
    pub frame_count: usize,
    pub start_time_ps: f32,
    pub end_time_ps: f32,
    pub dt_ps: f32,
    pub has_box: bool,
    #[serde(default)]
    pub chain_ids: Vec<String>,
    #[serde(default)]
    pub ligand_res: Option<String>,
    #[serde(default)]
    pub metal_labels: Vec<String>,
}

/// Configuration for running quantitative MD trajectory analysis in Rust.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdAnalyzeRequest {
    pub session_id: String,
    #[serde(default)]
    pub align_mode: MdAlignMode,
    #[serde(default)]
    pub reference_frame: usize,
    #[serde(default = "default_one_usize")]
    pub stride: usize,
    #[serde(default)]
    pub start_frame: usize,
    #[serde(default)]
    pub end_frame: Option<usize>,
    #[serde(default = "default_true")]
    pub compute_sasa: bool,
    #[serde(default = "default_sasa_max_samples")]
    pub sasa_max_samples: usize,
    #[serde(default = "default_hbond_cutoff")]
    pub hbond_cutoff_angstrom: f32,
    #[serde(default = "default_metal_cutoff")]
    pub metal_cutoff_angstrom: f32,
}

impl Default for MdAnalyzeRequest {
    fn default() -> Self {
        Self {
            session_id: String::new(),
            align_mode: MdAlignMode::Ca,
            reference_frame: 0,
            stride: 1,
            start_frame: 0,
            end_frame: None,
            compute_sasa: true,
            sasa_max_samples: 80,
            hbond_cutoff_angstrom: 3.5,
            metal_cutoff_angstrom: 2.8,
        }
    }
}

/// Per-frame time-series metrics emitted by pure-Rust MD trajectory analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdFrameMetricPoint {
    pub frame_index: usize,
    pub step: i32,
    pub time_ps: f32,
    pub backbone_rmsd_angstrom: f32,
    #[serde(default)]
    pub ligand_rmsd_angstrom: Option<f32>,
    pub rg_angstrom: f32,
    #[serde(default)]
    pub total_sasa_angstrom2: Option<f32>,
    #[serde(default)]
    pub buried_sasa_angstrom2: Option<f32>,
    pub hbond_count: u32,
    pub metal_coord_count: u32,
}

/// Per-residue C-alpha root-mean-square fluctuation over the aligned trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdRmsfPoint {
    pub chain: String,
    pub res_seq: i32,
    pub res_name: String,
    pub code1: String,
    pub rmsf_angstrom: f32,
    pub is_pocket: bool,
}

/// Persistent polar contact / hydrogen-bond occupancy across analyzed trajectory frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdHBondOccupancy {
    pub protein_chain: String,
    pub protein_res_seq: i32,
    pub protein_res_name: String,
    pub protein_atom: String,
    pub partner_label: String,
    pub partner_atom: String,
    pub is_ligand_contact: bool,
    pub occupancy_pct: f32,
    pub mean_distance_angstrom: f32,
    pub active_frames: usize,
    pub total_frames: usize,
}

/// Per-donor statistics for a catalytic or structural metal center over MD frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdMetalDonorOccupancy {
    pub donor_label: String,
    pub donor_atom: String,
    pub occupancy_pct: f32,
    pub mean_distance_angstrom: f32,
    pub min_distance_angstrom: f32,
    pub max_distance_angstrom: f32,
}

/// Coordination-number trajectory and persistent donor table for one metal ion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdMetalCoordinationSeries {
    pub metal_label: String,
    pub element: String,
    pub mean_coord_number: f32,
    #[serde(default)]
    pub coord_numbers: Vec<u32>,
    #[serde(default)]
    pub donors: Vec<MdMetalDonorOccupancy>,
}

/// Aggregate quantitative MD trajectory analysis report returned by `kite-md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MdAnalysisReport {
    pub session_id: String,
    pub align_mode: MdAlignMode,
    pub reference_frame: usize,
    pub analyzed_frames: usize,
    pub total_frames: usize,
    pub stride: usize,
    pub mean_backbone_rmsd_angstrom: f32,
    pub max_backbone_rmsd_angstrom: f32,
    #[serde(default)]
    pub mean_ligand_rmsd_angstrom: Option<f32>,
    #[serde(default)]
    pub max_ligand_rmsd_angstrom: Option<f32>,
    pub mean_rg_angstrom: f32,
    #[serde(default)]
    pub mean_sasa_angstrom2: Option<f32>,
    #[serde(default)]
    pub mean_buried_sasa_angstrom2: Option<f32>,
    pub compute_ms: u32,
    #[serde(default)]
    pub frames: Vec<MdFrameMetricPoint>,
    #[serde(default)]
    pub rmsf: Vec<MdRmsfPoint>,
    #[serde(default)]
    pub hbonds: Vec<MdHBondOccupancy>,
    #[serde(default)]
    pub metals: Vec<MdMetalCoordinationSeries>,
}
