// SPDX-License-Identifier: Apache-2.0
//! Campaign planning protocol types for multi-protein batch docking groups, ligand sets, and preflight resolution.

use serde::{Deserialize, Serialize};

use crate::docking::GridBox;

/// Current schema version for [`CampaignSpec`] payloads and `.kitecampaign.json` exports.
pub const CAMPAIGN_SCHEMA_VERSION: u32 = 1;

fn default_campaign_schema_version() -> u32 {
    CAMPAIGN_SCHEMA_VERSION
}

fn default_enforce_explicit_apo_box() -> bool {
    true
}

/// Named flat group of target proteins inside a screening campaign.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProteinGroup {
    pub group_id: String,
    pub name: String,
    #[serde(default)]
    pub complex_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_hex: Option<String>,
}

/// Provenance origin of a [`LigandSet`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LigandSetOrigin {
    File { source_file: String },
    Directory { dir_name: String },
    #[default]
    Manual,
}

/// Logical named group of ligands (e.g., created automatically from an uploaded `.sdf` file or folder).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigandSet {
    pub set_id: String,
    pub name: String,
    #[serde(default)]
    pub origin: LigandSetOrigin,
    #[serde(default)]
    pub ligand_ids: Vec<String>,
}

/// Target selector used by [`CampaignAssignment`] to map a ligand set onto proteins or groups.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TargetSelector {
    #[default]
    AllTargets,
    ProteinGroup { group_id: String },
    ComplexIds { complex_ids: Vec<String> },
}

/// Assignment rule linking a [`LigandSet`] to one or more target proteins or a [`ProteinGroup`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignAssignment {
    pub set_id: String,
    #[serde(default)]
    pub targets: TargetSelector,
}

/// Declarative multi-protein screening campaign specification (editable intent).
///
/// Resolved deterministically by `StudioCore::resolve_campaign` into a [`ResolvedMatrixPlan`]
/// for both live UI dry-run preview and immutable execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignSpec {
    #[serde(default = "default_campaign_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub campaign_id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub protein_groups: Vec<ProteinGroup>,
    #[serde(default)]
    pub ligand_sets: Vec<LigandSet>,
    #[serde(default)]
    pub assignments: Vec<CampaignAssignment>,
    /// When `true` (default for wizard/campaign runs), apo targets without a crystal ligand
    /// cannot silently fall back to blind docking under `box_mode = "auto"`; the user must
    /// explicitly choose `"custom"` or `"blind"`.
    #[serde(default = "default_enforce_explicit_apo_box")]
    pub enforce_explicit_apo_box: bool,
    /// Optional campaign output folder & deliverables configuration (saved in `.kitecampaign.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<CampaignOutputConfig>,
}

impl Default for CampaignSpec {
    fn default() -> Self {
        Self {
            schema_version: CAMPAIGN_SCHEMA_VERSION,
            campaign_id: String::new(),
            name: String::new(),
            protein_groups: Vec::new(),
            ligand_sets: Vec::new(),
            assignments: Vec::new(),
            enforce_explicit_apo_box: true,
            output: None,
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_visual_top_k() -> usize {
    3
}

fn default_diagram_2d_theme() -> String {
    "nature-mineral".to_string()
}

fn default_renders_3d_sss_preset() -> String {
    "warm-beeswax".to_string()
}

/// Declarative deliverable & output folder settings for multi-protein campaign runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignOutputConfig {
    /// Master toggle: when `true`, automatically writes the campaign output folder on completion.
    #[serde(default)]
    pub enabled: bool,
    /// Base destination directory chosen by the user (e.g. `D:\Results\KITE`).
    #[serde(default)]
    pub output_dir: String,
    /// Optional custom subfolder name inside `output_dir` (auto-generated from campaign + timestamp if blank).
    #[serde(default)]
    pub folder_name: String,
    /// Visual deliverables cap per target protein (`0` = all completed pairs; default `3`).
    #[serde(default = "default_visual_top_k")]
    pub visual_top_k: usize,
    /// 2D interaction diagram color theme ID (`nature-mineral`, `cell-botanical`, `science-powder`, `goodsell-ink`, `okabe-ito`).
    #[serde(default = "default_diagram_2d_theme")]
    pub diagram_2d_theme: String,

    // Structures
    /// Save merged receptor + Top-1 ligand complexes (`01_top1_complexes/*.pdb`).
    #[serde(default = "default_true")]
    pub top1_complexes_pdb: bool,
    /// Save individual Top-1 ligand `.sdf` files with score tags (`02_ligands/top1_sdf/*.sdf`).
    #[serde(default = "default_true")]
    pub top1_ligands_sdf: bool,
    /// Save all docked poses per `(protein, ligand)` pair (`02_ligands/all_poses_sdf/*.sdf`).
    #[serde(default)]
    pub all_poses_sdf: bool,
    /// Save per-protein pocket definitions (`03_pockets_and_tables/*_box.json` & `*_config.txt`).
    #[serde(default = "default_true")]
    pub pocket_configs: bool,

    // Data Tables & Reports
    /// Save selectivity matrix CSV and 3-sheet Excel `.xlsx` (`00_summary/`).
    #[serde(default = "default_true")]
    pub matrix_tables: bool,
    /// Save per-protein screening CSVs (and 33-col Boltz-2 Affinity CSV when enabled).
    #[serde(default = "default_true")]
    pub per_protein_tables: bool,
    /// Save unified Top-1 non-covalent interactions CSV (`00_summary/interactions_summary.csv`).
    #[serde(default = "default_true")]
    pub interactions_csv: bool,
    /// Save self-contained offline interactive report (`00_summary/REPORT.html`).
    #[serde(default = "default_true")]
    pub html_report: bool,
    /// Save `campaign_spec.kitecampaign.json` and SHA-256 `bundle_manifest.json`.
    #[serde(default = "default_true")]
    pub campaign_manifest: bool,

    // 2D Pocket Diagrams
    /// Save vector 2D pocket interaction diagrams (`04_diagrams_2d/*_2d.svg`).
    #[serde(default = "default_true")]
    pub diagrams_2d_svg: bool,
    /// Save raster 2D pocket interaction diagrams (`04_diagrams_2d/*_2d.png`).
    #[serde(default)]
    pub diagrams_2d_png: bool,
    /// Save deterministic Rust 2D contact layout JSON (`04_diagrams_2d/*_2d.json`).
    #[serde(default)]
    pub diagrams_2d_json: bool,

    // 3D Figures & External Scripts
    /// Save fast Mol* 3D pocket+ligand+H-bond PNG snapshots (`05_renders_3d/*_molstar.png`).
    #[serde(default = "default_true")]
    pub renders_3d_molstar_png: bool,
    /// Save Studio WebGPU/WebGL2 path-traced PNG renders (`05_renders_3d/*_studio.png`).
    #[serde(default)]
    pub renders_3d_studio_png: bool,
    /// Save 3D glTF binary scenes (`05_renders_3d/*.glb`) for Blender / PowerPoint / Web.
    #[serde(default)]
    pub export_glb: bool,
    /// Use SSS Clay/Porcelain/Gel molecular surface with pocket cutaway as default 3D render style.
    #[serde(default = "default_true")]
    pub renders_3d_clay_surface: bool,
    /// Selected SSS surface finish preset ID (`warm-beeswax` default, or any of the 10 SSS presets).
    #[serde(default = "default_renders_3d_sss_preset")]
    pub renders_3d_sss_preset: String,
    /// Render contacting residue sticks and 3D residue labels (e.g. Asp25) in 3D figures & scripts.
    #[serde(default = "default_true")]
    pub renders_3d_contact_labels: bool,
    /// Save 1-click PyMOL (`.pml`) and ChimeraX (`.cxc`) visualization scripts (`05_renders_3d/scripts/`).
    #[serde(default = "default_true")]
    pub viewer_scripts: bool,
    /// Save full reproducible SHA-256 verified project archive (`project_archive.kiteproj`).
    #[serde(default)]
    pub project_archive_kiteproj: bool,
}

impl Default for CampaignOutputConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            output_dir: String::new(),
            folder_name: String::new(),
            visual_top_k: default_visual_top_k(),
            diagram_2d_theme: default_diagram_2d_theme(),
            top1_complexes_pdb: true,
            top1_ligands_sdf: true,
            all_poses_sdf: false,
            pocket_configs: true,
            matrix_tables: true,
            per_protein_tables: true,
            interactions_csv: true,
            html_report: true,
            campaign_manifest: true,
            diagrams_2d_svg: true,
            diagrams_2d_png: false,
            diagrams_2d_json: false,
            renders_3d_molstar_png: true,
            renders_3d_studio_png: false,
            export_glb: false,
            renders_3d_clay_surface: true,
            renders_3d_sss_preset: default_renders_3d_sss_preset(),
            renders_3d_contact_labels: true,
            viewer_scripts: true,
            project_archive_kiteproj: false,
        }
    }
}

/// Request to materialize a completed multi-protein campaign into a structured output folder.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignBundleExportRequest {
    pub matrix_id: String,
    #[serde(default)]
    pub output: CampaignOutputConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign: Option<CampaignSpec>,
}

/// Metadata + SHA-256 digest for one file written inside a campaign output bundle.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignBundleFileEntry {
    pub rel_path: String,
    pub category: String,
    pub bytes: usize,
    pub sha256: String,
}

/// One top-ranked `(protein, ligand)` pair queued for optional frontend visual rendering (2D/3D/GLB).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CampaignVisualTarget {
    pub complex_id: String,
    pub ligand_id: String,
    pub ligand_name: String,
    pub safe_stem: String,
    pub rank_in_target: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub affinity_kcal: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cnn_score: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boltz2_hybrid_pk: Option<f32>,
    pub hbond_count: usize,
    #[serde(default)]
    pub pose_coords_centered: Vec<f32>,
}

/// Result returned by `StudioCore::export_multi_protein_bundle`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CampaignBundleExportReport {
    pub matrix_id: String,
    pub bundle_dir: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign_sha256: Option<String>,
    pub total_files: usize,
    pub total_bytes: u64,
    #[serde(default)]
    pub written_files: Vec<CampaignBundleFileEntry>,
    #[serde(default)]
    pub visual_targets: Vec<CampaignVisualTarget>,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Request to write one frontend-rendered artifact (2D SVG/PNG, 3D PNG, GLB, HTML report) into an existing bundle folder.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignBundleArtifactWriteRequest {
    pub bundle_dir: String,
    pub rel_path: String,
    #[serde(default)]
    pub category: String,
    pub content_base64: String,
}

/// Diagnostic severity emitted by deterministic Rust campaign preflight resolution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CampaignDiagnosticSeverity {
    Error,
    Warning,
    #[default]
    Info,
}

/// Structured diagnostic entry returned inside [`ResolvedMatrixPlan`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CampaignDiagnostic {
    pub code: String,
    pub severity: CampaignDiagnosticSeverity,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub complex_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set_id: Option<String>,
    pub message: String,
}

/// Deterministically resolved execution plan for one target protein inside a campaign.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedTargetPlan {
    pub complex_id: String,
    pub title: String,
    pub has_crystal_ligand: bool,
    pub box_mode: String,
    pub box_source: String,
    pub grid_box: GridBox,
    pub box_volume_a3: f32,
    #[serde(default)]
    pub ligand_ids: Vec<String>,
    #[serde(default)]
    pub prep_differs_from_global: bool,
    #[serde(default)]
    pub needs_review: bool,
    #[serde(default)]
    pub review_reasons: Vec<String>,
}

/// Complete deterministic dry-run & execution plan produced by `StudioCore::resolve_campaign`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResolvedMatrixPlan {
    #[serde(default)]
    pub campaign_id: String,
    pub campaign_sha256: String,
    #[serde(default)]
    pub targets: Vec<ResolvedTargetPlan>,
    #[serde(default)]
    pub unique_ligand_ids: Vec<String>,
    pub total_targets: usize,
    pub total_unique_ligands: usize,
    pub total_pairs: usize,
    pub duplicate_assignments_removed: usize,
    #[serde(default)]
    pub unused_set_ids: Vec<String>,
    #[serde(default)]
    pub review_target_count: usize,
    #[serde(default)]
    pub errors: Vec<CampaignDiagnostic>,
    #[serde(default)]
    pub warnings: Vec<CampaignDiagnostic>,
    pub ready: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn campaign_proto_types_serde_round_trip() {
        let spec = CampaignSpec {
            schema_version: CAMPAIGN_SCHEMA_VERSION,
            campaign_id: "camp_001".to_string(),
            name: "Kinase Selectivity Panel".to_string(),
            protein_groups: vec![ProteinGroup {
                group_id: "grp_kinases".to_string(),
                name: "Kinases".to_string(),
                complex_ids: vec!["4AJP".to_string(), "6ULB".to_string()],
                color_hex: Some("#0b63ce".to_string()),
            }],
            ligand_sets: vec![
                LigandSet {
                    set_id: "set_file_panel".to_string(),
                    name: "panel_a.sdf".to_string(),
                    origin: LigandSetOrigin::File {
                        source_file: "panel_a.sdf".to_string(),
                    },
                    ligand_ids: vec!["L1".to_string(), "L2".to_string()],
                },
                LigandSet {
                    set_id: "set_manual".to_string(),
                    name: "Controls".to_string(),
                    origin: LigandSetOrigin::Manual,
                    ligand_ids: vec!["L3".to_string()],
                },
            ],
            assignments: vec![
                CampaignAssignment {
                    set_id: "set_file_panel".to_string(),
                    targets: TargetSelector::ProteinGroup {
                        group_id: "grp_kinases".to_string(),
                    },
                },
                CampaignAssignment {
                    set_id: "set_manual".to_string(),
                    targets: TargetSelector::ComplexIds {
                        complex_ids: vec!["4AJP".to_string()],
                    },
                },
            ],
            enforce_explicit_apo_box: true,
            output: Some(CampaignOutputConfig {
                enabled: true,
                output_dir: "D:/Results".to_string(),
                folder_name: "kinase_panel".to_string(),
                visual_top_k: 3,
                ..CampaignOutputConfig::default()
            }),
        };

        let json = serde_json::to_string(&spec).expect("serialize CampaignSpec");
        let decoded: CampaignSpec = serde_json::from_str(&json).expect("deserialize CampaignSpec");
        assert_eq!(decoded, spec);

        let plan = ResolvedMatrixPlan {
            campaign_id: "camp_001".to_string(),
            campaign_sha256: "abc123".to_string(),
            targets: vec![ResolvedTargetPlan {
                complex_id: "4AJP".to_string(),
                title: "4AJP".to_string(),
                has_crystal_ligand: true,
                box_mode: "auto".to_string(),
                box_source: "auto_ligand".to_string(),
                grid_box: GridBox::default(),
                box_volume_a3: 8000.0,
                ligand_ids: vec!["L1".to_string(), "L2".to_string(), "L3".to_string()],
                prep_differs_from_global: false,
                needs_review: false,
                review_reasons: Vec::new(),
            }],
            unique_ligand_ids: vec!["L1".to_string(), "L2".to_string(), "L3".to_string()],
            total_targets: 1,
            total_unique_ligands: 3,
            total_pairs: 3,
            duplicate_assignments_removed: 0,
            unused_set_ids: Vec::new(),
            review_target_count: 0,
            errors: Vec::new(),
            warnings: vec![CampaignDiagnostic {
                code: "CAMPAIGN_UNUSED_SET".to_string(),
                severity: CampaignDiagnosticSeverity::Warning,
                complex_id: None,
                set_id: Some("set_unused".to_string()),
                message: "Unused set".to_string(),
            }],
            ready: true,
        };
        let plan_json = serde_json::to_string(&plan).expect("serialize ResolvedMatrixPlan");
        let plan_back: ResolvedMatrixPlan =
            serde_json::from_str(&plan_json).expect("deserialize ResolvedMatrixPlan");
        assert_eq!(plan_back, plan);
    }
}
