use serde::{Deserialize, Serialize};

fn default_surface_probe() -> f32 {
    1.4
}

fn default_surface_resolution() -> f32 {
    0.35
}

fn default_surface_smooth_passes() -> u8 {
    6
}

fn default_superpose_prune() -> bool {
    true
}

fn default_superpose_prune_cutoff() -> f32 {
    2.0
}

/// Physical molecular surface definition (`SES` Connolly, `SAS` probe center, or `vdW` hard sphere).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceMode {
    #[default]
    Ses,
    Sas,
    Vdw,
}

/// Target geometry scope for pure-Rust molecular surface generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceScope {
    #[default]
    Receptor,
    Ligand,
}

/// Optional preset cutaway mode applied to the watertight molecular surface field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceCarveMode {
    #[default]
    None,
    Preset,
}

/// Request payload for pure-Rust molecular surface & Shrake-Rupley SASA computation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MolecularSurfaceRequest {
    pub complex_id: String,
    #[serde(default)]
    pub scope: SurfaceScope,
    #[serde(default)]
    pub mode: SurfaceMode,
    #[serde(default = "default_surface_probe")]
    pub probe_radius: f32,
    #[serde(default = "default_surface_resolution")]
    pub resolution: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chains: Option<Vec<String>>,
    #[serde(default)]
    pub carve_mode: SurfaceCarveMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub centered_ligand_coords: Option<Vec<[f32; 3]>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ligand_id: Option<String>,
    #[serde(default = "default_surface_smooth_passes")]
    pub smooth_passes: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_normal: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slice_center: Option<[f32; 3]>,
    #[serde(default)]
    pub slice_offset: f32,
    #[serde(default = "default_surface_slice_thickness")]
    pub slice_thickness: f32,
    #[serde(default)]
    pub slice_invert: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude_residues: Vec<String>,
}

fn default_surface_slice_thickness() -> f32 {
    14.0
}

impl Default for MolecularSurfaceRequest {
    fn default() -> Self {
        Self {
            complex_id: String::new(),
            scope: SurfaceScope::Receptor,
            mode: SurfaceMode::Ses,
            probe_radius: default_surface_probe(),
            resolution: default_surface_resolution(),
            chains: None,
            carve_mode: SurfaceCarveMode::None,
            centered_ligand_coords: None,
            ligand_id: None,
            smooth_passes: default_surface_smooth_passes(),
            slice_mode: None,
            slice_normal: None,
            slice_center: None,
            slice_offset: 0.0,
            slice_thickness: default_surface_slice_thickness(),
            slice_invert: false,
            exclude_residues: Vec::new(),
        }
    }
}

/// Exact Shrake-Rupley SASA and ligand-clearance diagnostics returned alongside a `MeshChunk`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceSasaMetrics {
    pub mode: SurfaceMode,
    pub probe_radius_angstrom: f32,
    pub grid_spacing_angstrom: f32,
    pub total_sasa_angstrom2: f32,
    pub polar_sasa_angstrom2: f32,
    pub apolar_sasa_angstrom2: f32,
    pub buried_sasa_angstrom2: f32,
    pub mesh_area_angstrom2: f32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_ligand_clearance_angstrom: Option<f32>,
    pub clashing_ligand_atoms: u32,
    pub compute_ms: u32,
}

/// Secondary structure assignment for a sequence residue.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SecondaryStructureKind {
    Helix,
    Sheet,
    #[default]
    Coil,
}

/// Origin category for an atom selected in sequence or 3D measurement workflows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtomSourceKind {
    #[default]
    #[serde(alias = "protein")]
    Receptor,
    #[serde(alias = "pose", alias = "docked_ligand", alias = "docked-ligand")]
    Ligand,
    #[serde(rename = "crystal-ligand", alias = "crystal_ligand", alias = "crystal")]
    CrystalLigand,
    #[serde(alias = "ion", alias = "cofactor")]
    Metal,
}

/// Supported geometric measurement kinds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeasurementKind {
    #[default]
    Distance,
    Angle,
}

/// Single polymer residue summary synchronized between sequence strip and 3D Mol* view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceResidue {
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: String,
    pub res_name: String,
    pub code1: String,
    #[serde(default)]
    pub ss: SecondaryStructureKind,
    #[serde(default)]
    pub is_pocket: bool,
    #[serde(default)]
    pub atom_count: usize,
    #[serde(default)]
    pub ca_coords: Option<[f32; 3]>,
}

/// Polymer chain sequence summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SequenceChain {
    pub chain_id: String,
    pub residue_count: usize,
    #[serde(default)]
    pub residues: Vec<SequenceResidue>,
}

/// Selectable atom entry in crystal Angstrom coordinates for manual or 3D-picked geometry measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectableAtom {
    pub atom_key: String,
    pub label: String,
    pub source: AtomSourceKind,
    pub chain: String,
    pub res_seq: i32,
    pub res_name: String,
    pub atom_name: String,
    pub elem: String,
    pub coords: [f32; 3],
}

/// Complete extracted sequence, pocket flags, and selectable atoms for a complex.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplexSequenceReport {
    pub complex_id: String,
    pub total_residues: usize,
    pub pocket_residue_count: usize,
    #[serde(default)]
    pub chains: Vec<SequenceChain>,
    #[serde(default)]
    pub selectable_atoms: Vec<SelectableAtom>,
}

/// Selector identifying a receptor, ligand, crystal reference ligand, or metal atom for geometric measurement.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AtomSelector {
    #[serde(default)]
    pub source: AtomSourceKind,
    #[serde(default)]
    pub chain: String,
    #[serde(default)]
    pub res_seq: i32,
    #[serde(default)]
    pub atom_name: String,
    #[serde(default)]
    pub res_name: Option<String>,
    #[serde(default, alias = "atom_id")]
    pub atom_index: Option<usize>,
    #[serde(default)]
    pub coords_override: Option<[f32; 3]>,
}

/// Request payload for deterministic distance (2-atom) or angle (3-atom) measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasureGeometryRequest {
    pub complex_id: String,
    pub kind: MeasurementKind,
    #[serde(default)]
    pub atoms: Vec<AtomSelector>,
    #[serde(default)]
    pub ligand_id: Option<String>,
    #[serde(default)]
    pub centered_ligand_coords: Option<Vec<f32>>,
}

/// Resolved atom with canonical label and crystal Angstrom coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedMeasurementAtom {
    pub label: String,
    pub source: AtomSourceKind,
    pub chain: String,
    pub res_seq: i32,
    pub res_name: String,
    pub atom_name: String,
    pub elem: String,
    pub coords: [f32; 3],
}

/// Deterministic geometric measurement result returned by Rust core/daemon/IPC.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeasurementResult {
    pub measurement_id: String,
    pub kind: MeasurementKind,
    pub value: f32,
    pub unit: String,
    pub label: String,
    #[serde(default)]
    pub atoms: Vec<ResolvedMeasurementAtom>,
}

/// Atom-selection strategy for rigid-body protein superposition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SuperposeMode {
    #[default]
    #[serde(rename = "ca_sequence")]
    CaSequence,
    #[serde(rename = "backbone")]
    Backbone,
    #[serde(rename = "pocket_5a")]
    Pocket5A,
}

/// Request payload for deterministic rigid-body structural superposition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperposeRequest {
    pub reference_id: String,
    pub mobile_id: String,
    #[serde(default)]
    pub reference_chain: Option<String>,
    #[serde(default)]
    pub mobile_chain: Option<String>,
    #[serde(default)]
    pub mode: SuperposeMode,
    #[serde(default = "default_superpose_prune")]
    pub iterative_prune: bool,
    #[serde(default = "default_superpose_prune_cutoff")]
    pub prune_cutoff_angstrom: f32,
    #[serde(default)]
    pub reference_ligand_id: Option<String>,
    #[serde(default)]
    pub reference_centered_ligand_coords: Option<Vec<f32>>,
}

impl Default for SuperposeRequest {
    fn default() -> Self {
        Self {
            reference_id: String::new(),
            mobile_id: String::new(),
            reference_chain: None,
            mobile_chain: None,
            mode: SuperposeMode::CaSequence,
            iterative_prune: default_superpose_prune(),
            prune_cutoff_angstrom: default_superpose_prune_cutoff(),
            reference_ligand_id: None,
            reference_centered_ligand_coords: None,
        }
    }
}

/// Sequence-paired residue correspondence produced by structural superposition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperposeResiduePair {
    pub ref_chain: String,
    pub ref_res_seq: i32,
    pub ref_ins_code: String,
    pub ref_res_name: String,
    pub ref_code1: String,
    pub mob_chain: String,
    pub mob_res_seq: i32,
    pub mob_ins_code: String,
    pub mob_res_name: String,
    pub mob_code1: String,
    pub ca_distance_angstrom: f32,
    pub included_in_fit: bool,
    pub identical: bool,
    pub ref_ca_coords: [f32; 3],
}

/// Rigid-body structural alignment metrics, residue pairs, and crystal-frame transformed PDB text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperposeResult {
    pub reference_id: String,
    pub mobile_id: String,
    pub reference_chain: String,
    pub mobile_chain: String,
    pub mode: SuperposeMode,
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
    pub rmsd_angstrom: f32,
    pub all_pairs_rmsd_angstrom: f32,
    pub tm_score: f32,
    pub seq_identity_pct: f32,
    pub aligned_residues: usize,
    pub pruned_residues: usize,
    pub fitted_atom_pairs: usize,
    pub ref_chain_length: usize,
    pub mob_chain_length: usize,
    pub iterative_prune: bool,
    pub prune_cutoff_angstrom: f32,
    pub pairs: Vec<SuperposeResiduePair>,
    pub aligned_pdb_text: String,
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Interaction classification used in the 2D protein-ligand interaction diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagramInteractionKind {
    HydrogenBond,
    SaltBridge,
    CationPi,
    PiPi,
    Hydrophobic,
    MetalCoordination,
    Disulfide,
    HalogenBond,
}

/// Physicochemical class of a receptor pocket residue node in the 2D diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagramResidueClass {
    Acidic,
    Basic,
    Polar,
    Hydrophobic,
    Metal,
}

/// Covalent bond order perceived in the ligand 2D projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagramBondOrder {
    Single,
    Double,
    Triple,
    Aromatic,
}

/// Projected 2D heavy atom node of the active ligand with 3D solvent exposure & ring flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramLigandAtom {
    pub index: usize,
    pub atom_name: String,
    pub elem: String,
    pub label: String,
    pub x: f32,
    pub y: f32,
    pub z_depth: f32,
    pub formal_charge: i8,
    pub solvent_exposure: f32,
    pub in_ring: bool,
    pub is_aromatic: bool,
    pub degree: u8,
}

/// Covalent ligand bond between heavy atom indices `a` and `b`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagramLigandBond {
    pub a: usize,
    pub b: usize,
    pub order: DiagramBondOrder,
    pub in_ring: bool,
    pub is_wedge: bool,
}

/// Perceived 5- or 6-membered ligand ring in 2D coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramLigandRing {
    #[serde(default)]
    pub atom_indices: Vec<usize>,
    pub cx: f32,
    pub cy: f32,
    pub radius: f32,
    pub is_aromatic: bool,
}

/// Side-chain or backbone atom node for a pocket residue's unfolded 2D chemical R-group skeleton.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramSidechainAtom {
    pub name: String,
    pub elem: String,
    pub label: String,
    pub x: f32,
    pub y: f32,
    pub formal_charge: i8,
    #[serde(default)]
    pub is_contact_atom: bool,
}

/// Covalent bond within a pocket residue's 2D R-group skeleton (index into `sidechain_atoms`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagramSidechainBond {
    pub a: usize,
    pub b: usize,
    pub order: DiagramBondOrder,
    #[serde(default)]
    pub in_ring: bool,
}

/// Pocket receptor residue node with Cα anchor, unfolded 2D R-group skeleton, and interacting tip in 2D space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramResidueNode {
    pub key: String,
    pub chain: String,
    pub res_seq: i32,
    pub ins_code: String,
    pub res_name: String,
    pub code1: String,
    pub res_class: DiagramResidueClass,
    pub is_backbone_contact: bool,
    pub ca_x: f32,
    pub ca_y: f32,
    pub tip_x: f32,
    pub tip_y: f32,
    pub tip_label: String,
    pub tip_elem: String,
    pub tip_charge: i8,
    pub angle_rad: f32,
    pub estimated_dg_kcal: f32,
    pub min_distance_angstrom: f32,
    #[serde(default)]
    pub sidechain_atoms: Vec<DiagramSidechainAtom>,
    #[serde(default)]
    pub sidechain_bonds: Vec<DiagramSidechainBond>,
    #[serde(default)]
    pub sidechain_rings: Vec<DiagramLigandRing>,
}

/// Non-covalent interaction edge connecting a residue node to a ligand atom or ring centroid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramContactEdge {
    pub id: String,
    pub kind: DiagramInteractionKind,
    pub residue_key: String,
    pub chain: String,
    pub res_seq: i32,
    pub res_name: String,
    pub protein_atom: String,
    pub ligand_atom: String,
    #[serde(default)]
    pub ligand_atom_index: Option<usize>,
    #[serde(default)]
    pub ligand_ring_index: Option<usize>,
    pub target_x: f32,
    pub target_y: f32,
    #[serde(default)]
    pub donor_is_ligand: Option<bool>,
    pub distance_angstrom: f32,
    pub estimated_dg_kcal: f32,
    #[serde(default)]
    pub protein_coords_3d: Option<[f32; 3]>,
    #[serde(default)]
    pub ligand_coords_3d: Option<[f32; 3]>,
}

/// Contiguous sequence ribbon cluster along a polymer chain around the binding pocket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagramRibbonSegment {
    pub chain: String,
    pub chain_index: usize,
    #[serde(default)]
    pub residue_keys: Vec<String>,
    pub start_res_seq: i32,
    pub end_res_seq: i32,
}

/// Sequence skip annotation (`from ⋯ to`) between adjacent ribbon segments on the same chain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramSequenceGap {
    pub chain: String,
    pub from_res_seq: i32,
    pub to_res_seq: i32,
    pub skipped_count: i32,
    pub x: f32,
    pub y: f32,
    pub label: String,
}

/// Non-covalent or disulfide link between two receptor pocket residues shown around the 2D pocket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramResidueLink {
    pub id: String,
    pub kind: DiagramInteractionKind,
    pub from_residue_key: String,
    pub to_residue_key: String,
    pub from_atom: String,
    pub to_atom: String,
    pub distance_angstrom: f32,
    #[serde(default)]
    pub is_backbone: bool,
}

/// Ligand atom contact anchored to a crystallographic structural bridging water.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramWaterLigandLink {
    pub ligand_atom: String,
    pub ligand_atom_index: usize,
    pub target_x: f32,
    pub target_y: f32,
    pub distance_angstrom: f32,
}

/// Protein residue contact anchored to a crystallographic structural bridging water.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramWaterProteinLink {
    pub residue_key: String,
    pub chain: String,
    pub res_seq: i32,
    pub res_name: String,
    pub protein_atom: String,
    pub distance_angstrom: f32,
}

/// Crystallographic water molecule bridging ligand and pocket receptor atoms in 3D/2D.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagramWaterBridge {
    pub key: String,
    pub chain: String,
    pub res_seq: i32,
    pub x: f32,
    pub y: f32,
    pub angle_rad: f32,
    #[serde(default)]
    pub ligand_contacts: Vec<DiagramWaterLigandLink>,
    #[serde(default)]
    pub protein_contacts: Vec<DiagramWaterProteinLink>,
    #[serde(default)]
    pub coords_3d: Option<[f32; 3]>,
}

/// Deterministic scientific 2D protein-ligand interaction diagram payload (pixel-free coordinates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InteractionDiagram2dReport {
    pub complex_id: String,
    pub ligand_res: String,
    pub ligand_name: String,
    pub total_estimated_dg_kcal: f32,
    pub ligand_bounds: [f32; 4],
    pub diagram_bounds: [f32; 4],
    #[serde(default)]
    pub ligand_atoms: Vec<DiagramLigandAtom>,
    #[serde(default)]
    pub ligand_bonds: Vec<DiagramLigandBond>,
    #[serde(default)]
    pub ligand_rings: Vec<DiagramLigandRing>,
    #[serde(default)]
    pub residues: Vec<DiagramResidueNode>,
    #[serde(default)]
    pub contacts: Vec<DiagramContactEdge>,
    #[serde(default)]
    pub ribbon_segments: Vec<DiagramRibbonSegment>,
    #[serde(default)]
    pub sequence_gaps: Vec<DiagramSequenceGap>,
    #[serde(default)]
    pub residue_links: Vec<DiagramResidueLink>,
    #[serde(default)]
    pub hidden_partner_count: u32,
    #[serde(default)]
    pub water_bridges: Vec<DiagramWaterBridge>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::docking::DockingProgressEvent;
    use crate::error::KiteErrorCode;

    #[test]
    fn sequence_and_measurement_proto_types_round_trip() {
        assert_eq!(KiteErrorCode::InvalidMeasurement.as_str(), "INVALID_MEASUREMENT");
        let cryst_src: AtomSourceKind =
            serde_json::from_str(r#""crystal-ligand""#).expect("crystal-ligand serde");
        assert_eq!(cryst_src, AtomSourceKind::CrystalLigand);

        let seq = ComplexSequenceReport {
            complex_id: "2HYY".to_string(),
            total_residues: 1,
            pocket_residue_count: 1,
            chains: vec![SequenceChain {
                chain_id: "A".to_string(),
                residue_count: 1,
                residues: vec![SequenceResidue {
                    chain: "A".to_string(),
                    res_seq: 318,
                    ins_code: " ".to_string(),
                    res_name: "MET".to_string(),
                    code1: "M".to_string(),
                    ss: SecondaryStructureKind::Sheet,
                    is_pocket: true,
                    atom_count: 8,
                    ca_coords: Some([20.0, 10.4, 9.2]),
                }],
            }],
            selectable_atoms: vec![SelectableAtom {
                atom_key: "receptor:A:318:N:0".to_string(),
                label: "MET A:318.N".to_string(),
                source: AtomSourceKind::Receptor,
                chain: "A".to_string(),
                res_seq: 318,
                res_name: "MET".to_string(),
                atom_name: "N".to_string(),
                elem: "N".to_string(),
                coords: [19.65, 9.67, 10.40],
            }],
        };
        assert_eq!(seq.clone().chains[0].residues[0].code1, "M");

        let req = MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "N".to_string(),
                    res_name: Some("MET".to_string()),
                    atom_index: None,
                    coords_override: None,
                },
                AtomSelector {
                    source: AtomSourceKind::Ligand,
                    chain: "A".to_string(),
                    res_seq: 600,
                    atom_name: "N3".to_string(),
                    res_name: Some("STI".to_string()),
                    atom_index: Some(4),
                    coords_override: None,
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        };
        assert_eq!(req.clone().atoms.len(), 2);

        let res = MeasurementResult {
            measurement_id: "dist_0001".to_string(),
            kind: MeasurementKind::Angle,
            value: 109.5,
            unit: "°".to_string(),
            label: "109.5°".to_string(),
            atoms: vec![ResolvedMeasurementAtom {
                label: "MET A:318.N".to_string(),
                source: AtomSourceKind::Receptor,
                chain: "A".to_string(),
                res_seq: 318,
                res_name: "MET".to_string(),
                atom_name: "N".to_string(),
                elem: "N".to_string(),
                coords: [19.65, 9.67, 10.40],
            }],
        };
        assert_eq!(res.clone().unit, "°");
    }

    #[test]
    fn interaction_diagram_2d_proto_types_round_trip() {
        let report = InteractionDiagram2dReport {
            complex_id: "2HYY".to_string(),
            ligand_res: "STI".to_string(),
            ligand_name: "Imatinib".to_string(),
            total_estimated_dg_kcal: -3.1,
            ligand_bounds: [-2.0, -1.5, 2.0, 1.5],
            diagram_bounds: [-6.0, -5.0, 6.0, 5.0],
            ligand_atoms: vec![DiagramLigandAtom {
                index: 0,
                atom_name: "O2".to_string(),
                elem: "O".to_string(),
                label: "OH".to_string(),
                x: 0.0,
                y: 0.0,
                z_depth: 0.4,
                formal_charge: 0,
                solvent_exposure: 0.15,
                in_ring: false,
                is_aromatic: false,
                degree: 1,
            }],
            ligand_bonds: vec![DiagramLigandBond {
                a: 0,
                b: 0,
                order: DiagramBondOrder::Single,
                in_ring: false,
                is_wedge: true,
            }],
            ligand_rings: vec![DiagramLigandRing {
                atom_indices: vec![0],
                cx: 0.0,
                cy: 0.0,
                radius: 1.4,
                is_aromatic: true,
            }],
            residues: vec![DiagramResidueNode {
                key: "A:25".to_string(),
                chain: "A".to_string(),
                res_seq: 25,
                ins_code: String::new(),
                res_name: "ASP".to_string(),
                code1: "D".to_string(),
                res_class: DiagramResidueClass::Acidic,
                is_backbone_contact: false,
                ca_x: -3.2,
                ca_y: -3.0,
                tip_x: -1.8,
                tip_y: -1.6,
                tip_label: "O".to_string(),
                tip_elem: "O".to_string(),
                tip_charge: -1,
                angle_rad: -2.4,
                estimated_dg_kcal: -3.1,
                min_distance_angstrom: 2.74,
                sidechain_atoms: vec![
                    DiagramSidechainAtom {
                        name: "CA".to_string(),
                        elem: "C".to_string(),
                        label: String::new(),
                        x: -3.2,
                        y: -3.0,
                        formal_charge: 0,
                        is_contact_atom: false,
                    },
                    DiagramSidechainAtom {
                        name: "OD1".to_string(),
                        elem: "O".to_string(),
                        label: "O".to_string(),
                        x: -1.8,
                        y: -1.6,
                        formal_charge: 0,
                        is_contact_atom: true,
                    },
                ],
                sidechain_bonds: vec![DiagramSidechainBond {
                    a: 0,
                    b: 1,
                    order: DiagramBondOrder::Double,
                    in_ring: false,
                }],
                sidechain_rings: Vec::new(),
            }],
            contacts: vec![DiagramContactEdge {
                id: "hb_0".to_string(),
                kind: DiagramInteractionKind::HydrogenBond,
                residue_key: "A:25".to_string(),
                chain: "A".to_string(),
                res_seq: 25,
                res_name: "ASP".to_string(),
                protein_atom: "OD1".to_string(),
                ligand_atom: "O2".to_string(),
                ligand_atom_index: Some(0),
                ligand_ring_index: None,
                target_x: 0.0,
                target_y: 0.0,
                donor_is_ligand: Some(true),
                distance_angstrom: 2.74,
                estimated_dg_kcal: -3.1,
                protein_coords_3d: Some([-1.0, 0.5, 2.0]),
                ligand_coords_3d: Some([0.2, 0.1, 1.5]),
            }],
            ribbon_segments: vec![DiagramRibbonSegment {
                chain: "A".to_string(),
                chain_index: 0,
                residue_keys: vec!["A:25".to_string()],
                start_res_seq: 25,
                end_res_seq: 25,
            }],
            sequence_gaps: vec![DiagramSequenceGap {
                chain: "A".to_string(),
                from_res_seq: 29,
                to_res_seq: 82,
                skipped_count: 52,
                x: 0.0,
                y: 4.0,
                label: "29 ⋯ 82".to_string(),
            }],
            residue_links: vec![DiagramResidueLink {
                id: "rl_0".to_string(),
                kind: DiagramInteractionKind::HydrogenBond,
                from_residue_key: "A:25".to_string(),
                to_residue_key: "B:25".to_string(),
                from_atom: "OD1".to_string(),
                to_atom: "OD1".to_string(),
                distance_angstrom: 2.98,
                is_backbone: false,
            }],
            hidden_partner_count: 6,
            water_bridges: vec![DiagramWaterBridge {
                key: "B:308".to_string(),
                chain: "B".to_string(),
                res_seq: 308,
                x: 0.2,
                y: 3.1,
                angle_rad: 1.5,
                ligand_contacts: vec![DiagramWaterLigandLink {
                    ligand_atom: "O1".to_string(),
                    ligand_atom_index: 0,
                    target_x: 0.0,
                    target_y: 0.0,
                    distance_angstrom: 2.68,
                }],
                protein_contacts: vec![DiagramWaterProteinLink {
                    residue_key: "A:50".to_string(),
                    chain: "A".to_string(),
                    res_seq: 50,
                    res_name: "ILE".to_string(),
                    protein_atom: "N".to_string(),
                    distance_angstrom: 3.11,
                }],
                coords_3d: Some([0.4, 2.0, -1.1]),
            }],
        };

        assert_eq!(report.clone().residues[0].code1, "D");
        assert_eq!(report.contacts[0].kind, DiagramInteractionKind::HydrogenBond);
        assert_eq!(report.residue_links[0].distance_angstrom, 2.98);
        assert_eq!(report.water_bridges[0].key, "B:308");
        assert_eq!(report.hidden_partner_count, 6);
        assert_eq!(report.ligand_bonds[0].order, DiagramBondOrder::Single);
        assert_eq!(report.residues[0].res_class, DiagramResidueClass::Acidic);
    }

    #[test]
    fn superpose_proto_types_construct_and_clone() {
        assert_eq!(KiteErrorCode::InvalidSuperpose.as_str(), "INVALID_SUPERPOSE");
        assert_eq!(SuperposeMode::default(), SuperposeMode::CaSequence);
        assert_ne!(SuperposeMode::Backbone, SuperposeMode::Pocket5A);

        let req = SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: "2HYY".to_string(),
            mode: SuperposeMode::Pocket5A,
            ..Default::default()
        };
        assert!(req.iterative_prune);
        assert_eq!(req.prune_cutoff_angstrom, 2.0);
        assert_eq!(req.clone().mode, SuperposeMode::Pocket5A);

        let pair = SuperposeResiduePair {
            ref_chain: "A".to_string(),
            ref_res_seq: 118,
            ref_ins_code: " ".to_string(),
            ref_res_name: "MET".to_string(),
            ref_code1: "M".to_string(),
            mob_chain: "A".to_string(),
            mob_res_seq: 25,
            mob_ins_code: " ".to_string(),
            mob_res_name: "ASP".to_string(),
            mob_code1: "D".to_string(),
            ca_distance_angstrom: 1.25,
            included_in_fit: true,
            identical: false,
            ref_ca_coords: [10.0, -5.0, 2.5],
        };
        let res = SuperposeResult {
            reference_id: "3HTB".to_string(),
            mobile_id: "2HYY".to_string(),
            reference_chain: "A".to_string(),
            mobile_chain: "A".to_string(),
            mode: SuperposeMode::CaSequence,
            rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation: [0.0, 0.0, 0.0],
            rmsd_angstrom: 1.25,
            all_pairs_rmsd_angstrom: 1.25,
            tm_score: 0.72,
            seq_identity_pct: 40.0,
            aligned_residues: 1,
            pruned_residues: 0,
            fitted_atom_pairs: 1,
            ref_chain_length: 1,
            mob_chain_length: 1,
            iterative_prune: true,
            prune_cutoff_angstrom: 2.0,
            pairs: vec![pair],
            aligned_pdb_text: "END\n".to_string(),
            warnings: Vec::new(),
        };
        assert_eq!(res.clone().pairs.len(), 1);

        let dp = DockingProgressEvent {
            percent: 62,
            stage: "Scoring poses with three CNNs".to_string(),
            elapsed_ms: 2500,
            detail: Some("CUDA unavailable".to_string()),
        };
        assert_eq!(dp.clone().percent, 62);
    }
}
