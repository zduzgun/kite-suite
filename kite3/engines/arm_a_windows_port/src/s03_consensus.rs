#![allow(non_snake_case)]
//! Strategy S03: Cross-Branch / Independent-Start-Group Basin Consensus Selector Prototype (v2).
//!
//! Mathematical formulation (Codex R5 S03 Specification):
//!   S_new(j) = S_current(j) - beta * C(j)
//!   C(j) = [ sum_{b=1..B} w_b * I( min_{x in G_b} d_sym(x_j, x) < delta ) ] / [ sum_{b=1..B} w_b ]
//!
//! Key Invariants & v2 Remediations (Codex 09:47 Independent Review):
//! 1. Baseline Preservation: `S_current(j)` is the incumbent B0 selector score (including legacy
//!    center prior `E_c(d)`). S03 is NEVER combined with Aday01 (`E_b(X)`).
//! 2. Zero-Weight No-Op Proof: In incumbent `calibrated_weights.json`, `w_cluster_pop == 0.0`,
//!    `w_track_consensus == 0.0`, and `w_basin_flatness == 0.0`. Passing `walker_basin_coords`
//!    or `track_lbfgs_coords` into `StrategyB` without a new rule is a mathematical no-op (`dS = 0`).
//! 3. Start-Group Duplicate & Provenance Gate (`S03-A01`):
//!    - Empty or whitespace-only `group_id` or `branch_family` is rejected (`Err`).
//!    - Cross-group `group_id` uniqueness is strictly enforced at the entry of
//!      `evaluate_s03_consensus_pool`: duplicating a start group (e.g. `[group("A"), group("B"), group("B")]`)
//!      returns `Err` immediately (`S03-A01 DuplicateStartGroupId`) so duplicate group entries can never
//!      inflate `C(j)` from `1/2` to `2/3` or flip pose selection.
//!    - When `StartGroupProvenanceMetadata` is attached (required when `provenance_status == VerifiedPreNmsStartGroupArchives`),
//!      `run_id`, `ligand_topology_sha256`, unique `(branch_id, start_group_id)`, and disjoint
//!      `trajectory_ids` across distinct start groups are strictly validated.
//! 4. Upfront Atom-Count, Finite-Coordinate & Non-Empty Group Gate Before Any Pruning (`S03-A02`):
//!    - Every candidate pose and every member pose in every `IndependentStartGroup` is validated for
//!      `pose.len() == metric.num_atoms` and finite `[x, y, z]` coordinates at the very start of
//!      `evaluate_s03_consensus_pool`, BEFORE computing centroids or running the Cauchy-Schwarz
//!      centroid lower-bound prefilter (`||c_j - c||_2 >= delta`).
//!    - Empty `start_groups` or any group with `member_poses.is_empty()` is rejected (`Err`).
//! 5. No Silent Error Suppression in `d_sym` Chemistry-Checked Mode (`S03-A03`):
//!    - `SymmetryAwareReceptorFrameMetric` explicitly separates `SymmetryMetricMode::ChemistryCheckedTopology`
//!      (constructed via `from_ligand_topology`) from `SymmetryMetricMode::SyntheticExplicitPermutationTable`
//!      (constructed via `from_explicit_automorphisms` for synthetic permutation-table tests only).
//!    - In `ChemistryCheckedTopology` mode, `d_sym` delegates to
//!      `crate::io::compute_strict_symmetry_rmsd_with_cap` and propagates any `StrictRmsdError`
//!      (`StereochemistryMismatch`, `NoGraphIsomorphism`, `AtomCountMismatch`, `BondCountMismatch`,
//!      `FormalChargeMismatch`, `NaNCoordinate`, `MappingCapExceeded`) as `Err(...)` without ever
//!      falling back to identity RMSD.
//! 6. Fail-Closed Provenance on Historical Post-NMS Pools (`S03-A04`):
//!    - If pre-NMS start-group basin archives (`G_b`) were not saved in a historical `result.json`
//!      or `.sdf` artifact, S03 reports `S03ProvenanceStatus::MissingPreNmsStartGroupArchivesFailClosed`
//!      and refuses to fabricate consensus votes by duplicating post-NMS Top-10 poses.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use serde::{Deserialize, Serialize};

use crate::io::MoleculeTopology;
use crate::manifold::{add3, dot3, scale3, sub3};
use crate::scoring::{PoolRerankerWeights, PoseRerankFeatures};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum S03ProvenanceStatus {
    VerifiedPreNmsStartGroupArchives,
    SyntheticUnitTestStartGroups,
    MissingPreNmsStartGroupArchivesFailClosed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymmetryMetricMode {
    /// Production chemistry- and 3D-stereochemistry-checked graph isomorphism mode
    /// backed by `MoleculeTopology` and `compute_strict_symmetry_rmsd_with_cap`.
    /// Propagates all `StrictRmsdError` variants as `Err` (never falls back to identity RMSD).
    ChemistryCheckedTopology,
    /// Synthetic explicit permutation-table mode for unit testing mathematical properties
    /// on toy coordinate fixtures without a full `MoleculeTopology`.
    SyntheticExplicitPermutationTable,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroWeightNoOpAuditResult {
    pub w_cluster_pop: f64,
    pub w_track_consensus: f64,
    pub w_basin_flatness: f64,
    pub archive_consensus_weights_exact_zero: bool,
    pub all_three_weights_exact_zero: bool,
    pub max_abs_score_diff_under_archive_injection: f64,
    pub max_abs_score_diff_under_arbitrary_archive_injection: f64,
}

/// Proves that under incumbent `PoolRerankerWeights`, injecting arbitrary `cluster_pop_log`
/// and `dual_track_consensus` values (the exact two features populated by `walker_basin_coords`
/// and `track_lbfgs_coords`) produces exact zero score change, and also checks `w_basin_flatness`.
pub fn verify_r3_calibrated_weights_consensus_noop(
    weights: &PoolRerankerWeights,
    sample_features: &[PoseRerankFeatures],
) -> ZeroWeightNoOpAuditResult {
    let archive_zero = weights.w_cluster_pop == 0.0 && weights.w_track_consensus == 0.0;
    let all_zero = archive_zero && weights.w_basin_flatness == 0.0;

    let mut max_diff_archive = 0.0_f64;
    let mut max_diff_all_three = 0.0_f64;
    for f in sample_features {
        let s_orig = f.score(weights);
        let mut f_arch = f.clone();
        f_arch.cluster_pop_log = 9.87654321;
        f_arch.dual_track_consensus = 4.5;
        let s_arch = f_arch.score(weights);
        max_diff_archive = max_diff_archive.max((s_arch - s_orig).abs());

        let mut f_mod = f_arch;
        f_mod.basin_flatness = 0.912345;
        let s_mod = f_mod.score(weights);
        max_diff_all_three = max_diff_all_three.max((s_mod - s_orig).abs());
    }

    ZeroWeightNoOpAuditResult {
        w_cluster_pop: weights.w_cluster_pop,
        w_track_consensus: weights.w_track_consensus,
        w_basin_flatness: weights.w_basin_flatness,
        archive_consensus_weights_exact_zero: archive_zero,
        all_three_weights_exact_zero: all_zero,
        max_abs_score_diff_under_archive_injection: max_diff_archive,
        max_abs_score_diff_under_arbitrary_archive_injection: max_diff_all_three,
    }
}

/// Validates that a pose has exactly `expected_num_atoms` coordinates and every coordinate is finite.
#[inline]
pub fn validate_pose_atom_count_and_finiteness(
    pose: &[[f64; 3]],
    expected_num_atoms: usize,
    context_label: &str,
) -> Result<(), String> {
    if expected_num_atoms == 0 {
        return Err(format!(
            "S03-A02 InvalidMetricAtomCount ({}): expected_num_atoms must be > 0",
            context_label
        ));
    }
    if pose.len() != expected_num_atoms {
        return Err(format!(
            "S03-A02 PoseAtomCountMismatch ({}): expected {} heavy atoms, got {}",
            context_label,
            expected_num_atoms,
            pose.len()
        ));
    }
    for (atom_i, pt) in pose.iter().enumerate() {
        if !pt[0].is_finite() || !pt[1].is_finite() || !pt[2].is_finite() {
            return Err(format!(
                "S03-A02 NonFiniteCoordinate ({}): atom {} has non-finite coordinate [{}, {}, {}]",
                context_label, atom_i, pt[0], pt[1], pt[2]
            ));
        }
    }
    Ok(())
}

/// Receptor-frame unaligned symmetry-aware heavy-atom RMSD evaluator `d_sym(x_a, x_b)`.
///
/// Explicitly distinguishes:
/// 1. `SymmetryMetricMode::ChemistryCheckedTopology` (created via `from_ligand_topology`), which
///    calls `crate::io::compute_strict_symmetry_rmsd_with_cap` and propagates all chemical,
///    graph-isomorphism, stereochemical (R/S, E/Z, coupled ring), and search-cap errors as `Err`
///    without ever falling back to identity RMSD.
/// 2. `SymmetryMetricMode::SyntheticExplicitPermutationTable` (created via `from_explicit_automorphisms`),
///    used only for synthetic permutation-table unit tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymmetryAwareReceptorFrameMetric {
    pub num_atoms: usize,
    pub evaluation_mode: SymmetryMetricMode,
    pub automorphisms: Vec<Vec<usize>>,
    pub max_branch_and_bound_nodes: usize,
    #[serde(skip)]
    pub ligand_topology: Option<MoleculeTopology>,
}

impl SymmetryAwareReceptorFrameMetric {
    pub fn from_ligand_topology(ligand: &MoleculeTopology) -> Result<Self, String> {
        Self::from_ligand_topology_with_cap(ligand, 1_000_000)
    }

    pub fn from_ligand_topology_with_cap(
        ligand: &MoleculeTopology,
        max_branch_and_bound_nodes: usize,
    ) -> Result<Self, String> {
        let n = ligand.num_atoms();
        if n == 0 {
            return Err("SymmetryAwareReceptorFrameMetric: ligand has 0 heavy atoms".to_string());
        }
        if max_branch_and_bound_nodes == 0 {
            return Err(
                "SymmetryAwareReceptorFrameMetric: max_branch_and_bound_nodes must be > 0"
                    .to_string(),
            );
        }
        let id_perm: Vec<usize> = (0..n).collect();
        Ok(Self {
            num_atoms: n,
            evaluation_mode: SymmetryMetricMode::ChemistryCheckedTopology,
            automorphisms: vec![id_perm],
            max_branch_and_bound_nodes,
            ligand_topology: Some(ligand.clone()),
        })
    }

    pub fn from_explicit_automorphisms(
        num_atoms: usize,
        automorphisms: Vec<Vec<usize>>,
    ) -> Result<Self, String> {
        if num_atoms == 0 {
            return Err("num_atoms must be > 0".to_string());
        }
        if automorphisms.is_empty() {
            return Err("automorphisms must not be empty".to_string());
        }
        for (idx, perm) in automorphisms.iter().enumerate() {
            if perm.len() != num_atoms {
                return Err(format!(
                    "Automorphism {} length {} != num_atoms {}",
                    idx,
                    perm.len(),
                    num_atoms
                ));
            }
            let mut seen = vec![false; num_atoms];
            for &p in perm {
                if p >= num_atoms || seen[p] {
                    return Err(format!(
                        "Automorphism {} is not a valid bijection on 0..{}",
                        idx, num_atoms
                    ));
                }
                seen[p] = true;
            }
        }
        Ok(Self {
            num_atoms,
            evaluation_mode: SymmetryMetricMode::SyntheticExplicitPermutationTable,
            automorphisms,
            max_branch_and_bound_nodes: 0,
            ligand_topology: None,
        })
    }

    pub fn validate_internal(&self) -> Result<(), String> {
        if self.num_atoms == 0 {
            return Err("SymmetryAwareReceptorFrameMetric: num_atoms must be > 0".to_string());
        }
        match self.evaluation_mode {
            SymmetryMetricMode::ChemistryCheckedTopology => {
                let topo = self.ligand_topology.as_ref().ok_or_else(|| {
                    "S03-A03 ChemistryCheckedTopology metric is missing ligand_topology".to_string()
                })?;
                if topo.num_atoms() != self.num_atoms {
                    return Err(format!(
                        "S03-A03 ChemistryCheckedTopology atom count mismatch: metric.num_atoms={} != topo.num_atoms()={}",
                        self.num_atoms,
                        topo.num_atoms()
                    ));
                }
                if self.max_branch_and_bound_nodes == 0 {
                    return Err(
                        "S03-A03 ChemistryCheckedTopology max_branch_and_bound_nodes must be > 0"
                            .to_string(),
                    );
                }
            }
            SymmetryMetricMode::SyntheticExplicitPermutationTable => {
                if self.automorphisms.is_empty() {
                    return Err(
                        "SyntheticExplicitPermutationTable metric has empty automorphisms"
                            .to_string(),
                    );
                }
                for (idx, perm) in self.automorphisms.iter().enumerate() {
                    if perm.len() != self.num_atoms {
                        return Err(format!(
                            "Automorphism {} length {} != num_atoms {}",
                            idx,
                            perm.len(),
                            self.num_atoms
                        ));
                    }
                    let mut seen = vec![false; self.num_atoms];
                    for &p in perm {
                        if p >= self.num_atoms || seen[p] {
                            return Err(format!(
                                "Automorphism {} is not a valid bijection on 0..{}",
                                idx, self.num_atoms
                            ));
                        }
                        seen[p] = true;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    pub fn compute_centroid(pose: &[[f64; 3]]) -> Result<[f64; 3], String> {
        if pose.is_empty() {
            return Err("Pose has 0 coordinates".to_string());
        }
        let inv_n = 1.0 / (pose.len() as f64);
        let mut c = [0.0_f64; 3];
        for (i, &p) in pose.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(format!("Non-finite coordinate at atom {}", i));
            }
            c = add3(c, p);
        }
        Ok(scale3(c, inv_n))
    }

    /// Exact unaligned receptor-frame symmetry-aware RMSD:
    ///   d_sym(a, b) = min_{pi in Aut(G)} sqrt( (1/N) sum_{i=1..N} ||a_i - b_{pi(i)}||_2^2 )
    ///
    /// In `ChemistryCheckedTopology` mode (`from_ligand_topology`), delegates directly to
    /// `crate::io::compute_strict_symmetry_rmsd_with_cap` and propagates any `StrictRmsdError`
    /// (`StereochemistryMismatch`, `NoGraphIsomorphism`, `MappingCapExceeded`, etc.) as `Err`
    /// without ever falling back to identity RMSD (`S03-A03`).
    pub fn d_sym(&self, pose_a: &[[f64; 3]], pose_b: &[[f64; 3]]) -> Result<f64, String> {
        self.validate_internal()?;
        validate_pose_atom_count_and_finiteness(pose_a, self.num_atoms, "d_sym(pose_a)")?;
        validate_pose_atom_count_and_finiteness(pose_b, self.num_atoms, "d_sym(pose_b)")?;

        match self.evaluation_mode {
            SymmetryMetricMode::ChemistryCheckedTopology => {
                let topo = self.ligand_topology.as_ref().ok_or_else(|| {
                    "S03-A03 ChemistryCheckedTopology metric is missing ligand_topology".to_string()
                })?;
                let strict_rmsd = crate::io::compute_strict_symmetry_rmsd_with_cap(
                    pose_a,
                    topo,
                    pose_b,
                    topo,
                    self.max_branch_and_bound_nodes,
                )
                .map_err(|e| {
                    format!(
                        "S03-A03 StrictSymmetryRmsdError({}): {:?}",
                        e.status_code(),
                        e
                    )
                })?;
                if !strict_rmsd.is_finite() || strict_rmsd < 0.0 {
                    return Err(format!(
                        "S03-A03 StrictSymmetryRmsdNonFinite: got {}",
                        strict_rmsd
                    ));
                }
                Ok(strict_rmsd)
            }
            SymmetryMetricMode::SyntheticExplicitPermutationTable => {
                let inv_n = 1.0 / (self.num_atoms as f64);
                let mut best_msd = f64::INFINITY;

                for perm in &self.automorphisms {
                    let mut sum_sq = 0.0_f64;
                    for i in 0..self.num_atoms {
                        let d = sub3(pose_a[i], pose_b[perm[i]]);
                        sum_sq += dot3(d, d);
                        // Branch-and-bound early exit if partial sum_sq already exceeds best_msd * N
                        if sum_sq * inv_n >= best_msd {
                            break;
                        }
                    }
                    let msd = sum_sq * inv_n;
                    if msd < best_msd {
                        best_msd = msd;
                    }
                }
                if !best_msd.is_finite() {
                    return Err("S03-A03 Non-finite MSD in explicit permutation table".to_string());
                }
                Ok(best_msd.max(0.0).sqrt())
            }
        }
    }

    /// Direct (identity-permutation) unaligned RMSD without symmetry automorphisms, for diagnostic comparison only.
    pub fn d_direct_identity(&self, pose_a: &[[f64; 3]], pose_b: &[[f64; 3]]) -> Result<f64, String> {
        validate_pose_atom_count_and_finiteness(pose_a, self.num_atoms, "d_direct_identity(pose_a)")?;
        validate_pose_atom_count_and_finiteness(pose_b, self.num_atoms, "d_direct_identity(pose_b)")?;
        let inv_n = 1.0 / (self.num_atoms as f64);
        let mut sum_sq = 0.0_f64;
        for i in 0..self.num_atoms {
            let d = sub3(pose_a[i], pose_b[i]);
            sum_sq += dot3(d, d);
        }
        Ok((sum_sq * inv_n).sqrt())
    }
}

/// Optional/verifiable runtime provenance metadata attached to an `IndependentStartGroup` (`S03-A01`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartGroupProvenanceMetadata {
    pub run_id: String,
    pub seed_id: u64,
    pub branch_id: String,
    pub start_group_id: String,
    pub walker_ids: Vec<String>,
    pub trajectory_ids: Vec<String>,
    pub ligand_topology_sha256: String,
}

/// Represents a single independent search start group `G_b` (e.g. Track-1A Clique, Track-1B Annealed,
/// Track-1G Groove, Track-2A Canonical Clique, Track-2B Canonical Annealed).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndependentStartGroup {
    pub group_id: String,
    pub branch_family: String,
    pub weight_wb: f64,
    pub member_poses: Vec<Vec<[f64; 3]>>,
}

/// Extended start-group wrapper carrying explicit runtime provenance (`S03-A01` & Section 5).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifiedStartGroupWithProvenance {
    pub group: IndependentStartGroup,
    pub provenance: StartGroupProvenanceMetadata,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S03ConsensusConfig {
    /// Consensus bonus weight `beta >= 0.0` in `S_new(j) = S_current(j) - beta * C(j)`.
    pub beta: f64,
    /// Distance threshold `delta > 0.0` (in Angstroms) for basin agreement `d_sym(x_j, x) < delta`.
    pub delta_angstrom: f64,
    /// Whether to apply the exact O(1) Cauchy-Schwarz centroid lower-bound prefilter `||c_j - c||_2 >= delta`.
    pub use_centroid_lower_bound_prefilter: bool,
    /// Optional intra-group duplicate collapse threshold (in Angstroms) before voting.
    pub intra_group_dedup_rmsd_A: f64,
}

impl S03ConsensusConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(format!(
                "S03ConsensusConfig: beta must be finite and >= 0, got {}",
                self.beta
            ));
        }
        if !self.delta_angstrom.is_finite() || self.delta_angstrom <= 0.0 {
            return Err(format!(
                "S03ConsensusConfig: delta_angstrom must be finite and > 0, got {}",
                self.delta_angstrom
            ));
        }
        if !self.intra_group_dedup_rmsd_A.is_finite() || self.intra_group_dedup_rmsd_A < 0.0 {
            return Err(format!(
                "S03ConsensusConfig: intra_group_dedup_rmsd_A must be finite and >= 0, got {}",
                self.intra_group_dedup_rmsd_A
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S03CandidateConsensusAudit {
    pub candidate_idx: usize,
    pub s_current_b0: f64,
    pub consensus_fraction_c: f64,
    pub s_new_s03: f64,
    pub group_votes_binary: Vec<bool>,
    pub group_min_d_sym_A: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S03EvaluationTelemetry {
    pub evaluation_mode: SymmetryMetricMode,
    pub n_candidates_p: usize,
    pub n_start_groups_b: usize,
    pub total_raw_group_poses: usize,
    pub total_dedup_group_poses: usize,
    pub num_heavy_atoms_n: usize,
    pub explicit_automorphism_table_size: usize,
    pub strict_chemistry_isomorphism_calls: usize,
    pub explicit_permutation_table_calls: usize,
    pub total_candidate_group_pose_pairs: usize,
    pub centroid_prefilter_pruned_pairs: usize,
    pub early_exit_after_group_hit_pairs: usize,
    pub full_d_sym_evaluated_pairs: usize,
    pub wall_time_us: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct S03PoolConsensusResult {
    pub provenance_status: S03ProvenanceStatus,
    pub config: S03ConsensusConfig,
    pub b0_selected_idx: usize,
    pub s03_selected_idx: usize,
    pub selection_changed_from_b0: bool,
    pub candidates: Vec<S03CandidateConsensusAudit>,
    pub telemetry: S03EvaluationTelemetry,
}

/// Validates cross-group provenance metadata across a slice of `VerifiedStartGroupWithProvenance`
/// (`S03-A01`: unique `group_id`, unique `(branch_id, start_group_id)`, consistent `run_id` and
/// `ligand_topology_sha256`, non-empty and disjoint `trajectory_ids` across distinct start groups).
pub fn validate_start_groups_with_provenance(
    groups_with_prov: &[VerifiedStartGroupWithProvenance],
    expected_run_id: &str,
    expected_topology_sha256: &str,
) -> Result<Vec<IndependentStartGroup>, String> {
    if groups_with_prov.is_empty() {
        return Err("S03-A01 ProvenanceError: groups_with_prov is empty".to_string());
    }
    if expected_run_id.trim().is_empty() {
        return Err("S03-A01 ProvenanceError: expected_run_id is empty".to_string());
    }
    if expected_topology_sha256.len() != 64
        || !expected_topology_sha256
            .chars()
            .all(|c| c.is_ascii_hexdigit())
    {
        return Err(format!(
            "S03-A01 ProvenanceError: expected_topology_sha256 '{}' is not a valid 64-hex SHA256",
            expected_topology_sha256
        ));
    }

    let mut seen_group_ids = BTreeSet::new();
    let mut seen_branch_group_pairs = BTreeSet::new();
    let mut seen_trajectory_ids = BTreeSet::new();
    let mut out = Vec::with_capacity(groups_with_prov.len());

    for (idx, item) in groups_with_prov.iter().enumerate() {
        let g = &item.group;
        let p = &item.provenance;
        let gid = g.group_id.trim();
        let bf = g.branch_family.trim();
        if gid.is_empty() || bf.is_empty() {
            return Err(format!(
                "S03-A01 ProvenanceError: group[{}] has empty group_id or branch_family",
                idx
            ));
        }
        if p.start_group_id.trim() != gid {
            return Err(format!(
                "S03-A01 ProvenanceMismatch: group[{}] group_id '{}' != provenance.start_group_id '{}'",
                idx, gid, p.start_group_id
            ));
        }
        if p.run_id.trim() != expected_run_id.trim() {
            return Err(format!(
                "S03-A01 ProvenanceRunIdMismatch: group '{}' has run_id '{}' != expected '{}'",
                gid, p.run_id, expected_run_id
            ));
        }
        if p.ligand_topology_sha256.to_ascii_lowercase()
            != expected_topology_sha256.to_ascii_lowercase()
        {
            return Err(format!(
                "S03-A01 ProvenanceTopologyHashMismatch: group '{}' has ligand_topology_sha256 '{}' != expected '{}'",
                gid, p.ligand_topology_sha256, expected_topology_sha256
            ));
        }
        if p.branch_id.trim().is_empty() {
            return Err(format!(
                "S03-A01 ProvenanceError: group '{}' has empty branch_id",
                gid
            ));
        }
        if !seen_group_ids.insert(gid.to_string()) {
            return Err(format!(
                "S03-A01 DuplicateStartGroupId: group_id '{}' appears more than once",
                gid
            ));
        }
        let bg_key = (p.branch_id.trim().to_string(), gid.to_string());
        if !seen_branch_group_pairs.insert(bg_key) {
            return Err(format!(
                "S03-A01 DuplicateBranchStartGroupPair: ({}, {}) appears more than once",
                p.branch_id, gid
            ));
        }
        if p.trajectory_ids.is_empty() || p.walker_ids.is_empty() {
            return Err(format!(
                "S03-A01 ProvenanceError: group '{}' must declare non-empty walker_ids and trajectory_ids",
                gid
            ));
        }
        for tid in &p.trajectory_ids {
            let t_clean = tid.trim();
            if t_clean.is_empty() {
                return Err(format!(
                    "S03-A01 ProvenanceError: group '{}' contains an empty trajectory_id",
                    gid
                ));
            }
            if !seen_trajectory_ids.insert(t_clean.to_string()) {
                return Err(format!(
                    "S03-A01 CrossGroupDuplicateTrajectoryId: trajectory_id '{}' is shared across multiple start groups (violates independent start-group assumption)",
                    t_clean
                ));
            }
        }
        out.push(g.clone());
    }

    Ok(out)
}

/// Evaluates Strategy S03 consensus across `candidate_poses` given `start_groups`.
///
/// Enforces upfront fail-closed validation BEFORE any centroid computation or pruning:
/// - `S03-A01`: Non-empty `group_id` and `branch_family`, strictly unique `group_id` across all
///   `start_groups`, and finite `weight_wb > 0.0`.
/// - `S03-A02`: Every candidate pose and every member pose in every `start_group` must have
///   `pose.len() == metric.num_atoms` and all coordinates finite (`x.is_finite() && y.is_finite() && z.is_finite()`),
///   and every `start_group` must have `!member_poses.is_empty()`.
/// - `S03-A03`: In `ChemistryCheckedTopology` mode, `metric.d_sym` propagates all `StrictRmsdError`
///   variants as `Err` without silent fallback to identity RMSD.
pub fn evaluate_s03_consensus_pool(
    candidate_poses: &[Vec<[f64; 3]>],
    s_current_b0_scores: &[f64],
    start_groups: &[IndependentStartGroup],
    metric: &SymmetryAwareReceptorFrameMetric,
    config: &S03ConsensusConfig,
    provenance_status: S03ProvenanceStatus,
) -> Result<S03PoolConsensusResult, String> {
    let t0 = Instant::now();
    config.validate()?;
    metric.validate_internal()?;

    if provenance_status == S03ProvenanceStatus::MissingPreNmsStartGroupArchivesFailClosed {
        return Err(
            "S03 Fail-Closed Provenance Gate: pre-NMS start-group basin archives are missing; \
             refusing to fabricate consensus votes from post-NMS Top-10 poses"
                .to_string(),
        );
    }
    if candidate_poses.is_empty() {
        return Err("evaluate_s03_consensus_pool: candidate_poses is empty".to_string());
    }
    if candidate_poses.len() != s_current_b0_scores.len() {
        return Err(
            "evaluate_s03_consensus_pool: candidate_poses / s_current_b0_scores length mismatch"
                .to_string(),
        );
    }
    if start_groups.is_empty() {
        return Err("evaluate_s03_consensus_pool: start_groups is empty".to_string());
    }

    // =========================================================================
    // UPFRONT GATE 1 (S03-A02): Validate all candidate scores, atom counts, and
    // finite coordinates BEFORE computing centroids or pruning!
    // =========================================================================
    for (j, cand_pose) in candidate_poses.iter().enumerate() {
        if !s_current_b0_scores[j].is_finite() {
            return Err(format!(
                "S03-A02 NonFiniteCandidateScore: s_current_b0_scores[{}] = {}",
                j, s_current_b0_scores[j]
            ));
        }
        validate_pose_atom_count_and_finiteness(
            cand_pose,
            metric.num_atoms,
            &format!("candidate_poses[{}]", j),
        )?;
    }

    // =========================================================================
    // UPFRONT GATE 2 (S03-A01 & S03-A02): Validate start_group IDs (non-empty
    // and strictly unique across start_groups), branch_family, weights,
    // non-empty member_poses, and every member pose's atom count and finiteness
    // BEFORE computing centroids or running the centroid lower-bound prefilter!
    // =========================================================================
    let mut seen_group_ids: BTreeSet<String> = BTreeSet::new();
    let mut weight_sum = 0.0_f64;

    for (b_idx, g) in start_groups.iter().enumerate() {
        let gid_trimmed = g.group_id.trim();
        if gid_trimmed.is_empty() {
            return Err(format!(
                "S03-A01 EmptyStartGroupId: start_groups[{}] has empty or whitespace-only group_id",
                b_idx
            ));
        }
        let branch_trimmed = g.branch_family.trim();
        if branch_trimmed.is_empty() {
            return Err(format!(
                "S03-A01 EmptyBranchFamily: start_groups[{}] ('{}') has empty or whitespace-only branch_family",
                b_idx, gid_trimmed
            ));
        }
        if !seen_group_ids.insert(gid_trimmed.to_string()) {
            return Err(format!(
                "S03-A01 DuplicateStartGroupId: group_id '{}' appears more than once in start_groups (each independent start group may cast at most one vote)",
                gid_trimmed
            ));
        }
        if !g.weight_wb.is_finite() || g.weight_wb <= 0.0 {
            return Err(format!(
                "S03-A01 InvalidStartGroupWeight: group '{}' has invalid weight_wb={}",
                gid_trimmed, g.weight_wb
            ));
        }
        if g.member_poses.is_empty() {
            return Err(format!(
                "S03-A02 EmptyStartGroupMemberPoses: group '{}' has 0 member_poses",
                gid_trimmed
            ));
        }
        for (m_idx, member_pose) in g.member_poses.iter().enumerate() {
            validate_pose_atom_count_and_finiteness(
                member_pose,
                metric.num_atoms,
                &format!("start_groups[{}]('{}').member_poses[{}]", b_idx, gid_trimmed, m_idx),
            )?;
        }
        weight_sum += g.weight_wb;
    }

    let candidate_centroids: Vec<[f64; 3]> = candidate_poses
        .iter()
        .map(|p| SymmetryAwareReceptorFrameMetric::compute_centroid(p))
        .collect::<Result<Vec<_>, _>>()?;

    let mut total_raw_group_poses = 0_usize;
    let mut total_dedup_group_poses = 0_usize;
    let mut strict_chem_calls = 0_usize;
    let mut explicit_perm_calls = 0_usize;

    let mut dedup_groups: Vec<(Vec<Vec<[f64; 3]>>, Vec<[f64; 3]>)> =
        Vec::with_capacity(start_groups.len());

    for g in start_groups {
        total_raw_group_poses += g.member_poses.len();
        let mut kept_poses: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut kept_centroids: Vec<[f64; 3]> = Vec::new();
        for p in &g.member_poses {
            let c = SymmetryAwareReceptorFrameMetric::compute_centroid(p)?;
            if config.intra_group_dedup_rmsd_A > 0.0 {
                let mut is_dup = false;
                for (kp, kc) in kept_poses.iter().zip(kept_centroids.iter()) {
                    let dc = sub3(c, *kc);
                    if dot3(dc, dc)
                        < config.intra_group_dedup_rmsd_A * config.intra_group_dedup_rmsd_A
                    {
                        match metric.evaluation_mode {
                            SymmetryMetricMode::ChemistryCheckedTopology => {
                                strict_chem_calls += 1;
                            }
                            SymmetryMetricMode::SyntheticExplicitPermutationTable => {
                                explicit_perm_calls += 1;
                            }
                        }
                        if metric.d_sym(p, kp)? <= config.intra_group_dedup_rmsd_A {
                            is_dup = true;
                            break;
                        }
                    }
                }
                if !is_dup {
                    kept_poses.push(p.clone());
                    kept_centroids.push(c);
                }
            } else {
                kept_poses.push(p.clone());
                kept_centroids.push(c);
            }
        }
        total_dedup_group_poses += kept_poses.len();
        dedup_groups.push((kept_poses, kept_centroids));
    }

    let delta = config.delta_angstrom;
    let delta_sq = delta * delta;

    let mut total_pairs = 0_usize;
    let mut centroid_pruned = 0_usize;
    let mut full_evaluated = 0_usize;

    let mut candidates_out = Vec::with_capacity(candidate_poses.len());

    for (j, cand_pose) in candidate_poses.iter().enumerate() {
        let s_b0 = s_current_b0_scores[j];
        let cj = candidate_centroids[j];
        let mut weighted_votes = 0.0_f64;
        let mut group_votes = Vec::with_capacity(start_groups.len());
        let mut group_min_d = Vec::with_capacity(start_groups.len());

        for (b, g) in start_groups.iter().enumerate() {
            let (g_poses, g_cents) = &dedup_groups[b];
            let mut min_d = f64::INFINITY;
            let mut hit = false;

            for (x_pose, x_cent) in g_poses.iter().zip(g_cents.iter()) {
                total_pairs += 1;
                if config.use_centroid_lower_bound_prefilter {
                    let dc = sub3(cj, *x_cent);
                    let dc_sq = dot3(dc, dc);
                    if dc_sq >= delta_sq {
                        centroid_pruned += 1;
                        let lb = dc_sq.sqrt();
                        if lb < min_d {
                            min_d = lb;
                        }
                        continue;
                    }
                }
                full_evaluated += 1;
                match metric.evaluation_mode {
                    SymmetryMetricMode::ChemistryCheckedTopology => {
                        strict_chem_calls += 1;
                    }
                    SymmetryMetricMode::SyntheticExplicitPermutationTable => {
                        explicit_perm_calls += 1;
                    }
                }
                let d = metric.d_sym(cand_pose, x_pose)?;
                if d < min_d {
                    min_d = d;
                }
                if d < delta {
                    hit = true;
                }
            }

            if hit {
                weighted_votes += g.weight_wb;
            }
            group_votes.push(hit);
            group_min_d.push(min_d);
        }

        let c_val = (weighted_votes / weight_sum).clamp(0.0, 1.0);
        let s_new = s_b0 - config.beta * c_val;

        candidates_out.push(S03CandidateConsensusAudit {
            candidate_idx: j,
            s_current_b0: s_b0,
            consensus_fraction_c: c_val,
            s_new_s03: s_new,
            group_votes_binary: group_votes,
            group_min_d_sym_A: group_min_d,
        });
    }

    let b0_selected_idx = (0..candidates_out.len())
        .min_by(|&a, &b| {
            candidates_out[a]
                .s_current_b0
                .total_cmp(&candidates_out[b].s_current_b0)
        })
        .unwrap_or(0);
    let s03_selected_idx = (0..candidates_out.len())
        .min_by(|&a, &b| {
            candidates_out[a]
                .s_new_s03
                .total_cmp(&candidates_out[b].s_new_s03)
        })
        .unwrap_or(0);

    let wall_time_us = t0.elapsed().as_secs_f64() * 1_000_000.0;

    Ok(S03PoolConsensusResult {
        provenance_status,
        config: config.clone(),
        b0_selected_idx,
        s03_selected_idx,
        selection_changed_from_b0: s03_selected_idx != b0_selected_idx,
        candidates: candidates_out,
        telemetry: S03EvaluationTelemetry {
            evaluation_mode: metric.evaluation_mode,
            n_candidates_p: candidate_poses.len(),
            n_start_groups_b: start_groups.len(),
            total_raw_group_poses,
            total_dedup_group_poses,
            num_heavy_atoms_n: metric.num_atoms,
            explicit_automorphism_table_size: metric.automorphisms.len(),
            strict_chemistry_isomorphism_calls: strict_chem_calls,
            explicit_permutation_table_calls: explicit_perm_calls,
            total_candidate_group_pose_pairs: total_pairs,
            centroid_prefilter_pruned_pairs: centroid_pruned,
            early_exit_after_group_hit_pairs: 0,
            full_d_sym_evaluated_pairs: full_evaluated,
            wall_time_us,
        },
    })
}

/// Producer order-statistic quantile estimator `sorted[((n as f64 * p) as usize).min(n - 1)]`.
pub fn quantile_order_statistic_floor(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = ((sorted.len() as f64) * p.clamp(0.0, 1.0)) as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Hyndman-Fan Type 7 (NumPy / R / Codex default) linear-interpolation quantile estimator:
///   h = (n - 1) * p, lo = floor(h), hi = ceil(h), q = sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo])
pub fn quantile_hf7_linear_interpolated(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let h = ((sorted.len() - 1) as f64) * p.clamp(0.0, 1.0);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Exact arithmetic median on a sorted non-empty slice.
pub fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// Atom ordering convention in pre-NMS trace archives.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TraceAtomOrderConvention {
    CanonicalMorganWl,
    OriginalSdfHeavyAtom,
}

/// Per-pose pre-NMS trace record shared between Strategy S02 (branch origin) and Strategy S03
/// (independent start-group basin consensus).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreNmsPoseTraceRecord {
    pub pose_id: String,
    pub walker_id: String,
    pub trajectory_id: String,
    pub coords_heavy_atoms: Vec<[f64; 3]>,
    pub traj_energy_kcal: f64,
    pub branch_restructure_prior_score_units: f64,
    pub b0_rerank_score_units: f64,
    pub survived_post_nms_top10_rank: Option<usize>,
    pub score_components_29term: BTreeMap<String, f64>,
}

/// Pre-NMS start-group trace entry aligned with the shared S02+S03 pre-NMS trace contract (Section 5).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreNmsStartGroupTraceEntry {
    pub group_id: String,
    pub branch_family: String,
    pub branch_id: String,
    pub seed_id: u64,
    pub weight_wb: f64,
    pub walker_ids: Vec<String>,
    pub trajectory_ids: Vec<String>,
    pub pre_nms_lbfgs_poses_canon_order: Vec<Vec<[f64; 3]>>,
    pub pre_nms_lbfgs_traj_energies: Vec<f64>,
    #[serde(default)]
    pub pose_records: Vec<PreNmsPoseTraceRecord>,
}

/// Unified pre-NMS trace bundle supporting both Strategy S02 (verified runtime branch provenance)
/// and Strategy S03 (independent start-group basin consensus) without crystal/RMSD leakage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreNmsStartGroupTraceBundle {
    pub schema_version: String,
    pub run_id: String,
    pub complex_id: String,
    pub variant: String,
    pub ensemble_mode: String,
    pub atom_order_convention: TraceAtomOrderConvention,
    pub num_heavy_atoms: usize,
    pub explicit_automorphism_count: usize,
    pub ligand_topology_sha256: String,
    pub receptor_input_sha256: String,
    pub ligand_input_sha256: String,
    pub box_input_sha256: String,
    pub source_tree_sha256: String,
    pub binary_sha256: String,
    pub main_weights_sha256: String,
    pub track2_weights_sha256: String,
    pub pre_nms_to_post_nms_map: BTreeMap<usize, String>,
    pub start_groups: Vec<PreNmsStartGroupTraceEntry>,
}

impl PreNmsStartGroupTraceBundle {
    /// Validates all SHA256 pins, cross-group ID uniqueness, trajectory disjointness, and atom counts,
    /// converting the bundle into verified `IndependentStartGroup` records ready for `evaluate_s03_consensus_pool`.
    pub fn into_verified_start_groups(&self) -> Result<Vec<IndependentStartGroup>, String> {
        if self.run_id.trim().is_empty() || self.complex_id.trim().is_empty() {
            return Err("PreNmsStartGroupTraceBundle: run_id and complex_id must not be empty".to_string());
        }
        if self.num_heavy_atoms == 0 {
            return Err("PreNmsStartGroupTraceBundle: num_heavy_atoms must be > 0".to_string());
        }
        for (label, h) in [
            ("ligand_topology_sha256", &self.ligand_topology_sha256),
            ("receptor_input_sha256", &self.receptor_input_sha256),
            ("ligand_input_sha256", &self.ligand_input_sha256),
            ("box_input_sha256", &self.box_input_sha256),
            ("source_tree_sha256", &self.source_tree_sha256),
            ("binary_sha256", &self.binary_sha256),
            ("main_weights_sha256", &self.main_weights_sha256),
            ("track2_weights_sha256", &self.track2_weights_sha256),
        ] {
            if h.len() != 64 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(format!(
                    "PreNmsStartGroupTraceBundle: {} ('{}') is not a valid 64-hex SHA256",
                    label, h
                ));
            }
        }
        if self.start_groups.is_empty() {
            return Err("PreNmsStartGroupTraceBundle: start_groups must not be empty".to_string());
        }

        let mut verified_items = Vec::with_capacity(self.start_groups.len());
        for entry in &self.start_groups {
            for (p_idx, pose) in entry.pre_nms_lbfgs_poses_canon_order.iter().enumerate() {
                validate_pose_atom_count_and_finiteness(
                    pose,
                    self.num_heavy_atoms,
                    &format!("trace_bundle.group('{}').pose[{}]", entry.group_id, p_idx),
                )?;
            }
            verified_items.push(VerifiedStartGroupWithProvenance {
                group: IndependentStartGroup {
                    group_id: entry.group_id.clone(),
                    branch_family: entry.branch_family.clone(),
                    weight_wb: entry.weight_wb,
                    member_poses: entry.pre_nms_lbfgs_poses_canon_order.clone(),
                },
                provenance: StartGroupProvenanceMetadata {
                    run_id: self.run_id.clone(),
                    seed_id: entry.seed_id,
                    branch_id: entry.branch_id.clone(),
                    start_group_id: entry.group_id.clone(),
                    walker_ids: entry.walker_ids.clone(),
                    trajectory_ids: entry.trajectory_ids.clone(),
                    ligand_topology_sha256: self.ligand_topology_sha256.clone(),
                },
            });
        }

        validate_start_groups_with_provenance(
            &verified_items,
            &self.run_id,
            &self.ligand_topology_sha256,
        )
    }
}
