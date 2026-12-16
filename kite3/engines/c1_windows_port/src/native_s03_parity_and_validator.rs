//! Unified Native S03 Chemistry-Checked Automorphism Plan, Owner-vs-Worker Parity Engine,
//! and Real Start-Group Pre-NMS Trace Validator (`KITE3_AGY_NATIVE_S03_DEV_PILOT_20261108`).
//!
//! Scope: `work/s03_parity_tests/**` (Worker `ffebd06d-a578-43bc-a574-1c96fbbba5d7`, `Gemini 4 Argon (High)`).
//! Designed for zero-conflict import into `native/**` by Main Owner (`3b42a583-891a-4582-8b8c-4d2dcfc6d9eb`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use serde::{Deserialize, Serialize};

use crate::io::{
    classify_3d_stereo_centers_from_wl, compute_strict_symmetry_rmsd_with_cap, MoleculeTopology,
    StrictRmsdError,
};

/// Atom ordering convention for serialized heavy-atom coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AtomOrderConvention {
    OriginalSdfHeavyAtom,
    CanonicalMorganWl,
}

/// Runtime branch identifier for the independent computational seeding branches
/// (Track 1 Clique, Track 1 Torsion-Annealed, Track 1 Principal-Axis Groove,
/// Track 2 Canonical Clique, Track 2 Canonical Torsion-Annealed,
/// Track 2 Canonical Principal-Axis Groove, Track 2 Canonical Ring-Bridge).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RuntimeBranchId {
    Track1CliqueSlot0,
    Track1TorsionAnnealed,
    Track1PrincipalAxisGroove,
    Track2CanonClique,
    Track2CanonAnnealed,
    Track2PrincipalAxisGroove,
    Track2RingBridge,
}

impl RuntimeBranchId {
    pub const fn is_track2(self) -> bool {
        matches!(
            self,
            Self::Track2CanonClique
                | Self::Track2CanonAnnealed
                | Self::Track2PrincipalAxisGroove
                | Self::Track2RingBridge
        )
    }

    pub const fn branch_family(self) -> &'static str {
        if self.is_track2() {
            "track2"
        } else {
            "track1"
        }
    }

    pub const fn canonical_group_id(self) -> &'static str {
        match self {
            Self::Track1CliqueSlot0 => "track1_clique_slot0",
            Self::Track1TorsionAnnealed => "track1_torsion_annealed",
            Self::Track1PrincipalAxisGroove => "track1_principal_axis_groove",
            Self::Track2CanonClique => "track2_canon_clique",
            Self::Track2CanonAnnealed => "track2_canon_annealed",
            Self::Track2PrincipalAxisGroove => "track2_principal_axis_groove",
            Self::Track2RingBridge => "track2_ring_bridge",
        }
    }

    pub const fn expected_seeding_family(self) -> StartGroupSeedingFamily {
        match self {
            Self::Track1CliqueSlot0 => StartGroupSeedingFamily::CliqueSlot0,
            Self::Track1TorsionAnnealed => StartGroupSeedingFamily::TorsionAnnealed,
            Self::Track1PrincipalAxisGroove => StartGroupSeedingFamily::PrincipalAxisGroove,
            Self::Track2CanonClique => StartGroupSeedingFamily::CanonClique,
            Self::Track2CanonAnnealed => StartGroupSeedingFamily::CanonAnnealed,
            Self::Track2PrincipalAxisGroove => StartGroupSeedingFamily::CanonPrincipalAxisGroove,
            Self::Track2RingBridge => StartGroupSeedingFamily::CanonRingBridge,
        }
    }

    pub const fn default_seeder_base_seed(self) -> u64 {
        match self {
            Self::Track1CliqueSlot0 | Self::Track2CanonClique => 2026,
            Self::Track1TorsionAnnealed | Self::Track2CanonAnnealed => 202602,
            Self::Track1PrincipalAxisGroove | Self::Track2PrincipalAxisGroove => 2027,
            Self::Track2RingBridge => 202611,
        }
    }

    pub const fn default_optimizer_bpmc_base_seed(self) -> u64 {
        202605
    }
}

/// How group/branch provenance was attached to a pose or start group (`NATIVE-S03-PROV-01`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProvenanceOriginTrackingMode {
    /// Pose identity was created at branch seeding/optimization time and carried intact through
    /// `extend`, clash polish, sort, intra-track NMS, and union deduplication.
    CreationTimeTrackedPayload,
    /// Forbidden post-hoc coordinate distance proximity assignment (`NATIVE-S03-PROV-01`).
    PostHocCoordinateProximityRejected,
    /// Forbidden post-hoc `raw_t1_poses.len() / 2` synthetic group split (`NATIVE-S03-PROV-01`).
    PostHocHalfSplitFallbackRejected,
}

impl Default for ProvenanceOriginTrackingMode {
    fn default() -> Self {
        Self::CreationTimeTrackedPayload
    }
}

/// Exact mathematical derivation of `ACTIVE_SEED_OFFSET` in `seeder::set_cli_seed(cli_seed)`.
pub const fn compute_active_seed_offset_u64(cli_seed: u64) -> u64 {
    if cli_seed == 2026 {
        0
    } else {
        (cli_seed ^ 2026).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }
}

/// Exact mathematical derivation of `DeterministicRng::new(base_seed)` initial state `s`.
pub const fn compute_deterministic_rng_initial_state_u64(base_seed: u64, cli_seed: u64) -> u64 {
    let s = base_seed ^ compute_active_seed_offset_u64(cli_seed);
    if s == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        s
    }
}

/// Exact mathematical derivation of the first 64-bit xorshift64* word emitted by `DeterministicRng::new(base_seed)`.
pub const fn compute_deterministic_rng_first_word_u64(base_seed: u64, cli_seed: u64) -> u64 {
    let mut x = compute_deterministic_rng_initial_state_u64(base_seed, cli_seed);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Verifiable runtime RNG provenance proof (`NATIVE-S03-PROV-02`) linking `cli_seed` (`--seed`)
/// and the branch's `seeder_base_seed` + `optimizer_bpmc_base_seed` to the true initial xorshift64*
/// state and first word, preventing post-hoc `seed_id + {0, 1000, 2000, 3000}` fabrication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeRngProvenanceProof {
    pub cli_seed_u64: u64,
    pub active_seed_offset_u64: u64,
    pub seeder_base_seed_u64: u64,
    pub seeder_rng_initial_state_u64: u64,
    pub seeder_rng_first_word_u64: u64,
    pub optimizer_bpmc_base_seed_u64: u64,
    pub optimizer_bpmc_rng_initial_state_u64: u64,
    pub optimizer_bpmc_rng_first_word_u64: u64,
}

impl RuntimeRngProvenanceProof {
    pub const fn from_cli_and_base_seeds(
        cli_seed_u64: u64,
        seeder_base_seed_u64: u64,
        optimizer_bpmc_base_seed_u64: u64,
    ) -> Self {
        Self {
            cli_seed_u64,
            active_seed_offset_u64: compute_active_seed_offset_u64(cli_seed_u64),
            seeder_base_seed_u64,
            seeder_rng_initial_state_u64: compute_deterministic_rng_initial_state_u64(
                seeder_base_seed_u64,
                cli_seed_u64,
            ),
            seeder_rng_first_word_u64: compute_deterministic_rng_first_word_u64(
                seeder_base_seed_u64,
                cli_seed_u64,
            ),
            optimizer_bpmc_base_seed_u64,
            optimizer_bpmc_rng_initial_state_u64: compute_deterministic_rng_initial_state_u64(
                optimizer_bpmc_base_seed_u64,
                cli_seed_u64,
            ),
            optimizer_bpmc_rng_first_word_u64: compute_deterministic_rng_first_word_u64(
                optimizer_bpmc_base_seed_u64,
                cli_seed_u64,
            ),
        }
    }

    pub fn verify_against_cli_seed(&self, expected_cli_seed: u64) -> Result<(), String> {
        if self.cli_seed_u64 != expected_cli_seed {
            return Err(format!(
                "NATIVE-S03-PROV-02 RngProofCliSeedMismatch: proof_cli_seed={} archive_seed_id={}",
                self.cli_seed_u64, expected_cli_seed
            ));
        }
        if self.seeder_base_seed_u64 == 0 || self.optimizer_bpmc_base_seed_u64 == 0 {
            return Err(
                "NATIVE-S03-PROV-02 ZeroBaseSeedRejected: seeder/optimizer base seed cannot be 0"
                    .to_string(),
            );
        }
        let expected = Self::from_cli_and_base_seeds(
            expected_cli_seed,
            self.seeder_base_seed_u64,
            self.optimizer_bpmc_base_seed_u64,
        );
        if self.active_seed_offset_u64 != expected.active_seed_offset_u64 {
            return Err(format!(
                "NATIVE-S03-PROV-02 ActiveSeedOffsetMismatch: got={:#x} expected={:#x}",
                self.active_seed_offset_u64, expected.active_seed_offset_u64
            ));
        }
        if self.seeder_rng_initial_state_u64 != expected.seeder_rng_initial_state_u64
            || self.seeder_rng_first_word_u64 != expected.seeder_rng_first_word_u64
        {
            return Err(format!(
                "NATIVE-S03-PROV-02 SeederRngStateMismatch: got=({:#x}, {:#x}) expected=({:#x}, {:#x})",
                self.seeder_rng_initial_state_u64,
                self.seeder_rng_first_word_u64,
                expected.seeder_rng_initial_state_u64,
                expected.seeder_rng_first_word_u64
            ));
        }
        if self.optimizer_bpmc_rng_initial_state_u64
            != expected.optimizer_bpmc_rng_initial_state_u64
            || self.optimizer_bpmc_rng_first_word_u64 != expected.optimizer_bpmc_rng_first_word_u64
        {
            return Err(format!(
                "NATIVE-S03-PROV-02 OptimizerBpmcRngStateMismatch: got=({:#x}, {:#x}) expected=({:#x}, {:#x})",
                self.optimizer_bpmc_rng_initial_state_u64,
                self.optimizer_bpmc_rng_first_word_u64,
                expected.optimizer_bpmc_rng_initial_state_u64,
                expected.optimizer_bpmc_rng_first_word_u64
            ));
        }
        Ok(())
    }
}

/// Immutable creation-time provenance payload attached to every generated trajectory pose at the
/// moment of branch optimization (`NATIVE-S03-PROV-01` & `NATIVE-S03-PROV-02`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoseOriginIdentity {
    pub run_id: String,
    pub group_id: String,
    pub branch_id: RuntimeBranchId,
    pub seeding_family: StartGroupSeedingFamily,
    pub origin_tracking_mode: ProvenanceOriginTrackingMode,
    pub producer_walker_slot: u32,
    pub trajectory_counter: u32,
    pub trajectory_id: String,
    pub rng_proof: RuntimeRngProvenanceProof,
}

impl PoseOriginIdentity {
    pub fn new_at_creation_time(
        run_id: &str,
        branch_id: RuntimeBranchId,
        cli_seed_u64: u64,
        producer_walker_slot: u32,
        trajectory_counter: u32,
    ) -> Self {
        let group_id = branch_id.canonical_group_id().to_string();
        let seeding_family = branch_id.expected_seeding_family();
        let trajectory_id = format!(
            "traj_{}_{}_w{}_t{}",
            run_id, group_id, producer_walker_slot, trajectory_counter
        );
        let rng_proof = RuntimeRngProvenanceProof::from_cli_and_base_seeds(
            cli_seed_u64,
            branch_id.default_seeder_base_seed(),
            branch_id.default_optimizer_bpmc_base_seed(),
        );
        Self {
            run_id: run_id.to_string(),
            group_id,
            branch_id,
            seeding_family,
            origin_tracking_mode: ProvenanceOriginTrackingMode::CreationTimeTrackedPayload,
            producer_walker_slot,
            trajectory_counter,
            trajectory_id,
            rng_proof,
        }
    }
}

/// Precomputed tetrahedral stereocenter (`sp3`, 3 or 4 heavy neighbors with distinct WL colors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrecomputedChiralCenter {
    pub center_atom: usize,
    pub neighbor_atoms: Vec<usize>,
    pub ref_volume_sign: i32,
}

/// Precomputed coupled ring stereocenter (`sp3` carbon with 1 pair of equal-WL-color non-leaf ring neighbors)
/// belonging to a biconnected (or spiro-coupled) ring block (`ring_block_id`) with `>= 2` coupled centers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrecomputedCoupledRingCenter {
    pub center_atom: usize,
    pub neighbor_atoms: Vec<usize>,
    #[serde(default)]
    pub ring_block_id: usize,
}

/// Precomputed non-ring/macrocyclic double bond (`bo == 2`, shortest path excluding `(u,w)` > 6 bonds) for `E/Z` check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrecomputedEzDoubleBond {
    pub subst_a: usize,
    pub atom_u: usize,
    pub atom_w: usize,
    pub subst_d: usize,
    pub ref_cos_sign: i32,
}

/// Upfront per-pose validation failure reason (evaluated strictly BEFORE centroid pruning).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoseValidationError {
    EmptyPose,
    AtomCountMismatch {
        expected_atoms: usize,
        actual_atoms: usize,
    },
    NonFiniteCoordinate {
        atom_idx: usize,
    },
    BrokenCovalentBondGeometry {
        atom_u: usize,
        atom_v: usize,
        distance_millia: u64,
    },
    StereochemistryMismatch {
        detail: String,
    },
}

/// Explicit policy for handling malformed individual poses upfront before centroid pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoseFailurePolicy {
    /// Strict contract / unit-test policy: any malformed candidate or group pose immediately aborts the pool with `Err`.
    StrictAbortPoolOnAnyMalformedPose,
    /// Audited quarantine policy: quarantines an individual pose with `NaN`/`Inf`/broken-bond/stereo error upfront
    /// before centroid pruning, increments explicit quarantine counters, and aborts the pool only if a start group
    /// becomes empty, all candidates are quarantined, or atom-count / structural / provenance invariants fail.
    QuarantineMalformedPoseWithAuditCounter,
}

/// Audit record for a quarantined pose under `PoseFailurePolicy::QuarantineMalformedPoseWithAuditCounter`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuarantinedPoseAuditRecord {
    pub location: String,
    pub pose_id: String,
    pub error: PoseValidationError,
}

/// Per-ligand chemistry-checked and 3D-stereochemistry-preserving symmetry plan extracted ONCE per ligand in pure Rust.
///
/// Guarantees:
/// - Zero Python/RDKit/external dependency.
/// - Zero silent fallback to identity RMSD.
/// - Fails closed with `StrictRmsdError::MappingCapExceeded` if Either the core search node cap or the explicit
///   automorphism table cap is exceeded (never treats a truncated table as complete).
/// - Validates atom count, finite `[x, y, z]`, covalent bond geometry, and 3D `R/S` + `E/Z` stereochemistry upfront
///   BEFORE centroid pruning.
/// - Produces bit-for-bit (`0.0` diff) identical receptor-frame `d_sym` values to `compute_strict_symmetry_rmsd_with_cap`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrecomputedLigandSymmetryPlan {
    pub num_atoms: usize,
    pub bond_count: usize,
    pub total_formal_charge: i32,
    pub max_core_nodes_cap: usize,
    pub max_explicit_automorphisms_cap: usize,
    pub core_nodes_visited: usize,
    pub core_automorphism_count: usize,
    pub explicit_automorphisms: Vec<Vec<usize>>,
    pub bond_pairs: Vec<[usize; 2]>,
    pub coords_ref: Vec<[f64; 3]>,
    pub chiral_centers: Vec<PrecomputedChiralCenter>,
    pub coupled_ring_centers: Vec<PrecomputedCoupledRingCenter>,
    pub ez_double_bonds: Vec<PrecomputedEzDoubleBond>,
    #[serde(default)]
    pub expected_canonical_to_original_atom_indices: Vec<usize>,
    #[serde(default)]
    pub expected_original_to_canonical_atom_indices: Vec<usize>,
    #[serde(default)]
    pub expected_atom_map_sha256: String,
    #[serde(default)]
    pub scaffold_locked_virtual_h_sites: Vec<crate::io::ScaffoldLockedVirtualHKind>,
    #[serde(default)]
    pub nonlocal_locked_site_pairs: Vec<[usize; 2]>,
}

fn signed_tetrahedral_volume(p_center: [f64; 3], nbs: &[[f64; 3]]) -> f64 {
    let (a, b, c) = if nbs.len() >= 4 {
        (
            [
                nbs[0][0] - nbs[3][0],
                nbs[0][1] - nbs[3][1],
                nbs[0][2] - nbs[3][2],
            ],
            [
                nbs[1][0] - nbs[3][0],
                nbs[1][1] - nbs[3][1],
                nbs[1][2] - nbs[3][2],
            ],
            [
                nbs[2][0] - nbs[3][0],
                nbs[2][1] - nbs[3][1],
                nbs[2][2] - nbs[3][2],
            ],
        )
    } else if nbs.len() == 3 {
        (
            [
                nbs[0][0] - p_center[0],
                nbs[0][1] - p_center[1],
                nbs[0][2] - p_center[2],
            ],
            [
                nbs[1][0] - p_center[0],
                nbs[1][1] - p_center[1],
                nbs[1][2] - p_center[2],
            ],
            [
                nbs[2][0] - p_center[0],
                nbs[2][1] - p_center[1],
                nbs[2][2] - p_center[2],
            ],
        )
    } else {
        return 0.0;
    };
    a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
}

fn double_bond_dihedral_cos(p_a: [f64; 3], p_u: [f64; 3], p_w: [f64; 3], p_d: [f64; 3]) -> f64 {
    let b1 = [p_u[0] - p_a[0], p_u[1] - p_a[1], p_u[2] - p_a[2]];
    let b2 = [p_w[0] - p_u[0], p_w[1] - p_u[1], p_w[2] - p_u[2]];
    let b3 = [p_d[0] - p_w[0], p_d[1] - p_w[1], p_d[2] - p_w[2]];
    let n1 = [
        b1[1] * b2[2] - b1[2] * b2[1],
        b1[2] * b2[0] - b1[0] * b2[2],
        b1[0] * b2[1] - b1[1] * b2[0],
    ];
    let n2 = [
        b2[1] * b3[2] - b2[2] * b3[1],
        b2[2] * b3[0] - b2[0] * b3[2],
        b2[0] * b3[1] - b2[1] * b3[0],
    ];
    let nm1 = (n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]).sqrt();
    let nm2 = (n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2]).sqrt();
    if nm1 < 1e-6 || nm2 < 1e-6 {
        return 0.0;
    }
    (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]) / (nm1 * nm2)
}

fn build_resonance_aware_bond_matrix_local(topo: &MoleculeTopology) -> Vec<Vec<u8>> {
    let n = topo.num_atoms();
    let mut mat = vec![vec![0_u8; n]; n];
    let mut deg = vec![0usize; n];
    for &[u, v] in &topo.bond_pairs {
        if u < n && v < n {
            deg[u] += 1;
            deg[v] += 1;
        }
    }
    for (b_idx, &[u, v]) in topo.bond_pairs.iter().enumerate() {
        if u >= n || v >= n {
            continue;
        }
        let ord = topo.bond_orders.get(b_idx).copied().unwrap_or(1);
        let c_bo = if topo.is_aromatic.get(u).copied().unwrap_or(false)
            && topo.is_aromatic.get(v).copied().unwrap_or(false)
        {
            4_u8
        } else {
            ord
        };
        mat[u][v] = c_bo;
        mat[v][u] = c_bo;
    }
    for c in 0..n {
        let zc = topo.atomic_numbers.get(c).copied().unwrap_or(0);
        if !matches!(zc, 6 | 7 | 15 | 16) || deg[c] < 2 {
            continue;
        }
        for target_z in [7_i32, 8_i32] {
            let mut term_nbs = Vec::new();
            let mut has_dbl = false;
            for nb in 0..n {
                if mat[c][nb] > 0 && deg[nb] == 1 && topo.atomic_numbers[nb] == target_z {
                    let is_don = topo.is_donor.get(nb).copied().unwrap_or(false);
                    if target_z == 8 && is_don {
                        continue;
                    }
                    if mat[c][nb] >= 2 {
                        has_dbl = true;
                    }
                    term_nbs.push(nb);
                }
            }
            if term_nbs.len() >= 2 && has_dbl {
                if target_z == 7 {
                    let first_don = topo.is_donor.get(term_nbs[0]).copied().unwrap_or(false);
                    if !term_nbs
                        .iter()
                        .all(|&nb| topo.is_donor.get(nb).copied().unwrap_or(false) == first_don)
                    {
                        continue;
                    }
                }
                for nb in term_nbs {
                    mat[c][nb] = 5;
                    mat[nb][c] = 5;
                }
            }
        }
    }
    mat
}

impl PrecomputedLigandSymmetryPlan {
    /// Extracts the full chemistry-checked and 3D-stereochemistry-preserving automorphism plan
    /// once per ligand in pure Rust.
    pub fn from_topology_with_cap(
        topo: &MoleculeTopology,
        max_core_nodes_cap: usize,
        max_explicit_automorphisms_cap: usize,
    ) -> Result<Self, StrictRmsdError> {
        let n = topo.num_atoms();
        if n == 0 || topo.coords_ref.is_empty() {
            return Err(StrictRmsdError::EmptyInput);
        }
        if topo.coords_ref.len() != n {
            return Err(StrictRmsdError::AtomCountMismatch {
                pred_len: topo.coords_ref.len(),
                ref_len: n,
                query_atoms: n,
                ref_atoms: n,
            });
        }
        for p in &topo.coords_ref {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(StrictRmsdError::NaNCoordinate);
            }
        }
        if max_core_nodes_cap == 0 || max_explicit_automorphisms_cap == 0 {
            return Err(StrictRmsdError::MappingCapExceeded { visited: 0, cap: 0 });
        }

        let mut adj = vec![vec![false; n]; n];
        let mut nbs = vec![Vec::new(); n];
        let mut bond_pairs_clean = Vec::new();
        for &[u, v] in &topo.bond_pairs {
            if u < n && v < n && !adj[u][v] {
                adj[u][v] = true;
                adj[v][u] = true;
                nbs[u].push(v);
                nbs[v].push(u);
                bond_pairs_clean.push([u, v]);
            }
        }

        let total_fc: i32 = topo.formal_charges.iter().copied().sum();
        let bo_mat = build_resonance_aware_bond_matrix_local(topo);

        let atom_compat = |u: usize, v: usize| -> bool {
            if topo.atomic_numbers[u] != topo.atomic_numbers[v] {
                return false;
            }
            let qa = topo.is_aromatic.get(u).copied().unwrap_or(false);
            let ra = topo.is_aromatic.get(v).copied().unwrap_or(false);
            if qa != ra {
                return false;
            }
            let qd = topo.is_donor.get(u).copied().unwrap_or(false);
            let rd = topo.is_donor.get(v).copied().unwrap_or(false);
            if qd != rd {
                return false;
            }
            let qh = topo.hybridization.get(u).copied().unwrap_or(0);
            let rh = topo.hybridization.get(v).copied().unwrap_or(0);
            if qh != rh {
                return false;
            }
            let qp = topo.partial_charges.get(u).copied().unwrap_or(0.0);
            let rp = topo.partial_charges.get(v).copied().unwrap_or(0.0);
            if (qp - rp).abs() > 0.35 {
                return false;
            }
            true
        };

        let is_leaf: Vec<bool> = (0..n)
            .map(|u| nbs[u].len() == 1 && nbs[nbs[u][0]].len() > 1)
            .collect();

        // 6-round Weisfeiler-Lehman topological coloring
        let mut init_keys: Vec<(i32, u8, bool, bool, usize)> = (0..n)
            .map(|u| {
                (
                    topo.atomic_numbers[u],
                    topo.hybridization.get(u).copied().unwrap_or(0),
                    topo.is_aromatic.get(u).copied().unwrap_or(false),
                    topo.is_donor.get(u).copied().unwrap_or(false),
                    nbs[u].len(),
                )
            })
            .collect();
        let mut uniq = init_keys.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let mut stereo_wl_colors: Vec<usize> = init_keys
            .drain(..)
            .map(|k| uniq.binary_search(&k).unwrap_or(0))
            .collect();
        for _ in 0..6 {
            let mut next_sigs: Vec<(usize, Vec<(u8, usize)>)> = Vec::with_capacity(n);
            for u in 0..n {
                let mut nb_s: Vec<(u8, usize)> = nbs[u]
                    .iter()
                    .map(|&w| (bo_mat[u][w], stereo_wl_colors[w]))
                    .collect();
                nb_s.sort_unstable();
                next_sigs.push((stereo_wl_colors[u], nb_s));
            }
            let mut u_sigs = next_sigs.clone();
            u_sigs.sort();
            u_sigs.dedup();
            stereo_wl_colors = next_sigs
                .into_iter()
                .map(|s| u_sigs.binary_search(&s).unwrap_or(0))
                .collect();
        }

        // Precompute 3D stereocenters on coords_ref (`DEV-RMSD-01` fix: biconnected-block coupled ring centers + spiro tetrahedral parity)
        let (chiral_or_spiro_atoms, coupled_ring_atoms_with_block) =
            classify_3d_stereo_centers_from_wl(
                n,
                &topo.atomic_numbers,
                &topo.hybridization,
                &nbs,
                &is_leaf,
                &stereo_wl_colors,
            );
        let mut chiral_centers = Vec::new();
        for u in chiral_or_spiro_atoms {
            let ref_nbs: Vec<[f64; 3]> = nbs[u].iter().map(|&w| topo.coords_ref[w]).collect();
            let v_ref = signed_tetrahedral_volume(topo.coords_ref[u], &ref_nbs);
            if v_ref.abs() > 0.05 {
                chiral_centers.push(PrecomputedChiralCenter {
                    center_atom: u,
                    neighbor_atoms: nbs[u].clone(),
                    ref_volume_sign: if v_ref > 0.0 { 1 } else { -1 },
                });
            }
        }
        let mut coupled_ring_centers = Vec::new();
        for (u, ring_block_id) in coupled_ring_atoms_with_block {
            let ref_nbs: Vec<[f64; 3]> = nbs[u].iter().map(|&w| topo.coords_ref[w]).collect();
            let v_ref = signed_tetrahedral_volume(topo.coords_ref[u], &ref_nbs);
            if v_ref.abs() > 0.05 {
                coupled_ring_centers.push(PrecomputedCoupledRingCenter {
                    center_atom: u,
                    neighbor_atoms: nbs[u].clone(),
                    ring_block_id,
                });
            }
        }

        let mut ez_double_bonds = Vec::new();
        for u in 0..n {
            for &w in &nbs[u] {
                if u >= w || bo_mat[u][w] != 2 {
                    continue;
                }
                let mut u_other: Vec<usize> =
                    nbs[u].iter().copied().filter(|&x| x != w).collect();
                let mut w_other: Vec<usize> =
                    nbs[w].iter().copied().filter(|&x| x != u).collect();
                if u_other.is_empty() || w_other.is_empty() {
                    continue;
                }
                let mut dist_no_uw = vec![99usize; n];
                let mut q_bfs = VecDeque::new();
                dist_no_uw[u] = 0;
                q_bfs.push_back(u);
                while let Some(cur) = q_bfs.pop_front() {
                    let d_cur = dist_no_uw[cur];
                    if d_cur >= 6 {
                        continue;
                    }
                    for &nxt in &nbs[cur] {
                        if (cur == u && nxt == w) || (cur == w && nxt == u) {
                            continue;
                        }
                        if dist_no_uw[nxt] > d_cur + 1 {
                            dist_no_uw[nxt] = d_cur + 1;
                            q_bfs.push_back(nxt);
                        }
                    }
                }
                if dist_no_uw[w] <= 6 {
                    continue;
                }
                if u_other.len() == 2
                    && stereo_wl_colors[u_other[0]] == stereo_wl_colors[u_other[1]]
                {
                    continue;
                }
                if w_other.len() == 2
                    && stereo_wl_colors[w_other[0]] == stereo_wl_colors[w_other[1]]
                {
                    continue;
                }
                u_other.sort_by_key(|&x| stereo_wl_colors[x]);
                w_other.sort_by_key(|&x| stereo_wl_colors[x]);
                let a = u_other[0];
                let d = w_other[0];
                let cos_r = double_bond_dihedral_cos(
                    topo.coords_ref[a],
                    topo.coords_ref[u],
                    topo.coords_ref[w],
                    topo.coords_ref[d],
                );
                if cos_r.abs() > 0.5 {
                    ez_double_bonds.push(PrecomputedEzDoubleBond {
                        subst_a: a,
                        atom_u: u,
                        atom_w: w,
                        subst_d: d,
                        ref_cos_sign: if cos_r > 0.0 { 1 } else { -1 },
                    });
                }
            }
        }

        let build_sig = |idx: usize| -> Vec<(i32, usize)> {
            let mut s: Vec<(i32, usize)> = nbs[idx]
                .iter()
                .map(|&nb| (topo.atomic_numbers[nb], nbs[nb].len()))
                .collect();
            s.sort_unstable();
            s
        };
        let sigs: Vec<Vec<(i32, usize)>> = (0..n).map(build_sig).collect();

        let core_all: Vec<usize> = (0..n).filter(|&u| !is_leaf[u]).collect();
        let mut core_order = Vec::with_capacity(core_all.len());
        let mut in_order = vec![false; n];
        while core_order.len() < core_all.len() {
            let mut best_next: Option<usize> = None;
            let mut best_prio = (-1_i32, -1_i32);
            for &u in &core_all {
                if in_order[u] {
                    continue;
                }
                let placed_nbs = nbs[u].iter().filter(|&&nb| in_order[nb]).count() as i32;
                let deg = nbs[u].len() as i32;
                let prio = (placed_nbs, deg);
                if prio > best_prio {
                    best_prio = prio;
                    best_next = Some(u);
                }
            }
            if let Some(u) = best_next {
                in_order[u] = true;
                core_order.push(u);
            } else {
                break;
            }
        }

        let mut core_leaves: Vec<Vec<usize>> = vec![Vec::new(); n];
        for u in 0..n {
            if is_leaf[u] {
                core_leaves[nbs[u][0]].push(u);
            }
        }

        let mut candidates: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &u in &core_order {
            for v in 0..n {
                if !is_leaf[v]
                    && atom_compat(u, v)
                    && nbs[u].len() == nbs[v].len()
                    && sigs[u] == sigs[v]
                    && core_leaves[u].len() == core_leaves[v].len()
                {
                    candidates[u].push(v);
                }
            }
        }

        // Enumerate all valid leaf permutations for a given (u, v) core match
        let enumerate_leaf_bijections = |u: usize, v: usize| -> Option<Vec<Vec<(usize, usize)>>> {
            let lq = &core_leaves[u];
            let lr = &core_leaves[v];
            if lq.len() != lr.len() {
                return None;
            }
            if lq.is_empty() {
                return Some(vec![Vec::new()]);
            }
            let k = lq.len();
            let mut valid_bijections = Vec::new();
            let mut used = vec![false; k];
            let mut cur_pairs = Vec::with_capacity(k);

            fn backtrack_leaves(
                idx: usize,
                k: usize,
                u: usize,
                v: usize,
                lq: &[usize],
                lr: &[usize],
                bo_mat: &[Vec<u8>],
                atom_compat: &dyn Fn(usize, usize) -> bool,
                used: &mut [bool],
                cur_pairs: &mut Vec<(usize, usize)>,
                out: &mut Vec<Vec<(usize, usize)>>,
            ) {
                if idx == k {
                    out.push(cur_pairs.clone());
                    return;
                }
                let qu = lq[idx];
                for j in 0..k {
                    if !used[j] {
                        let rv = lr[j];
                        if atom_compat(qu, rv) && bo_mat[u][qu] == bo_mat[v][rv] {
                            used[j] = true;
                            cur_pairs.push((qu, rv));
                            backtrack_leaves(
                                idx + 1,
                                k,
                                u,
                                v,
                                lq,
                                lr,
                                bo_mat,
                                atom_compat,
                                used,
                                cur_pairs,
                                out,
                            );
                            cur_pairs.pop();
                            used[j] = false;
                        }
                    }
                }
            }

            backtrack_leaves(
                0,
                k,
                u,
                v,
                lq,
                lr,
                &bo_mat,
                &atom_compat,
                &mut used,
                &mut cur_pairs,
                &mut valid_bijections,
            );
            if valid_bijections.is_empty() {
                None
            } else {
                Some(valid_bijections)
            }
        };

        let (
            expected_canonical_to_original_atom_indices,
            expected_original_to_canonical_atom_indices,
            expected_atom_map_sha256,
        ) = build_canonical_to_original_atom_map(topo);

        let scaffold_locked_virtual_h_sites = topo.extract_scaffold_locked_virtual_h_sites();
        let mut nonlocal_locked_site_pairs = Vec::new();
        for a in 0..scaffold_locked_virtual_h_sites.len() {
            let pa = scaffold_locked_virtual_h_sites[a].parent_atom();
            for b in (a + 1)..scaffold_locked_virtual_h_sites.len() {
                let pb = scaffold_locked_virtual_h_sites[b].parent_atom();
                if pa < n
                    && pb < n
                    && topo.topo_dist[pa][pb] >= crate::io::MIN_NONLOCAL_LOCKED_VIRTUAL_HH_TOPO_BONDS
                {
                    nonlocal_locked_site_pairs.push([a, b]);
                }
            }
        }

        let mut plan = Self {
            num_atoms: n,
            bond_count: bond_pairs_clean.len(),
            total_formal_charge: total_fc,
            max_core_nodes_cap,
            max_explicit_automorphisms_cap,
            core_nodes_visited: 0,
            core_automorphism_count: 0,
            explicit_automorphisms: Vec::new(),
            bond_pairs: bond_pairs_clean,
            coords_ref: topo.coords_ref.clone(),
            chiral_centers,
            coupled_ring_centers,
            ez_double_bonds,
            expected_canonical_to_original_atom_indices,
            expected_original_to_canonical_atom_indices,
            expected_atom_map_sha256,
            scaffold_locked_virtual_h_sites,
            nonlocal_locked_site_pairs,
        };

        struct EnumState {
            map_q2r: Vec<Option<usize>>,
            used_r: Vec<bool>,
            nodes_visited: usize,
            core_automorphisms: usize,
            cap_hit_nodes: bool,
            cap_hit_automorphisms: bool,
            explicit_perms: Vec<Vec<usize>>,
        }

        #[allow(clippy::too_many_arguments)]
        fn dfs_core(
            step: usize,
            core_order: &[usize],
            candidates: &[Vec<usize>],
            nbs: &[Vec<usize>],
            adj: &[Vec<bool>],
            bo_mat: &[Vec<u8>],
            max_core_nodes_cap: usize,
            max_explicit_automorphisms_cap: usize,
            enumerate_leaf_bijections: &dyn Fn(usize, usize) -> Option<Vec<Vec<(usize, usize)>>>,
            plan: &PrecomputedLigandSymmetryPlan,
            state: &mut EnumState,
        ) {
            if state.cap_hit_nodes || state.cap_hit_automorphisms {
                return;
            }
            if step == core_order.len() {
                state.core_automorphisms += 1;
                // Expand compatible leaf bijections across all core atoms
                let mut leaf_choices_per_core: Vec<Vec<Vec<(usize, usize)>>> =
                    Vec::with_capacity(core_order.len());
                for &u in core_order {
                    let Some(v) = state.map_q2r[u] else {
                        return;
                    };
                    let Some(bijs) = enumerate_leaf_bijections(u, v) else {
                        return;
                    };
                    leaf_choices_per_core.push(bijs);
                }

                fn expand_leaf_product(
                    c_idx: usize,
                    leaf_choices: &[Vec<Vec<(usize, usize)>>],
                    cur_map: &mut [usize],
                    plan: &PrecomputedLigandSymmetryPlan,
                    max_explicit_cap: usize,
                    state: &mut EnumState,
                ) {
                    if state.cap_hit_automorphisms {
                        return;
                    }
                    if c_idx == leaf_choices.len() {
                        if plan.check_3d_stereo_between_poses(
                            &plan.coords_ref,
                            &plan.coords_ref,
                            cur_map,
                        ) {
                            if state.explicit_perms.len() >= max_explicit_cap {
                                state.cap_hit_automorphisms = true;
                                return;
                            }
                            state.explicit_perms.push(cur_map.to_vec());
                        }
                        return;
                    }
                    for bij in &leaf_choices[c_idx] {
                        for &(qu, rv) in bij {
                            cur_map[qu] = rv;
                        }
                        expand_leaf_product(
                            c_idx + 1,
                            leaf_choices,
                            cur_map,
                            plan,
                            max_explicit_cap,
                            state,
                        );
                        if state.cap_hit_automorphisms {
                            return;
                        }
                    }
                }

                let mut base_map = vec![0usize; plan.num_atoms];
                for &u in core_order {
                    base_map[u] = state.map_q2r[u].unwrap();
                }
                expand_leaf_product(
                    0,
                    &leaf_choices_per_core,
                    &mut base_map,
                    plan,
                    max_explicit_automorphisms_cap,
                    state,
                );
                return;
            }

            if state.nodes_visited >= max_core_nodes_cap {
                state.cap_hit_nodes = true;
                return;
            }
            state.nodes_visited += 1;
            let u = core_order[step];
            for &v in &candidates[u] {
                if state.used_r[v] {
                    continue;
                }
                let mut adj_ok = true;
                for &nb_u in &nbs[u] {
                    if let Some(nb_v) = state.map_q2r[nb_u] {
                        if !adj[v][nb_v] || bo_mat[u][nb_u] != bo_mat[v][nb_v] {
                            adj_ok = false;
                            break;
                        }
                    }
                }
                if !adj_ok {
                    continue;
                }
                if enumerate_leaf_bijections(u, v).is_none() {
                    continue;
                }
                state.map_q2r[u] = Some(v);
                state.used_r[v] = true;
                dfs_core(
                    step + 1,
                    core_order,
                    candidates,
                    nbs,
                    adj,
                    bo_mat,
                    max_core_nodes_cap,
                    max_explicit_automorphisms_cap,
                    enumerate_leaf_bijections,
                    plan,
                    state,
                );
                state.used_r[v] = false;
                state.map_q2r[u] = None;
                if state.cap_hit_nodes || state.cap_hit_automorphisms {
                    return;
                }
            }
        }

        let mut state = EnumState {
            map_q2r: vec![None; n],
            used_r: vec![false; n],
            nodes_visited: 0,
            core_automorphisms: 0,
            cap_hit_nodes: false,
            cap_hit_automorphisms: false,
            explicit_perms: Vec::new(),
        };

        dfs_core(
            0,
            &core_order,
            &candidates,
            &nbs,
            &adj,
            &bo_mat,
            max_core_nodes_cap,
            max_explicit_automorphisms_cap,
            &enumerate_leaf_bijections,
            &plan,
            &mut state,
        );

        if state.cap_hit_nodes {
            return Err(StrictRmsdError::MappingCapExceeded {
                visited: state.nodes_visited,
                cap: max_core_nodes_cap,
            });
        }
        if state.cap_hit_automorphisms {
            return Err(StrictRmsdError::MappingCapExceeded {
                visited: state.explicit_perms.len(),
                cap: max_explicit_automorphisms_cap,
            });
        }
        if state.explicit_perms.is_empty() {
            return Err(StrictRmsdError::NoGraphIsomorphism);
        }

        plan.core_nodes_visited = state.nodes_visited;
        plan.core_automorphism_count = state.core_automorphisms;
        plan.explicit_automorphisms = state.explicit_perms;
        Ok(plan)
    }

    /// Evaluates the minimum Euclidean distance (`Å`) between non-local (`>= 5` covalent bonds apart)
    /// scaffold-locked virtual hydrogens for `pose_coords` using the precomputed ligand topology tables.
    pub fn min_nonlocal_scaffold_locked_virtual_hh_dist(&self, pose_coords: &[[f64; 3]]) -> f64 {
        crate::io::evaluate_nonlocal_scaffold_locked_virtual_hh_dist(
            self.num_atoms,
            &self.scaffold_locked_virtual_h_sites,
            &self.nonlocal_locked_site_pairs,
            pose_coords,
        )
    }

    /// Checks 3D stereochemistry (`R/S` tetrahedral centers, coupled ring stereocenters, and `E/Z` double bonds)
    /// between `pred_coords` and `ref_coords` under atom permutation `full_map`.
    pub fn check_3d_stereo_between_poses(
        &self,
        pred_coords: &[[f64; 3]],
        ref_coords: &[[f64; 3]],
        full_map: &[usize],
    ) -> bool {
        for cc in &self.chiral_centers {
            let u = cc.center_atom;
            let pred_nbs: Vec<[f64; 3]> =
                cc.neighbor_atoms.iter().map(|&w| pred_coords[w]).collect();
            let ref_nbs: Vec<[f64; 3]> = cc
                .neighbor_atoms
                .iter()
                .map(|&w| ref_coords[full_map[w]])
                .collect();
            let v_pred = signed_tetrahedral_volume(pred_coords[u], &pred_nbs);
            let v_ref = signed_tetrahedral_volume(ref_coords[full_map[u]], &ref_nbs);
            if v_pred.abs() > 0.05 && v_ref.abs() > 0.05 && v_pred * v_ref < 0.0 {
                return false;
            }
        }
        if self.coupled_ring_centers.len() >= 2 {
            let mut block_signs: Vec<(usize, i32)> = Vec::new();
            for rc in &self.coupled_ring_centers {
                let u = rc.center_atom;
                let pred_nbs: Vec<[f64; 3]> =
                    rc.neighbor_atoms.iter().map(|&w| pred_coords[w]).collect();
                let ref_nbs: Vec<[f64; 3]> = rc
                    .neighbor_atoms
                    .iter()
                    .map(|&w| ref_coords[full_map[w]])
                    .collect();
                let v_pred = signed_tetrahedral_volume(pred_coords[u], &pred_nbs);
                let v_ref = signed_tetrahedral_volume(ref_coords[full_map[u]], &ref_nbs);
                if v_pred.abs() > 0.05 && v_ref.abs() > 0.05 {
                    let s = if v_pred * v_ref > 0.0 { 1 } else { -1 };
                    if let Some(&(_, prev_s)) =
                        block_signs.iter().find(|&&(b, _)| b == rc.ring_block_id)
                    {
                        if prev_s != s {
                            return false;
                        }
                    } else {
                        block_signs.push((rc.ring_block_id, s));
                    }
                }
            }
        }
        for ez in &self.ez_double_bonds {
            let cos_p = double_bond_dihedral_cos(
                pred_coords[ez.subst_a],
                pred_coords[ez.atom_u],
                pred_coords[ez.atom_w],
                pred_coords[ez.subst_d],
            );
            let cos_r = double_bond_dihedral_cos(
                ref_coords[full_map[ez.subst_a]],
                ref_coords[full_map[ez.atom_u]],
                ref_coords[full_map[ez.atom_w]],
                ref_coords[full_map[ez.subst_d]],
            );
            if cos_p.abs() > 0.5 && cos_r.abs() > 0.5 && cos_p * cos_r < 0.0 {
                return false;
            }
        }
        true
    }

    /// Upfront per-pose validation gate (must be called BEFORE centroid computation or centroid pruning).
    /// Checks:
    /// 1. `pose.len() == self.num_atoms`
    /// 2. All `[x, y, z]` coordinates are finite
    /// 3. Covalent bond lengths in `self.bond_pairs` are within `[0.40, 3.00] A`
    /// 4. 3D stereochemistry (`R/S` tetrahedral, coupled ring, and `E/Z` double bonds) matches `self.coords_ref`
    ///    for at least one valid graph automorphism (including the identity canonical atom order).
    pub fn validate_pose_upfront(&self, pose: &[[f64; 3]]) -> Result<(), PoseValidationError> {
        if pose.is_empty() {
            return Err(PoseValidationError::EmptyPose);
        }
        if pose.len() != self.num_atoms {
            return Err(PoseValidationError::AtomCountMismatch {
                expected_atoms: self.num_atoms,
                actual_atoms: pose.len(),
            });
        }
        for (i, p) in pose.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(PoseValidationError::NonFiniteCoordinate { atom_idx: i });
            }
        }
        for &[u, v] in &self.bond_pairs {
            let dx = pose[u][0] - pose[v][0];
            let dy = pose[u][1] - pose[v][1];
            let dz = pose[u][2] - pose[v][2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if !(0.40..=3.00).contains(&d) {
                return Err(PoseValidationError::BrokenCovalentBondGeometry {
                    atom_u: u,
                    atom_v: v,
                    distance_millia: (d * 1000.0).round() as u64,
                });
            }
        }
        let any_stereo_ok = self
            .explicit_automorphisms
            .iter()
            .any(|perm| self.check_3d_stereo_between_poses(pose, &self.coords_ref, perm));
        if !any_stereo_ok {
            return Err(PoseValidationError::StereochemistryMismatch {
                detail: "3D tetrahedral R/S or double-bond E/Z parity inverted relative to reference ligand topology".to_string(),
            });
        }
        Ok(())
    }

    /// Evaluates unaligned receptor-frame `d_sym(pose_a, pose_b)` over the precomputed chemistry-checked
    /// automorphism table, verifying 3D stereochemical compatibility and never falling back to identity RMSD.
    pub fn d_sym_checked(
        &self,
        pose_a: &[[f64; 3]],
        pose_b: &[[f64; 3]],
    ) -> Result<(f64, usize), StrictRmsdError> {
        if pose_a.is_empty() || pose_b.is_empty() || self.num_atoms == 0 {
            return Err(StrictRmsdError::EmptyInput);
        }
        if pose_a.len() != self.num_atoms || pose_b.len() != self.num_atoms {
            return Err(StrictRmsdError::AtomCountMismatch {
                pred_len: pose_a.len(),
                ref_len: pose_b.len(),
                query_atoms: self.num_atoms,
                ref_atoms: self.num_atoms,
            });
        }
        for p in pose_a.iter().chain(pose_b.iter()) {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(StrictRmsdError::NaNCoordinate);
            }
        }
        if self.explicit_automorphisms.len() > self.max_explicit_automorphisms_cap {
            return Err(StrictRmsdError::MappingCapExceeded {
                visited: self.explicit_automorphisms.len(),
                cap: self.max_explicit_automorphisms_cap,
            });
        }

        let inv_n = 1.0 / (self.num_atoms as f64);
        let mut best_sum_sq = f64::INFINITY;
        let mut any_stereo_valid = false;
        let mut perms_evaluated = 0usize;

        for perm in &self.explicit_automorphisms {
            perms_evaluated += 1;
            if !self.check_3d_stereo_between_poses(pose_a, pose_b, perm) {
                continue;
            }
            any_stereo_valid = true;
            let mut sum_sq = 0.0;
            for (i, &mapped_j) in perm.iter().enumerate() {
                let pa = pose_a[i];
                let pb = pose_b[mapped_j];
                let dx = pa[0] - pb[0];
                let dy = pa[1] - pb[1];
                let dz = pa[2] - pb[2];
                sum_sq += dx * dx + dy * dy + dz * dz;
                if sum_sq >= best_sum_sq {
                    break;
                }
            }
            if sum_sq < best_sum_sq {
                best_sum_sq = sum_sq;
            }
        }

        if !any_stereo_valid || !best_sum_sq.is_finite() {
            return Err(StrictRmsdError::StereochemistryMismatch);
        }
        Ok(((best_sum_sq * inv_n).sqrt(), perms_evaluated))
    }

    /// Cross-checks `d_sym_checked` against `crate::io::compute_strict_symmetry_rmsd_with_cap`
    /// and returns `(table_rmsd, isomorphism_rmsd, abs_diff)`.
    pub fn verify_exact_parity_with_io_strict_rmsd(
        &self,
        pose_a: &[[f64; 3]],
        pose_b: &[[f64; 3]],
        topo: &MoleculeTopology,
    ) -> Result<(f64, f64, f64), StrictRmsdError> {
        let (r_table, _) = self.d_sym_checked(pose_a, pose_b)?;
        let r_iso = compute_strict_symmetry_rmsd_with_cap(
            pose_a,
            topo,
            pose_b,
            topo,
            self.max_core_nodes_cap,
        )?;
        Ok((r_table, r_iso, (r_table - r_iso).abs()))
    }
}

fn default_eclipsed_rotor_tau() -> f64 {
    1.0
}

/// Frozen pilot parameters from `FROZEN_12_DEV_72_CALL_PILOT_PLAN.json`, R6 `TOR_PRIOR_ALPHA_MINUS3`,
/// and R8 `R8_H1_4G_ECLIPSED_ROTOR_BRAKE`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrozenS03PilotConfig {
    pub beta_score_units: f64,
    #[serde(default)]
    pub tor_prior_alpha_score_units: f64,
    #[serde(default)]
    pub eclipsed_rotor_beta_score_units: f64,
    #[serde(default = "default_eclipsed_rotor_tau")]
    pub eclipsed_rotor_tau_unit: f64,
    pub delta_angstrom: f64,
    pub c_b_score_units: f64,
    pub b0_center_prior_retained: bool,
    pub physical_invalid_penalty_score_units: f64,
    pub intra_group_dedup_angstrom: f64,
    pub union_dedup_angstrom: f64,
    pub nms_angstrom: f64,
    pub max_output_poses: usize,
    pub use_centroid_lower_bound_prefilter: bool,
    pub pose_failure_policy: PoseFailurePolicy,
}

impl Default for FrozenS03PilotConfig {
    fn default() -> Self {
        Self {
            beta_score_units: 0.35,
            tor_prior_alpha_score_units: 0.0,
            eclipsed_rotor_beta_score_units: 0.0,
            eclipsed_rotor_tau_unit: 1.0,
            delta_angstrom: 1.50,
            c_b_score_units: 2.10,
            b0_center_prior_retained: true,
            physical_invalid_penalty_score_units: 500.0,
            intra_group_dedup_angstrom: 0.25,
            union_dedup_angstrom: 0.25,
            nms_angstrom: 1.50,
            max_output_poses: 10,
            use_centroid_lower_bound_prefilter: true,
            pose_failure_policy: PoseFailurePolicy::StrictAbortPoolOnAnyMalformedPose,
        }
    }
}

/// Computational seeding family of an independent start group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StartGroupSeedingFamily {
    CliqueSlot0,
    TorsionAnnealed,
    PrincipalAxisGroove,
    CanonClique,
    CanonAnnealed,
    CanonPrincipalAxisGroove,
    CanonRingBridge,
}

/// Member pose inside a computational start-group basin archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealStartGroupMemberPose {
    pub pose_id: String,
    pub walker_id: u32,
    pub trajectory_id: String,
    pub post_lbfgs_energy_kcal_mol: f64,
    pub heavy_coords: Vec<[f64; 3]>,
    #[serde(default)]
    pub origin: Option<PoseOriginIdentity>,
}

/// Real computational start-group basin record emitted at runtime before NMS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealStartGroupBasinArchive {
    pub group_id: String,
    pub run_id: String,
    pub branch_id: RuntimeBranchId,
    pub seeding_family: StartGroupSeedingFamily,
    #[serde(default)]
    pub origin_tracking_mode: ProvenanceOriginTrackingMode,
    #[serde(default)]
    pub rng_proof: Option<RuntimeRngProvenanceProof>,
    pub rng_stream_seed: u64,
    pub atom_order_convention: AtomOrderConvention,
    pub ligand_topology_sha256: String,
    pub weight_wb: f64,
    pub max_group_member_cap: usize,
    pub raw_generated_trajectory_count: usize,
    pub dropped_or_capped_member_count: usize,
    pub is_lossy_truncated: bool,
    pub member_poses: Vec<RealStartGroupMemberPose>,
}

/// Complete score breakdown for a pre-NMS union candidate pose.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealCandidateScoreComponents {
    pub traj_energy_kcal_mol: f64,
    pub base_rerank_score_without_branch_or_penalty_units: f64,
    pub b0_center_prior_ec_units: f64,
    pub track2_branch_prior_cb_units: f64,
    pub physical_all_valid: bool,
    pub physical_validity_penalty_units: f64,
    pub b0_total_score_units: f64,
    #[serde(default)]
    pub tor_prior_unit: f64,
    #[serde(default)]
    pub tor_prior_alpha_score_units: f64,
    #[serde(default)]
    pub tor_prior_adjustment_units: f64,
    #[serde(default)]
    pub tor_max_single_bond: f64,
    #[serde(default)]
    pub eclipsed_rotor_beta_score_units: f64,
    #[serde(default = "default_eclipsed_rotor_tau")]
    pub eclipsed_rotor_tau_unit: f64,
    #[serde(default)]
    pub eclipsed_rotor_excess: f64,
    #[serde(default)]
    pub eclipsed_rotor_penalty_score_units: f64,
    pub s03_group_votes: Vec<u8>,
    pub s03_group_min_d_sym_angstrom: Vec<f64>,
    pub s03_supported_weight_numerator: f64,
    pub s03_total_weight_denominator: f64,
    pub s03_consensus_fraction_c: f64,
    pub s03_consensus_bonus_units: f64,
    pub total_selector_score_units: f64,
}

/// Pre-NMS candidate record in the union pool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealPreNmsUnionCandidate {
    pub pose_id: String,
    pub pre_nms_union_idx: usize,
    pub branch_id: RuntimeBranchId,
    pub start_group_id: String,
    pub walker_id: u32,
    pub trajectory_id: String,
    pub rng_stream_seed: u64,
    #[serde(default)]
    pub origin: Option<PoseOriginIdentity>,
    #[serde(default)]
    pub tor_max_single_bond: f64,
    #[serde(default)]
    pub eclipsed_rotor_beta_score_units: f64,
    #[serde(default = "default_eclipsed_rotor_tau")]
    pub eclipsed_rotor_tau_unit: f64,
    #[serde(default)]
    pub eclipsed_rotor_excess: f64,
    #[serde(default)]
    pub eclipsed_rotor_penalty_score_units: f64,
    pub heavy_coords: Vec<[f64; 3]>,
    pub score_components: RealCandidateScoreComponents,
}

/// Pre-to-post-NMS survival mapping record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealPreToPostNmsSurvivalRecord {
    pub pose_id: String,
    pub pre_nms_union_idx: usize,
    pub pre_nms_rank: usize,
    pub kept_after_union_dedup_0p25a: bool,
    pub dedup_dropped_by_pose_id: Option<String>,
    pub kept_after_nms_1p50a: bool,
    pub post_nms_rank: Option<usize>,
    pub suppressed_by_pose_id: Option<String>,
    pub suppressed_by_branch_id: Option<RuntimeBranchId>,
    pub suppressed_rmsd_angstrom: Option<f64>,
}

/// Complete serialized trace archive emitted by `B0_STRATEGY_B_TRACE`, `S03_NATIVE_TRACE`,
/// `TOR_PRIOR_ALPHA_MINUS3_TRACE`, or `R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealNativePreNmsTraceArchive {
    pub schema_version: String,
    pub job_id: String,
    pub run_id: String,
    pub complex_id: String,
    pub panel: String,
    pub seed_id: u64,
    pub arm: String,
    #[serde(default)]
    pub eclipsed_rotor_beta_score_units: f64,
    #[serde(default = "default_eclipsed_rotor_tau")]
    pub eclipsed_rotor_tau_unit: f64,
    pub frozen_config: FrozenS03PilotConfig,
    pub atom_order_convention: AtomOrderConvention,
    #[serde(default)]
    pub canonical_to_original_atom_indices: Vec<usize>,
    #[serde(default)]
    pub original_to_canonical_atom_indices: Vec<usize>,
    #[serde(default)]
    pub atom_map_sha256: String,
    pub expected_heavy_atoms: usize,
    pub explicit_automorphism_count: usize,
    pub automorphism_cap: usize,
    pub receptor_sha256: String,
    pub ligand_sha256: String,
    pub box_sha256: String,
    pub input_command_sha256: String,
    pub source_tree_sha256: String,
    pub binary_sha256: String,
    pub main_weights_sha256: String,
    pub track2_weights_sha256: String,
    pub ligand_topology_sha256: String,
    pub pre_selector_union_pool_sha256: String,
    pub max_pre_nms_candidates_cap: usize,
    pub start_groups: Vec<RealStartGroupBasinArchive>,
    pub pre_nms_candidates: Vec<RealPreNmsUnionCandidate>,
    pub pre_nms_to_post_nms_map: Vec<RealPreToPostNmsSurvivalRecord>,
    pub post_nms_top10_pose_ids: Vec<String>,
    pub selected_top1_pose_id: String,
    pub selected_top1_pre_nms_idx: usize,
    pub selected_top1_total_score_units: f64,
    pub quarantined_candidates: Vec<QuarantinedPoseAuditRecord>,
    pub quarantined_group_members: Vec<QuarantinedPoseAuditRecord>,
    pub union_dedup_dropped_count: usize,
    pub nms_suppressed_count: usize,
    pub total_d_sym_calls: usize,
    pub total_automorphism_perms_evaluated: usize,
    pub total_centroid_pruned_pairs: usize,
}

fn is_valid_64hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn compute_centroid(pose: &[[f64; 3]]) -> [f64; 3] {
    let inv_n = 1.0 / (pose.len().max(1) as f64);
    let mut c = [0.0_f64; 3];
    for p in pose {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    [c[0] * inv_n, c[1] * inv_n, c[2] * inv_n]
}

pub fn centroid_distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Evaluates the unified native S03 / B0 selector on a `RealNativePreNmsTraceArchive`,
/// enforcing all upfront validation gates (`S03-A01`, `S03-A02`, `S03-A03`, `NATIVE-S03-PROV-01`,
/// `NATIVE-S03-PROV-02`, disjoint `trajectory_id` across start groups, non-lossy start-group caps,
/// and provenance hash checks) BEFORE centroid pruning.
pub fn evaluate_native_pre_nms_archive(
    archive: &RealNativePreNmsTraceArchive,
    sym_plan: &PrecomputedLigandSymmetryPlan,
) -> Result<RealNativePreNmsTraceArchive, String> {
    if archive.run_id.trim().is_empty() || archive.complex_id.trim().is_empty() || archive.job_id.trim().is_empty() {
        return Err("EmptyJobRunOrComplexId".to_string());
    }
    if archive.expected_heavy_atoms == 0 || archive.expected_heavy_atoms != sym_plan.num_atoms {
        return Err(format!(
            "ExpectedHeavyAtomsMismatch: archive={} plan={}",
            archive.expected_heavy_atoms, sym_plan.num_atoms
        ));
    }
    if archive.atom_order_convention == AtomOrderConvention::CanonicalMorganWl
        || !archive.canonical_to_original_atom_indices.is_empty()
        || !archive.original_to_canonical_atom_indices.is_empty()
        || !archive.atom_map_sha256.is_empty()
    {
        let n = sym_plan.num_atoms;
        if archive.canonical_to_original_atom_indices.len() != n
            || archive.original_to_canonical_atom_indices.len() != n
        {
            return Err(format!(
                "DEV-PROV-ATOMORDER-02 AtomMapLengthMismatch: canon_to_orig={} orig_to_canon={} expected={}",
                archive.canonical_to_original_atom_indices.len(),
                archive.original_to_canonical_atom_indices.len(),
                n
            ));
        }
        for c in 0..n {
            let orig = archive.canonical_to_original_atom_indices[c];
            if orig >= n || archive.original_to_canonical_atom_indices[orig] != c {
                return Err(format!(
                    "DEV-PROV-ATOMORDER-02 NonBijectiveAtomOrderMap at canon_idx={c} orig_idx={orig}"
                ));
            }
        }
        let expected_map_sha =
            compute_atom_map_sha256(&archive.canonical_to_original_atom_indices);
        if !is_valid_64hex(&archive.atom_map_sha256)
            || archive.atom_map_sha256 != expected_map_sha
        {
            return Err(format!(
                "DEV-PROV-ATOMORDER-02 AtomMapSha256Mismatch: got='{}' expected='{}'",
                archive.atom_map_sha256, expected_map_sha
            ));
        }
        if !sym_plan.expected_canonical_to_original_atom_indices.is_empty()
            && (archive.canonical_to_original_atom_indices
                != sym_plan.expected_canonical_to_original_atom_indices
                || archive.original_to_canonical_atom_indices
                    != sym_plan.expected_original_to_canonical_atom_indices
                || archive.atom_map_sha256 != sym_plan.expected_atom_map_sha256)
        {
            return Err(format!(
                "DEV-PROV-ATOMORDER-02 QueryTopologyAtomMapBindingMismatch: archive_sha='{}' expected_query_sha='{}'",
                archive.atom_map_sha256, sym_plan.expected_atom_map_sha256
            ));
        }
    }
    for (field, val) in [
        ("receptor_sha256", &archive.receptor_sha256),
        ("ligand_sha256", &archive.ligand_sha256),
        ("box_sha256", &archive.box_sha256),
        ("input_command_sha256", &archive.input_command_sha256),
        ("source_tree_sha256", &archive.source_tree_sha256),
        ("binary_sha256", &archive.binary_sha256),
        ("main_weights_sha256", &archive.main_weights_sha256),
        ("track2_weights_sha256", &archive.track2_weights_sha256),
        ("ligand_topology_sha256", &archive.ligand_topology_sha256),
        ("pre_selector_union_pool_sha256", &archive.pre_selector_union_pool_sha256),
    ] {
        if !is_valid_64hex(val) {
            return Err(format!("InvalidSha256Hex({field}): '{val}'"));
        }
    }

    let cfg = archive.frozen_config;
    if !cfg.beta_score_units.is_finite() || cfg.beta_score_units < 0.0 {
        return Err(format!("NonFiniteOrNegativeBeta: {}", cfg.beta_score_units));
    }
    if !cfg.tor_prior_alpha_score_units.is_finite() {
        return Err(format!(
            "NonFiniteTorPriorAlpha: {}",
            cfg.tor_prior_alpha_score_units
        ));
    }
    if !cfg.eclipsed_rotor_beta_score_units.is_finite()
        || cfg.eclipsed_rotor_beta_score_units < 0.0
        || !archive.eclipsed_rotor_beta_score_units.is_finite()
        || archive.eclipsed_rotor_beta_score_units < 0.0
    {
        return Err(format!(
            "NonFiniteOrNegativeEclipsedRotorBeta: cfg={} archive={}",
            cfg.eclipsed_rotor_beta_score_units, archive.eclipsed_rotor_beta_score_units
        ));
    }
    if !cfg.eclipsed_rotor_tau_unit.is_finite()
        || cfg.eclipsed_rotor_tau_unit < 0.0
        || !archive.eclipsed_rotor_tau_unit.is_finite()
        || archive.eclipsed_rotor_tau_unit < 0.0
    {
        return Err(format!(
            "NonFiniteOrNegativeEclipsedRotorTau: cfg={} archive={}",
            cfg.eclipsed_rotor_tau_unit, archive.eclipsed_rotor_tau_unit
        ));
    }
    if !cfg.delta_angstrom.is_finite() || cfg.delta_angstrom <= 0.0 {
        return Err(format!("InvalidDelta: {}", cfg.delta_angstrom));
    }
    if !cfg.b0_center_prior_retained || (cfg.c_b_score_units - 2.10).abs() > 1e-9 {
        return Err(format!(
            "FrozenPilotInvariantsViolated: b0_center_prior_retained={} c_b={}",
            cfg.b0_center_prior_retained, cfg.c_b_score_units
        ));
    }

    let (effective_beta, effective_tor_alpha, effective_eclipsed_beta, effective_eclipsed_tau) =
        match archive.arm.as_str() {
            "B0_STRATEGY_B_TRACE" => {
                if cfg.tor_prior_alpha_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "B0ArmNonZeroTorPriorAlphaRejected: {}",
                        cfg.tor_prior_alpha_score_units
                    ));
                }
                if cfg.eclipsed_rotor_beta_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "B0ArmNonZeroEclipsedBetaRejected: {}",
                        cfg.eclipsed_rotor_beta_score_units
                    ));
                }
                (0.0, 0.0, 0.0, cfg.eclipsed_rotor_tau_unit)
            }
            "S03_NATIVE_TRACE" => {
                if cfg.tor_prior_alpha_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "S03ArmNonZeroTorPriorAlphaRejected: {}",
                        cfg.tor_prior_alpha_score_units
                    ));
                }
                if cfg.eclipsed_rotor_beta_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "S03ArmNonZeroEclipsedBetaRejected: {}",
                        cfg.eclipsed_rotor_beta_score_units
                    ));
                }
                (cfg.beta_score_units, 0.0, 0.0, cfg.eclipsed_rotor_tau_unit)
            }
            "TOR_PRIOR_ALPHA_MINUS3_TRACE" => {
                if cfg.beta_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "TorPriorArmNonZeroBetaRejected: beta={}",
                        cfg.beta_score_units
                    ));
                }
                if (cfg.tor_prior_alpha_score_units - (-3.0)).abs() > 1e-9 {
                    return Err(format!(
                        "TorPriorArmInvalidAlpha: got={} expected=-3.0",
                        cfg.tor_prior_alpha_score_units
                    ));
                }
                if cfg.eclipsed_rotor_beta_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "TorPriorArmNonZeroEclipsedBetaRejected: eclipsed_beta={}",
                        cfg.eclipsed_rotor_beta_score_units
                    ));
                }
                (0.0, cfg.tor_prior_alpha_score_units, 0.0, cfg.eclipsed_rotor_tau_unit)
            }
            "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE" | "R8_H1_4G_ECLIPSED_ROTOR_BRAKE" => {
                if cfg.beta_score_units.abs() > 1e-12 {
                    return Err(format!(
                        "R8EclipsedBrakeArmNonZeroS03BetaRejected: beta={}",
                        cfg.beta_score_units
                    ));
                }
                if (cfg.tor_prior_alpha_score_units - (-3.0)).abs() > 1e-9 {
                    return Err(format!(
                        "R8EclipsedBrakeArmInvalidAlpha: got={} expected=-3.0",
                        cfg.tor_prior_alpha_score_units
                    ));
                }
                (
                    0.0,
                    cfg.tor_prior_alpha_score_units,
                    cfg.eclipsed_rotor_beta_score_units,
                    cfg.eclipsed_rotor_tau_unit,
                )
            }
            other => return Err(format!("UnknownPilotArm: '{other}'")),
        };

    if archive.start_groups.is_empty() {
        return Err("MissingPreNmsStartGroupArchivesFailClosed".to_string());
    }
    if archive.pre_nms_candidates.is_empty() {
        return Err("EmptyPreNmsCandidatesPool".to_string());
    }
    if archive.pre_nms_candidates.len() > archive.max_pre_nms_candidates_cap.max(1) {
        return Err(format!(
            "CandidatePoolCapExceeded: count={} cap={}",
            archive.pre_nms_candidates.len(),
            archive.max_pre_nms_candidates_cap
        ));
    }

    // 1. Validate all independent start groups and member poses upfront BEFORE centroid pruning
    //    (S03-A01, S03-A02, S03-A03, NATIVE-S03-PROV-01, NATIVE-S03-PROV-02).
    let mut seen_group_ids = BTreeSet::new();
    let mut trajectory_to_group: BTreeMap<String, String> = BTreeMap::new();
    let mut trajectory_to_member_meta: BTreeMap<String, (RuntimeBranchId, u32, u64, Option<PoseOriginIdentity>)> =
        BTreeMap::new();
    let mut quarantined_group_members = Vec::new();
    let mut validated_groups: Vec<(String, f64, Vec<Vec<[f64; 3]>>)> =
        Vec::with_capacity(archive.start_groups.len());
    let mut total_weight_wb = 0.0;

    for (g_idx, grp) in archive.start_groups.iter().enumerate() {
        if grp.group_id.trim().is_empty() {
            return Err(format!("S03-A01 EmptyStartGroupId at index {g_idx}"));
        }
        if !seen_group_ids.insert(grp.group_id.clone()) {
            return Err(format!(
                "S03-A01 DuplicateStartGroupId: group_id '{}' appears more than once",
                grp.group_id
            ));
        }
        if grp.run_id != archive.run_id {
            return Err(format!(
                "StartGroupRunIdMismatch: group '{}' has run_id '{}', expected '{}'",
                grp.group_id, grp.run_id, archive.run_id
            ));
        }
        if grp.origin_tracking_mode != ProvenanceOriginTrackingMode::CreationTimeTrackedPayload {
            return Err(format!(
                "NATIVE-S03-PROV-01 PostHocGroupAssignmentRejected: group '{}' has origin_tracking_mode {:?}",
                grp.group_id, grp.origin_tracking_mode
            ));
        }
        if grp.branch_id.expected_seeding_family() != grp.seeding_family {
            return Err(format!(
                "NATIVE-S03-PROV-01 BranchSeedingFamilyMismatch on group '{}': branch {:?} requires {:?}, got {:?}",
                grp.group_id,
                grp.branch_id,
                grp.branch_id.expected_seeding_family(),
                grp.seeding_family
            ));
        }
        let Some(ref grp_rng_proof) = grp.rng_proof else {
            return Err(format!(
                "NATIVE-S03-PROV-02 MissingRuntimeRngProvenanceProof on group '{}'",
                grp.group_id
            ));
        };
        grp_rng_proof.verify_against_cli_seed(archive.seed_id)?;
        if grp.rng_stream_seed != grp_rng_proof.seeder_rng_initial_state_u64 {
            return Err(format!(
                "NATIVE-S03-PROV-02 SyntheticGroupRngSeedRejected on group '{}': rng_stream_seed={:#x} does not match verified seeder_rng_initial_state_u64={:#x}",
                grp.group_id, grp.rng_stream_seed, grp_rng_proof.seeder_rng_initial_state_u64
            ));
        }
        if grp.ligand_topology_sha256 != archive.ligand_topology_sha256 {
            return Err(format!(
                "StartGroupTopologyHashMismatch on group '{}'",
                grp.group_id
            ));
        }
        if grp.atom_order_convention != archive.atom_order_convention {
            return Err(format!(
                "StartGroupAtomOrderMismatch on group '{}'",
                grp.group_id
            ));
        }
        if !grp.weight_wb.is_finite() || grp.weight_wb <= 0.0 {
            return Err(format!(
                "S03-A01 InvalidGroupWeight on group '{}': {}",
                grp.group_id, grp.weight_wb
            ));
        }
        if grp.is_lossy_truncated || grp.dropped_or_capped_member_count > 0 {
            return Err(format!(
                "LossyStartGroupCapRejectedFailClosed: group '{}' has is_lossy_truncated={} dropped={}",
                grp.group_id, grp.is_lossy_truncated, grp.dropped_or_capped_member_count
            ));
        }
        if grp.member_poses.is_empty() {
            return Err(format!(
                "S03-A02 EmptyStartGroupMemberPoses on group '{}'",
                grp.group_id
            ));
        }
        if grp.member_poses.len() > grp.max_group_member_cap.max(1) {
            return Err(format!(
                "StartGroupMemberCapExceeded on group '{}': count={} cap={}",
                grp.group_id,
                grp.member_poses.len(),
                grp.max_group_member_cap
            ));
        }

        let mut valid_members = Vec::with_capacity(grp.member_poses.len());
        for (m_idx, mp) in grp.member_poses.iter().enumerate() {
            if mp.trajectory_id.trim().is_empty() || mp.pose_id.trim().is_empty() {
                return Err(format!(
                    "EmptyMemberPoseOrTrajectoryId in group '{}' member {m_idx}",
                    grp.group_id
                ));
            }
            if let Some(prev_grp) = trajectory_to_group.get(&mp.trajectory_id) {
                if prev_grp != &grp.group_id {
                    return Err(format!(
                        "S03-A01 SharedTrajectoryAcrossGroups: trajectory_id '{}' appears in both '{}' and '{}'",
                        mp.trajectory_id, prev_grp, grp.group_id
                    ));
                }
            }
            if let Some(ref mp_origin) = mp.origin {
                if mp_origin.origin_tracking_mode
                    != ProvenanceOriginTrackingMode::CreationTimeTrackedPayload
                {
                    return Err(format!(
                        "NATIVE-S03-PROV-01 MemberPostHocOriginRejected in group '{}' member {m_idx}: {:?}",
                        grp.group_id, mp_origin.origin_tracking_mode
                    ));
                }
                if mp_origin.run_id != archive.run_id
                    || mp_origin.group_id != grp.group_id
                    || mp_origin.branch_id != grp.branch_id
                    || mp_origin.seeding_family != grp.seeding_family
                    || mp_origin.trajectory_id != mp.trajectory_id
                    || mp_origin.producer_walker_slot != mp.walker_id
                {
                    return Err(format!(
                        "NATIVE-S03-PROV-01/02 MemberOriginIdentityMismatch in group '{}' member {m_idx} ('{}')",
                        grp.group_id, mp.pose_id
                    ));
                }
                mp_origin.rng_proof.verify_against_cli_seed(archive.seed_id)?;
                if mp_origin.rng_proof.seeder_rng_initial_state_u64 != grp.rng_stream_seed {
                    return Err(format!(
                        "NATIVE-S03-PROV-02 MemberOriginRngStateMismatch in group '{}' member {m_idx}",
                        grp.group_id
                    ));
                }
            }
            if !trajectory_to_group.contains_key(&mp.trajectory_id) {
                trajectory_to_group.insert(mp.trajectory_id.clone(), grp.group_id.clone());
                trajectory_to_member_meta.insert(
                    mp.trajectory_id.clone(),
                    (
                        grp.branch_id,
                        mp.walker_id,
                        grp.rng_stream_seed,
                        mp.origin.clone(),
                    ),
                );
            }

            // Atom count mismatch is ALWAYS a structural contract error (S03-A02).
            if mp.heavy_coords.len() != sym_plan.num_atoms {
                return Err(format!(
                    "S03-A02 PoseAtomCountMismatch (start_groups[{g_idx}]('{}').member_poses[{m_idx}]): expected {} heavy atoms, got {}",
                    grp.group_id,
                    sym_plan.num_atoms,
                    mp.heavy_coords.len()
                ));
            }

            match sym_plan.validate_pose_upfront(&mp.heavy_coords) {
                Ok(()) => valid_members.push(mp.heavy_coords.clone()),
                Err(err) => match cfg.pose_failure_policy {
                    PoseFailurePolicy::StrictAbortPoolOnAnyMalformedPose => {
                        return Err(format!(
                            "S03-A02/A03 UpfrontGroupPoseValidationError (group '{}' member {m_idx} '{}'): {:?}",
                            grp.group_id, mp.pose_id, err
                        ));
                    }
                    PoseFailurePolicy::QuarantineMalformedPoseWithAuditCounter => {
                        quarantined_group_members.push(QuarantinedPoseAuditRecord {
                            location: format!("start_groups[{g_idx}]('{}').member_poses[{m_idx}]", grp.group_id),
                            pose_id: mp.pose_id.clone(),
                            error: err,
                        });
                    }
                },
            }
        }

        if valid_members.is_empty() {
            return Err(format!(
                "AllMemberPosesQuarantinedInStartGroup '{}'",
                grp.group_id
            ));
        }
        total_weight_wb += grp.weight_wb;
        validated_groups.push((grp.group_id.clone(), grp.weight_wb, valid_members));
    }

    // 2. Validate all pre-NMS union candidates upfront BEFORE centroid pruning.
    let mut seen_pose_ids = BTreeSet::new();
    let mut seen_candidate_trajectories = BTreeSet::new();
    let mut quarantined_candidates = Vec::new();
    let mut active_candidates: Vec<RealPreNmsUnionCandidate> =
        Vec::with_capacity(archive.pre_nms_candidates.len());

    for (c_idx, cand) in archive.pre_nms_candidates.iter().enumerate() {
        if cand.pose_id.trim().is_empty() {
            return Err(format!("EmptyCandidatePoseId at index {c_idx}"));
        }
        if !seen_pose_ids.insert(cand.pose_id.clone()) {
            return Err(format!("DuplicateCandidatePoseId: '{}'", cand.pose_id));
        }
        if !seen_group_ids.contains(&cand.start_group_id) {
            return Err(format!(
                "UnknownCandidateStartGroupId: candidate '{}' references unknown group '{}'",
                cand.pose_id, cand.start_group_id
            ));
        }
        let Some(prev_grp) = trajectory_to_group.get(&cand.trajectory_id) else {
            return Err(format!(
                "NATIVE-S03-PROV-01 UnregisteredCandidateTrajectoryId: candidate '{}' trajectory '{}' does not exist in start_groups",
                cand.pose_id, cand.trajectory_id
            ));
        };
        if prev_grp != &cand.start_group_id {
            return Err(format!(
                "CandidateTrajectoryGroupMismatch: candidate '{}' trajectory '{}' belongs to group '{}', not '{}'",
                cand.pose_id, cand.trajectory_id, prev_grp, cand.start_group_id
            ));
        }
        if !seen_candidate_trajectories.insert(cand.trajectory_id.clone()) {
            return Err(format!(
                "NATIVE-S03-PROV-01 CandidateTrajectoryCollapsedToSingleMember: trajectory_id '{}' is reused across multiple union candidates (e.g. synthetic m0 mapping)",
                cand.trajectory_id
            ));
        }
        if let Some((expected_br, expected_walker, expected_rng_seed, ref expected_origin)) =
            trajectory_to_member_meta.get(&cand.trajectory_id)
        {
            if cand.branch_id != *expected_br {
                return Err(format!(
                    "NATIVE-S03-PROV-01 CandidateBranchMismatchWithOriginMember on '{}': candidate branch {:?} != member branch {:?}",
                    cand.pose_id, cand.branch_id, expected_br
                ));
            }
            if cand.walker_id != *expected_walker {
                return Err(format!(
                    "NATIVE-S03-PROV-02 CandidateWalkerIdMismatchWithOriginMember on '{}': candidate walker_id={} != member walker_id={} (synthetic post-hoc walker_id rejected)",
                    cand.pose_id, cand.walker_id, expected_walker
                ));
            }
            if cand.rng_stream_seed != *expected_rng_seed {
                return Err(format!(
                    "NATIVE-S03-PROV-02 SyntheticCandidateRngSeedRejected on '{}': candidate rng_stream_seed={:#x} != verified group rng_stream_seed={:#x}",
                    cand.pose_id, cand.rng_stream_seed, expected_rng_seed
                ));
            }
            if let Some(ref c_origin) = cand.origin {
                if c_origin.origin_tracking_mode
                    != ProvenanceOriginTrackingMode::CreationTimeTrackedPayload
                {
                    return Err(format!(
                        "NATIVE-S03-PROV-01 CandidatePostHocOriginRejected on '{}': {:?}",
                        cand.pose_id, c_origin.origin_tracking_mode
                    ));
                }
                c_origin.rng_proof.verify_against_cli_seed(archive.seed_id)?;
                if let Some(ref m_origin) = expected_origin {
                    if c_origin != m_origin {
                        return Err(format!(
                            "NATIVE-S03-PROV-01/02 CandidateOriginPayloadDriftFromMember on '{}'",
                            cand.pose_id
                        ));
                    }
                }
            }
        }
        if cand.heavy_coords.len() != sym_plan.num_atoms {
            return Err(format!(
                "S03-A02 PoseAtomCountMismatch (candidate[{c_idx}] '{}'): expected {} heavy atoms, got {}",
                cand.pose_id,
                sym_plan.num_atoms,
                cand.heavy_coords.len()
            ));
        }
        if !cand
            .score_components
            .base_rerank_score_without_branch_or_penalty_units
            .is_finite()
            || !cand.score_components.b0_center_prior_ec_units.is_finite()
            || !cand.score_components.traj_energy_kcal_mol.is_finite()
            || !cand.score_components.tor_prior_unit.is_finite()
            || !cand.score_components.tor_max_single_bond.is_finite()
            || cand.score_components.tor_max_single_bond < 0.0
            || !cand.tor_max_single_bond.is_finite()
            || cand.tor_max_single_bond < 0.0
        {
            return Err(format!("NonFiniteCandidateBaseScore on '{}'", cand.pose_id));
        }

        match sym_plan.validate_pose_upfront(&cand.heavy_coords) {
            Ok(()) => active_candidates.push(cand.clone()),
            Err(err) => match cfg.pose_failure_policy {
                PoseFailurePolicy::StrictAbortPoolOnAnyMalformedPose => {
                    return Err(format!(
                        "S03-A02/A03 UpfrontCandidatePoseValidationError (candidate[{c_idx}] '{}'): {:?}",
                        cand.pose_id, err
                    ));
                }
                PoseFailurePolicy::QuarantineMalformedPoseWithAuditCounter => {
                    quarantined_candidates.push(QuarantinedPoseAuditRecord {
                        location: format!("pre_nms_candidates[{c_idx}]"),
                        pose_id: cand.pose_id.clone(),
                        error: err,
                    });
                }
            },
        }
    }

    if active_candidates.is_empty() {
        return Err("AllCandidatePosesQuarantinedInPool".to_string());
    }

    // 3. Intra-group member deduplication (0.25 A) with O(1) centroid lower bound prefilter.
    let mut total_d_sym_calls = 0usize;
    let mut total_perms_evaluated = 0usize;
    let mut total_centroid_pruned = 0usize;

    let mut dedup_groups: Vec<(String, f64, Vec<(Vec<[f64; 3]>, [f64; 3])>)> =
        Vec::with_capacity(validated_groups.len());
    for (gid, wb, members) in &validated_groups {
        let mut kept: Vec<(Vec<[f64; 3]>, [f64; 3])> = Vec::new();
        for m_pose in members {
            let m_cent = compute_centroid(m_pose);
            let mut is_dup = false;
            if cfg.intra_group_dedup_angstrom > 0.0 {
                for (ref_p, ref_cent) in &kept {
                    if cfg.use_centroid_lower_bound_prefilter
                        && centroid_distance(&m_cent, ref_cent) >= cfg.intra_group_dedup_angstrom
                    {
                        total_centroid_pruned += 1;
                        continue;
                    }
                    total_d_sym_calls += 1;
                    let (d, n_p) = sym_plan
                        .d_sym_checked(m_pose, ref_p)
                        .map_err(|e| format!("S03-A03 StrictSymmetryRmsdError in intra-group dedup: {e:?}"))?;
                    total_perms_evaluated += n_p;
                    if d < cfg.intra_group_dedup_angstrom {
                        is_dup = true;
                        break;
                    }
                }
            }
            if !is_dup {
                kept.push((m_pose.clone(), m_cent));
            }
        }
        dedup_groups.push((gid.clone(), *wb, kept));
    }

    // 4. Evaluate S03 consensus support C(j) and total score S_new(j) = S_B0(j) + effective_tor_alpha * tor_prior_unit(j) - effective_beta * C(j).
    for cand in &mut active_candidates {
        let cand_cent = compute_centroid(&cand.heavy_coords);
        let mut votes = Vec::with_capacity(dedup_groups.len());
        let mut min_dists = Vec::with_capacity(dedup_groups.len());
        let mut supported_weight_num = 0.0;

        for (_gid, wb, members) in &dedup_groups {
            let mut min_d = f64::INFINITY;
            let mut min_centroid_d = f64::INFINITY;
            for (m_pose, m_cent) in members {
                let c_dist = centroid_distance(&cand_cent, m_cent);
                if c_dist < min_centroid_d {
                    min_centroid_d = c_dist;
                }
                if cfg.use_centroid_lower_bound_prefilter && c_dist >= cfg.delta_angstrom {
                    total_centroid_pruned += 1;
                    continue;
                }
                total_d_sym_calls += 1;
                let (d, n_p) = sym_plan
                    .d_sym_checked(&cand.heavy_coords, m_pose)
                    .map_err(|e| format!("S03-A03 StrictSymmetryRmsdError in candidate-group eval: {e:?}"))?;
                total_perms_evaluated += n_p;
                if d < min_d {
                    min_d = d;
                }
            }
            let vote = if min_d < cfg.delta_angstrom { 1_u8 } else { 0_u8 };
            if vote == 1 {
                supported_weight_num += *wb;
            }
            votes.push(vote);
            min_dists.push(if min_d.is_finite() {
                min_d
            } else {
                min_centroid_d.max(999.0)
            });
        }

        let c_frac = supported_weight_num / total_weight_wb;
        let cb_term = if cand.branch_id.is_track2() {
            cfg.c_b_score_units
        } else {
            0.0
        };
        let min_locked_hh =
            sym_plan.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand.heavy_coords);
        if !min_locked_hh.is_finite() {
            return Err(format!(
                "NonFiniteScaffoldLockedVirtualHHDistance on '{}'",
                cand.pose_id
            ));
        }
        let phys_all_valid = cand.score_components.physical_all_valid
            && min_locked_hh >= crate::io::MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM;
        let phys_pen = if phys_all_valid {
            0.0
        } else {
            cfg.physical_invalid_penalty_score_units
        };
        let b0_total = cand
            .score_components
            .base_rerank_score_without_branch_or_penalty_units
            + cb_term
            + phys_pen;
        let tor_adj = if effective_tor_alpha == 0.0 {
            0.0
        } else {
            effective_tor_alpha * cand.score_components.tor_prior_unit
        };
        let s03_bonus = if effective_beta == 0.0 {
            0.0
        } else {
            -effective_beta * c_frac
        };
        let tor_max_sb = if cand.score_components.tor_max_single_bond != 0.0 {
            cand.score_components.tor_max_single_bond
        } else {
            cand.tor_max_single_bond
        };
        let eclipsed_excess = (tor_max_sb - effective_eclipsed_tau).max(0.0);
        let eclipsed_pen = if effective_eclipsed_beta == 0.0 {
            0.0
        } else {
            effective_eclipsed_beta * eclipsed_excess
        };
        let base_tor_s03_score = b0_total + tor_adj + s03_bonus;
        let total_score = if effective_eclipsed_beta == 0.0 {
            base_tor_s03_score
        } else {
            base_tor_s03_score + eclipsed_pen
        };

        cand.tor_max_single_bond = tor_max_sb;
        cand.eclipsed_rotor_beta_score_units = effective_eclipsed_beta;
        cand.eclipsed_rotor_tau_unit = effective_eclipsed_tau;
        cand.eclipsed_rotor_excess = eclipsed_excess;
        cand.eclipsed_rotor_penalty_score_units = eclipsed_pen;

        cand.score_components.track2_branch_prior_cb_units = cb_term;
        cand.score_components.physical_all_valid = phys_all_valid;
        cand.score_components.physical_validity_penalty_units = phys_pen;
        cand.score_components.b0_total_score_units = b0_total;
        cand.score_components.tor_prior_alpha_score_units = effective_tor_alpha;
        cand.score_components.tor_prior_adjustment_units = tor_adj;
        cand.score_components.tor_max_single_bond = tor_max_sb;
        cand.score_components.eclipsed_rotor_beta_score_units = effective_eclipsed_beta;
        cand.score_components.eclipsed_rotor_tau_unit = effective_eclipsed_tau;
        cand.score_components.eclipsed_rotor_excess = eclipsed_excess;
        cand.score_components.eclipsed_rotor_penalty_score_units = eclipsed_pen;
        cand.score_components.s03_group_votes = votes;
        cand.score_components.s03_group_min_d_sym_angstrom = min_dists;
        cand.score_components.s03_supported_weight_numerator = supported_weight_num;
        cand.score_components.s03_total_weight_denominator = total_weight_wb;
        cand.score_components.s03_consensus_fraction_c = c_frac;
        cand.score_components.s03_consensus_bonus_units = s03_bonus;
        cand.score_components.total_selector_score_units = total_score;
    }

    // 5. Sort by total_selector_score_units (tie-breaking deterministically by pre_nms_union_idx),
    // apply 0.25 A union dedup and 1.50 A greedy NMS clustering (Top-10).
    let n_cands = active_candidates.len();
    let mut order: Vec<usize> = (0..n_cands).collect();
    order.sort_by(|&a, &b| {
        active_candidates[a]
            .score_components
            .total_selector_score_units
            .total_cmp(&active_candidates[b].score_components.total_selector_score_units)
            .then_with(|| {
                active_candidates[a]
                    .pre_nms_union_idx
                    .cmp(&active_candidates[b].pre_nms_union_idx)
            })
    });

    let mut dedup_kept: Vec<usize> = Vec::with_capacity(n_cands);
    let mut nms_kept: Vec<usize> = Vec::with_capacity(cfg.max_output_poses);
    let mut survival_map = vec![
        RealPreToPostNmsSurvivalRecord {
            pose_id: String::new(),
            pre_nms_union_idx: 0,
            pre_nms_rank: 0,
            kept_after_union_dedup_0p25a: false,
            dedup_dropped_by_pose_id: None,
            kept_after_nms_1p50a: false,
            post_nms_rank: None,
            suppressed_by_pose_id: None,
            suppressed_by_branch_id: None,
            suppressed_rmsd_angstrom: None,
        };
        n_cands
    ];

    let mut union_dedup_dropped_count = 0usize;
    let mut nms_suppressed_count = 0usize;

    for (rank, &idx) in order.iter().enumerate() {
        let pose_i = &active_candidates[idx].heavy_coords;
        let cent_i = compute_centroid(pose_i);

        // Step 5a: 0.25 A union deduplication
        let mut dup_by: Option<usize> = None;
        for &prev_idx in &dedup_kept {
            let pose_p = &active_candidates[prev_idx].heavy_coords;
            let cent_p = compute_centroid(pose_p);
            if cfg.use_centroid_lower_bound_prefilter
                && centroid_distance(&cent_i, &cent_p) >= cfg.union_dedup_angstrom
            {
                continue;
            }
            let (d, _) = sym_plan
                .d_sym_checked(pose_i, pose_p)
                .map_err(|e| format!("S03-A03 StrictSymmetryRmsdError in union dedup: {e:?}"))?;
            if d < cfg.union_dedup_angstrom {
                dup_by = Some(prev_idx);
                break;
            }
        }
        if let Some(prev_idx) = dup_by {
            union_dedup_dropped_count += 1;
            survival_map[idx] = RealPreToPostNmsSurvivalRecord {
                pose_id: active_candidates[idx].pose_id.clone(),
                pre_nms_union_idx: active_candidates[idx].pre_nms_union_idx,
                pre_nms_rank: rank,
                kept_after_union_dedup_0p25a: false,
                dedup_dropped_by_pose_id: Some(active_candidates[prev_idx].pose_id.clone()),
                kept_after_nms_1p50a: false,
                post_nms_rank: None,
                suppressed_by_pose_id: None,
                suppressed_by_branch_id: None,
                suppressed_rmsd_angstrom: None,
            };
            continue;
        }
        dedup_kept.push(idx);

        // Step 5b: 1.50 A greedy NMS clustering
        let mut supp_by: Option<(usize, f64)> = None;
        for &kept_idx in &nms_kept {
            let pose_k = &active_candidates[kept_idx].heavy_coords;
            let cent_k = compute_centroid(pose_k);
            if cfg.use_centroid_lower_bound_prefilter
                && centroid_distance(&cent_i, &cent_k) >= cfg.nms_angstrom
            {
                continue;
            }
            let (d, _) = sym_plan
                .d_sym_checked(pose_i, pose_k)
                .map_err(|e| format!("S03-A03 StrictSymmetryRmsdError in NMS: {e:?}"))?;
            if d < cfg.nms_angstrom {
                supp_by = Some((kept_idx, d));
                break;
            }
        }

        if let Some((kept_idx, d_supp)) = supp_by {
            nms_suppressed_count += 1;
            survival_map[idx] = RealPreToPostNmsSurvivalRecord {
                pose_id: active_candidates[idx].pose_id.clone(),
                pre_nms_union_idx: active_candidates[idx].pre_nms_union_idx,
                pre_nms_rank: rank,
                kept_after_union_dedup_0p25a: true,
                dedup_dropped_by_pose_id: None,
                kept_after_nms_1p50a: false,
                post_nms_rank: None,
                suppressed_by_pose_id: Some(active_candidates[kept_idx].pose_id.clone()),
                suppressed_by_branch_id: Some(active_candidates[kept_idx].branch_id),
                suppressed_rmsd_angstrom: Some(d_supp),
            };
        } else if nms_kept.len() < cfg.max_output_poses {
            let post_rank = nms_kept.len();
            nms_kept.push(idx);
            survival_map[idx] = RealPreToPostNmsSurvivalRecord {
                pose_id: active_candidates[idx].pose_id.clone(),
                pre_nms_union_idx: active_candidates[idx].pre_nms_union_idx,
                pre_nms_rank: rank,
                kept_after_union_dedup_0p25a: true,
                dedup_dropped_by_pose_id: None,
                kept_after_nms_1p50a: true,
                post_nms_rank: Some(post_rank),
                suppressed_by_pose_id: None,
                suppressed_by_branch_id: None,
                suppressed_rmsd_angstrom: None,
            };
        } else {
            survival_map[idx] = RealPreToPostNmsSurvivalRecord {
                pose_id: active_candidates[idx].pose_id.clone(),
                pre_nms_union_idx: active_candidates[idx].pre_nms_union_idx,
                pre_nms_rank: rank,
                kept_after_union_dedup_0p25a: true,
                dedup_dropped_by_pose_id: None,
                kept_after_nms_1p50a: false,
                post_nms_rank: None,
                suppressed_by_pose_id: None,
                suppressed_by_branch_id: None,
                suppressed_rmsd_angstrom: None,
            };
        }
    }

    let top1_local_idx = nms_kept[0];
    let post_nms_top10_pose_ids: Vec<String> = nms_kept
        .iter()
        .map(|&i| active_candidates[i].pose_id.clone())
        .collect();

    let mut out = archive.clone();
    out.eclipsed_rotor_beta_score_units = effective_eclipsed_beta;
    out.eclipsed_rotor_tau_unit = effective_eclipsed_tau;
    out.explicit_automorphism_count = sym_plan.explicit_automorphisms.len();
    out.automorphism_cap = sym_plan.max_explicit_automorphisms_cap;
    out.pre_nms_candidates = active_candidates.clone();
    out.pre_nms_to_post_nms_map = survival_map;
    out.post_nms_top10_pose_ids = post_nms_top10_pose_ids;
    out.selected_top1_pose_id = active_candidates[top1_local_idx].pose_id.clone();
    out.selected_top1_pre_nms_idx = active_candidates[top1_local_idx].pre_nms_union_idx;
    out.selected_top1_total_score_units = active_candidates[top1_local_idx]
        .score_components
        .total_selector_score_units;
    out.quarantined_candidates = quarantined_candidates;
    out.quarantined_group_members = quarantined_group_members;
    out.union_dedup_dropped_count = union_dedup_dropped_count;
    out.nms_suppressed_count = nms_suppressed_count;
    out.total_d_sym_calls = total_d_sym_calls;
    out.total_automorphism_perms_evaluated = total_perms_evaluated;
    out.total_centroid_pruned_pairs = total_centroid_pruned;

    Ok(out)
}

/// Independent reader/validator that deserializes a `RealNativePreNmsTraceArchive` JSON string,
/// recomputes all S03/B0 scores, group votes, 0.25 A dedup, 1.50 A NMS Top-10, and Top-1 selection
/// from scratch, and verifies exact parity with the serialized archive fields.
pub fn validate_and_rescore_serialized_native_trace_json(
    json_str: &str,
    sym_plan: &PrecomputedLigandSymmetryPlan,
) -> Result<RealNativePreNmsTraceArchive, String> {
    let parsed: RealNativePreNmsTraceArchive = serde_json::from_str(json_str)
        .map_err(|e| format!("TraceJsonDeserializationError: {e}"))?;
    let recomputed = evaluate_native_pre_nms_archive(&parsed, sym_plan)?;

    if parsed.selected_top1_pose_id != recomputed.selected_top1_pose_id
        || parsed.selected_top1_pre_nms_idx != recomputed.selected_top1_pre_nms_idx
    {
        return Err(format!(
            "RoundtripTop1SelectionMismatch: serialized=('{}', {}) vs recomputed=('{}', {})",
            parsed.selected_top1_pose_id,
            parsed.selected_top1_pre_nms_idx,
            recomputed.selected_top1_pose_id,
            recomputed.selected_top1_pre_nms_idx
        ));
    }
    if (parsed.selected_top1_total_score_units - recomputed.selected_top1_total_score_units).abs() > 1e-12 {
        return Err(format!(
            "RoundtripTop1ScoreMismatch: serialized={} vs recomputed={}",
            parsed.selected_top1_total_score_units, recomputed.selected_top1_total_score_units
        ));
    }
    if parsed.post_nms_top10_pose_ids != recomputed.post_nms_top10_pose_ids {
        return Err(format!(
            "RoundtripPostNmsTop10Mismatch: serialized={:?} vs recomputed={:?}",
            parsed.post_nms_top10_pose_ids, recomputed.post_nms_top10_pose_ids
        ));
    }
    for (p_cand, r_cand) in parsed
        .pre_nms_candidates
        .iter()
        .zip(recomputed.pre_nms_candidates.iter())
    {
        if p_cand.score_components.s03_group_votes != r_cand.score_components.s03_group_votes {
            return Err(format!(
                "RoundtripGroupVotesMismatch on '{}'",
                p_cand.pose_id
            ));
        }
        if (p_cand.score_components.s03_consensus_fraction_c
            - r_cand.score_components.s03_consensus_fraction_c)
            .abs()
            > 1e-12
        {
            return Err(format!(
                "RoundtripConsensusFractionMismatch on '{}'",
                p_cand.pose_id
            ));
        }
        if (p_cand.score_components.tor_prior_adjustment_units
            - r_cand.score_components.tor_prior_adjustment_units)
            .abs()
            > 1e-12
        {
            return Err(format!(
                "RoundtripTorPriorAdjustmentMismatch on '{}'",
                p_cand.pose_id
            ));
        }
        if (p_cand.score_components.eclipsed_rotor_excess
            - r_cand.score_components.eclipsed_rotor_excess)
            .abs()
            > 1e-12
        {
            return Err(format!(
                "RoundtripEclipsedRotorExcessMismatch on '{}'",
                p_cand.pose_id
            ));
        }
        if (p_cand.score_components.eclipsed_rotor_penalty_score_units
            - r_cand.score_components.eclipsed_rotor_penalty_score_units)
            .abs()
            > 1e-12
        {
            return Err(format!(
                "RoundtripEclipsedRotorPenaltyMismatch on '{}'",
                p_cand.pose_id
            ));
        }
        if (p_cand.score_components.total_selector_score_units
            - r_cand.score_components.total_selector_score_units)
            .abs()
            > 1e-12
        {
            return Err(format!(
                "RoundtripCandidateScoreMismatch on '{}'",
                p_cand.pose_id
            ));
        }
    }
    Ok(recomputed)
}

/// Verifies that in any AB/BA paired native pilot run (`B0_STRATEGY_B_TRACE` vs `S03_NATIVE_TRACE` or `TOR_PRIOR_ALPHA_MINUS3_TRACE`,
/// or `TOR_PRIOR_ALPHA_MINUS3_TRACE` vs `R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE`)
/// for the same `(complex_id, seed_id)`, the pre-selector search sampling and union candidate pools
/// are 100% identical (`pre_selector_union_pool_sha256`, start-group coordinates, `b0_total_score_units`, `tor_prior_unit`, and `tor_max_single_bond`),
/// ensuring that any Top-1/Top-10 difference comes strictly from the isolated union selector.
pub fn verify_paired_b0_and_s03_pre_selector_pool_parity(
    b0_archive: &RealNativePreNmsTraceArchive,
    s03_archive: &RealNativePreNmsTraceArchive,
) -> Result<(), String> {
    if b0_archive.complex_id != s03_archive.complex_id || b0_archive.seed_id != s03_archive.seed_id {
        return Err(format!(
            "PairIdentityMismatch: ({}, {}) vs ({}, {})",
            b0_archive.complex_id, b0_archive.seed_id, s03_archive.complex_id, s03_archive.seed_id
        ));
    }
    let valid_pair = (b0_archive.arm == "B0_STRATEGY_B_TRACE"
        && (s03_archive.arm == "S03_NATIVE_TRACE"
            || s03_archive.arm == "TOR_PRIOR_ALPHA_MINUS3_TRACE"
            || s03_archive.arm == "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE"))
        || (b0_archive.arm == "TOR_PRIOR_ALPHA_MINUS3_TRACE"
            && s03_archive.arm == "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE");
    if !valid_pair {
        return Err(format!(
            "PairArmLabelMismatch: '{}' vs '{}'",
            b0_archive.arm, s03_archive.arm
        ));
    }
    if b0_archive.pre_selector_union_pool_sha256 != s03_archive.pre_selector_union_pool_sha256 {
        return Err(format!(
            "PreSelectorPoolHashDrift: B0='{}' vs S03='{}' (sampling drifted before selector!)",
            b0_archive.pre_selector_union_pool_sha256, s03_archive.pre_selector_union_pool_sha256
        ));
    }
    if b0_archive.start_groups.len() != s03_archive.start_groups.len()
        || b0_archive.pre_nms_candidates.len() != s03_archive.pre_nms_candidates.len()
    {
        return Err("PreSelectorCandidateOrGroupCountDrift".to_string());
    }
    for (c_b0, c_s03) in b0_archive
        .pre_nms_candidates
        .iter()
        .zip(s03_archive.pre_nms_candidates.iter())
    {
        if c_b0.pose_id != c_s03.pose_id
            || c_b0.heavy_coords != c_s03.heavy_coords
            || (c_b0.score_components.b0_total_score_units
                - c_s03.score_components.b0_total_score_units)
                .abs()
                > 1e-12
            || (c_b0.score_components.tor_prior_unit - c_s03.score_components.tor_prior_unit).abs()
                > 1e-12
            || (c_b0.score_components.tor_max_single_bond
                - c_s03.score_components.tor_max_single_bond)
                .abs()
                > 1e-12
        {
            return Err(format!(
                "PreSelectorCandidateCoordinateOrB0ScoreDrift on '{}'",
                c_b0.pose_id
            ));
        }
    }
    Ok(())
}

/// Raw trajectory record created by a specific branch at seeding/optimization time (`NATIVE-S03-PROV-01` & `02`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawBranchTrajectoryCreationRecord {
    pub producer_walker_slot: u32,
    pub trajectory_counter: u32,
    pub post_lbfgs_energy_kcal_mol: f64,
    pub base_rerank_score_without_branch_or_penalty_units: f64,
    pub b0_center_prior_ec_units: f64,
    pub physical_all_valid: bool,
    pub heavy_coords: Vec<[f64; 3]>,
}

/// Input specification for an independent computational seeding branch entering `dock_pool`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DockPoolBranchCreationInput {
    pub branch_id: RuntimeBranchId,
    pub seeder_base_seed_override: Option<u64>,
    pub optimizer_bpmc_base_seed_override: Option<u64>,
    pub weight_wb: f64,
    pub max_group_member_cap: usize,
    pub raw_trajectories: Vec<RawBranchTrajectoryCreationRecord>,
}

/// Pose with immutable creation-time `PoseOriginIdentity` transported across `poses.extend`,
/// `polish_posebusters_clashes`, per-track `rerank_pool` / `nms_pose_clustering`, and `0.25 A` union dedup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackedDockPoolPose {
    pub origin: PoseOriginIdentity,
    pub post_lbfgs_energy_kcal_mol: f64,
    pub base_rerank_score_without_branch_or_penalty_units: f64,
    pub b0_center_prior_ec_units: f64,
    pub physical_all_valid: bool,
    pub heavy_coords: Vec<[f64; 3]>,
}

/// Assembles `RealStartGroupBasinArchive` and `RealPreNmsUnionCandidate` records directly from
/// creation-time branch outputs (`Track1CliqueSlot0`, `Track1TorsionAnnealed`, `Track1PrincipalAxisGroove`,
/// `Track2CanonClique`, `Track2CanonAnnealed`) while preserving exact `PoseOriginIdentity` across:
/// 1. Branch concatenation (`extend`),
/// 2. Coordinate clash polishing (`polish_fn`),
/// 3. Per-track score sorting and intra-track NMS (`intra_track_nms_angstrom`),
/// 4. Track-1 + Track-2 `0.25 A` union deduplication (`union_dedup_angstrom`).
///
/// Guarantees:
/// - Zero post-hoc coordinate distance proximity classification (`NATIVE-S03-PROV-01`).
/// - Zero `raw_t1_poses.len() / 2` synthetic group splitting when a branch produces 0 poses (`NATIVE-S03-PROV-01`).
/// - Explicit `Track1PrincipalAxisGroove` / `PrincipalAxisGroove` identity preserved (`NATIVE-S03-PROV-01`).
/// - Verified runtime `DeterministicRng` state proof and true producer walker/trajectory IDs (`NATIVE-S03-PROV-02`).
#[allow(clippy::too_many_arguments)]
pub fn assemble_provenance_tracked_dock_pool<F>(
    complex_id: &str,
    run_id: &str,
    cli_seed_u64: u64,
    atom_order_convention: AtomOrderConvention,
    ligand_topology_sha256: &str,
    c_b_score_units: f64,
    physical_invalid_penalty_score_units: f64,
    intra_track_nms_angstrom: f64,
    union_dedup_angstrom: f64,
    branches: &[DockPoolBranchCreationInput],
    sym_plan: &PrecomputedLigandSymmetryPlan,
    mut polish_fn: F,
) -> Result<(Vec<RealStartGroupBasinArchive>, Vec<RealPreNmsUnionCandidate>), String>
where
    F: FnMut(&mut Vec<[f64; 3]>),
{
    let mut start_groups = Vec::new();
    let mut track1_pool: Vec<TrackedDockPoolPose> = Vec::new();
    let mut track2_pool: Vec<TrackedDockPoolPose> = Vec::new();

    for br in branches {
        if br.raw_trajectories.is_empty() {
            // Never fabricate a synthetic fallback or len()/2 split when a branch produces 0 poses!
            continue;
        }
        let group_id = br.branch_id.canonical_group_id().to_string();
        let seeding_family = br.branch_id.expected_seeding_family();
        let seeder_base = br
            .seeder_base_seed_override
            .unwrap_or_else(|| br.branch_id.default_seeder_base_seed());
        let opt_base = br
            .optimizer_bpmc_base_seed_override
            .unwrap_or_else(|| br.branch_id.default_optimizer_bpmc_base_seed());
        let grp_rng_proof = RuntimeRngProvenanceProof::from_cli_and_base_seeds(
            cli_seed_u64,
            seeder_base,
            opt_base,
        );
        grp_rng_proof.verify_against_cli_seed(cli_seed_u64)?;

        let mut member_poses = Vec::with_capacity(br.raw_trajectories.len());
        for raw_t in &br.raw_trajectories {
            let trajectory_id = format!(
                "traj_{}_{}_w{}_t{}",
                run_id, group_id, raw_t.producer_walker_slot, raw_t.trajectory_counter
            );
            let origin = PoseOriginIdentity {
                run_id: run_id.to_string(),
                group_id: group_id.clone(),
                branch_id: br.branch_id,
                seeding_family,
                origin_tracking_mode: ProvenanceOriginTrackingMode::CreationTimeTrackedPayload,
                producer_walker_slot: raw_t.producer_walker_slot,
                trajectory_counter: raw_t.trajectory_counter,
                trajectory_id: trajectory_id.clone(),
                rng_proof: grp_rng_proof.clone(),
            };
            let pose_id = format!(
                "{}_{}_w{}_t{}",
                complex_id, group_id, raw_t.producer_walker_slot, raw_t.trajectory_counter
            );
            member_poses.push(RealStartGroupMemberPose {
                pose_id,
                walker_id: raw_t.producer_walker_slot,
                trajectory_id,
                post_lbfgs_energy_kcal_mol: raw_t.post_lbfgs_energy_kcal_mol,
                heavy_coords: raw_t.heavy_coords.clone(),
                origin: Some(origin.clone()),
            });

            let tracked = TrackedDockPoolPose {
                origin,
                post_lbfgs_energy_kcal_mol: raw_t.post_lbfgs_energy_kcal_mol,
                base_rerank_score_without_branch_or_penalty_units: raw_t
                    .base_rerank_score_without_branch_or_penalty_units,
                b0_center_prior_ec_units: raw_t.b0_center_prior_ec_units,
                physical_all_valid: raw_t.physical_all_valid,
                heavy_coords: raw_t.heavy_coords.clone(),
            };
            if br.branch_id.is_track2() {
                track2_pool.push(tracked);
            } else {
                track1_pool.push(tracked);
            }
        }

        start_groups.push(RealStartGroupBasinArchive {
            group_id,
            run_id: run_id.to_string(),
            branch_id: br.branch_id,
            seeding_family,
            origin_tracking_mode: ProvenanceOriginTrackingMode::CreationTimeTrackedPayload,
            rng_proof: Some(grp_rng_proof.clone()),
            rng_stream_seed: grp_rng_proof.seeder_rng_initial_state_u64,
            atom_order_convention,
            ligand_topology_sha256: ligand_topology_sha256.to_string(),
            weight_wb: br.weight_wb,
            max_group_member_cap: br.max_group_member_cap,
            raw_generated_trajectory_count: member_poses.len(),
            dropped_or_capped_member_count: 0,
            is_lossy_truncated: false,
            member_poses,
        });
    }

    // Apply coordinate clash polish in-place while preserving each pose's creation-time PoseOriginIdentity.
    for p in track1_pool.iter_mut().chain(track2_pool.iter_mut()) {
        polish_fn(&mut p.heavy_coords);
    }

    // Per-track score sort + intra-track NMS (preserving creation-time PoseOriginIdentity).
    let filter_track = |mut pool: Vec<TrackedDockPoolPose>| -> Result<Vec<TrackedDockPoolPose>, String> {
        pool.sort_by(|a, b| {
            a.base_rerank_score_without_branch_or_penalty_units
                .total_cmp(&b.base_rerank_score_without_branch_or_penalty_units)
                .then_with(|| a.origin.trajectory_id.cmp(&b.origin.trajectory_id))
        });
        if intra_track_nms_angstrom <= 0.0 {
            return Ok(pool);
        }
        let mut kept: Vec<TrackedDockPoolPose> = Vec::with_capacity(pool.len());
        for cand in pool {
            let mut suppressed = false;
            for k in &kept {
                let (d, _) = sym_plan
                    .d_sym_checked(&cand.heavy_coords, &k.heavy_coords)
                    .map_err(|e| format!("IntraTrackNmsSymRmsdError: {e:?}"))?;
                if d < intra_track_nms_angstrom {
                    suppressed = true;
                    break;
                }
            }
            if !suppressed {
                kept.push(cand);
            }
        }
        Ok(kept)
    };

    let t1_surv = filter_track(track1_pool)?;
    let t2_surv = filter_track(track2_pool)?;

    // Merge Track-1 and Track-2 into the pre-NMS union pool with 0.25 A cross-track deduplication.
    let mut union_tracked: Vec<TrackedDockPoolPose> = Vec::with_capacity(t1_surv.len() + t2_surv.len());
    for p1 in t1_surv {
        union_tracked.push(p1);
    }
    for p2 in t2_surv {
        let mut is_dup = false;
        if union_dedup_angstrom > 0.0 {
            for p_prev in &union_tracked {
                let (d, _) = sym_plan
                    .d_sym_checked(&p2.heavy_coords, &p_prev.heavy_coords)
                    .map_err(|e| format!("UnionCrossTrackDedupSymRmsdError: {e:?}"))?;
                if d < union_dedup_angstrom {
                    is_dup = true;
                    break;
                }
            }
        }
        if !is_dup {
            union_tracked.push(p2);
        }
    }

    let total_w: f64 = start_groups.iter().map(|g| g.weight_wb).sum();
    let mut pre_nms_candidates = Vec::with_capacity(union_tracked.len());
    for (u_idx, tp) in union_tracked.into_iter().enumerate() {
        let cb = if tp.origin.branch_id.is_track2() {
            c_b_score_units
        } else {
            0.0
        };
        let pen = if tp.physical_all_valid {
            0.0
        } else {
            physical_invalid_penalty_score_units
        };
        let b0_tot = tp.base_rerank_score_without_branch_or_penalty_units + cb + pen;
        let pose_id = format!(
            "{}_cand_{}_{}_w{}_t{}",
            complex_id,
            u_idx,
            tp.origin.group_id,
            tp.origin.producer_walker_slot,
            tp.origin.trajectory_counter
        );
        pre_nms_candidates.push(RealPreNmsUnionCandidate {
            pose_id,
            pre_nms_union_idx: u_idx,
            branch_id: tp.origin.branch_id,
            start_group_id: tp.origin.group_id.clone(),
            walker_id: tp.origin.producer_walker_slot,
            trajectory_id: tp.origin.trajectory_id.clone(),
            rng_stream_seed: tp.origin.rng_proof.seeder_rng_initial_state_u64,
            origin: Some(tp.origin),
            tor_max_single_bond: 0.0,
            eclipsed_rotor_beta_score_units: 0.0,
            eclipsed_rotor_tau_unit: 1.0,
            eclipsed_rotor_excess: 0.0,
            eclipsed_rotor_penalty_score_units: 0.0,
            heavy_coords: tp.heavy_coords,
            score_components: RealCandidateScoreComponents {
                traj_energy_kcal_mol: tp.post_lbfgs_energy_kcal_mol,
                base_rerank_score_without_branch_or_penalty_units: tp
                    .base_rerank_score_without_branch_or_penalty_units,
                b0_center_prior_ec_units: tp.b0_center_prior_ec_units,
                track2_branch_prior_cb_units: cb,
                physical_all_valid: tp.physical_all_valid,
                physical_validity_penalty_units: pen,
                b0_total_score_units: b0_tot,
                tor_prior_unit: 0.0,
                tor_prior_alpha_score_units: 0.0,
                tor_prior_adjustment_units: 0.0,
                tor_max_single_bond: 0.0,
                eclipsed_rotor_beta_score_units: 0.0,
                eclipsed_rotor_tau_unit: 1.0,
                eclipsed_rotor_excess: 0.0,
                eclipsed_rotor_penalty_score_units: 0.0,
                s03_group_votes: Vec::new(),
                s03_group_min_d_sym_angstrom: Vec::new(),
                s03_supported_weight_numerator: 0.0,
                s03_total_weight_denominator: total_w,
                s03_consensus_fraction_c: 0.0,
                s03_consensus_bonus_units: 0.0,
                total_selector_score_units: b0_tot,
            },
        });
    }

    Ok((start_groups, pre_nms_candidates))
}

/// Pure-Rust FIPS 180-4 SHA-256 implementation returning a 64-character lowercase hex string.
pub fn sha256_bytes_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    format!(
        "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

pub fn sha256_file_hex(path: &std::path::Path) -> Result<String, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read {:?} for SHA-256: {}", path, e))?;
    Ok(sha256_bytes_hex(&bytes))
}

pub fn compute_ligand_topology_sha256(topo: &MoleculeTopology) -> String {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(&(topo.num_atoms() as u64).to_le_bytes());
    for &z in &topo.atomic_numbers {
        buf.extend_from_slice(&z.to_le_bytes());
    }
    for &[u, v] in &topo.bond_pairs {
        buf.extend_from_slice(&(u as u32).to_le_bytes());
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for &bo in &topo.bond_orders {
        buf.push(bo);
    }
    for &fc in &topo.formal_charges {
        buf.extend_from_slice(&fc.to_le_bytes());
    }
    sha256_bytes_hex(&buf)
}

pub fn compute_atom_map_sha256(canonical_to_original: &[usize]) -> String {
    let mut buf = Vec::with_capacity(8 + canonical_to_original.len() * 8);
    buf.extend_from_slice(&(canonical_to_original.len() as u64).to_le_bytes());
    for &idx in canonical_to_original {
        buf.extend_from_slice(&(idx as u64).to_le_bytes());
    }
    sha256_bytes_hex(&buf)
}

pub fn build_canonical_to_original_atom_map(
    topo: &MoleculeTopology,
) -> (Vec<usize>, Vec<usize>, String) {
    let n = topo.num_atoms();
    let canon_to_orig: Vec<usize> = if topo.orig_atom_indices.len() == n {
        topo.orig_atom_indices.clone()
    } else {
        (0..n).collect()
    };
    let mut orig_to_canon = vec![0usize; n];
    for (canon_i, &orig_i) in canon_to_orig.iter().enumerate() {
        if orig_i < n {
            orig_to_canon[orig_i] = canon_i;
        }
    }
    let sha = compute_atom_map_sha256(&canon_to_orig);
    (canon_to_orig, orig_to_canon, sha)
}

pub fn compute_pre_selector_union_pool_sha256(
    start_groups: &[RealStartGroupBasinArchive],
    candidates: &[RealPreNmsUnionCandidate],
) -> String {
    let mut buf = Vec::with_capacity(4096);
    buf.extend_from_slice(&(start_groups.len() as u64).to_le_bytes());
    for g in start_groups {
        buf.extend_from_slice(g.group_id.as_bytes());
        buf.extend_from_slice(&g.weight_wb.to_bits().to_le_bytes());
        buf.extend_from_slice(&(g.member_poses.len() as u64).to_le_bytes());
        for m in &g.member_poses {
            buf.extend_from_slice(m.trajectory_id.as_bytes());
            for p in &m.heavy_coords {
                buf.extend_from_slice(&p[0].to_bits().to_le_bytes());
                buf.extend_from_slice(&p[1].to_bits().to_le_bytes());
                buf.extend_from_slice(&p[2].to_bits().to_le_bytes());
            }
        }
    }
    buf.extend_from_slice(&(candidates.len() as u64).to_le_bytes());
    for c in candidates {
        buf.extend_from_slice(c.pose_id.as_bytes());
        buf.extend_from_slice(&c.pre_nms_union_idx.to_le_bytes());
        buf.extend_from_slice(c.start_group_id.as_bytes());
        buf.extend_from_slice(c.trajectory_id.as_bytes());
        buf.extend_from_slice(
            &c.score_components
                .base_rerank_score_without_branch_or_penalty_units
                .to_bits()
                .to_le_bytes(),
        );
        buf.extend_from_slice(
            &c.score_components
                .b0_total_score_units
                .to_bits()
                .to_le_bytes(),
        );
        for p in &c.heavy_coords {
            buf.extend_from_slice(&p[0].to_bits().to_le_bytes());
            buf.extend_from_slice(&p[1].to_bits().to_le_bytes());
            buf.extend_from_slice(&p[2].to_bits().to_le_bytes());
        }
    }
    sha256_bytes_hex(&buf)
}

