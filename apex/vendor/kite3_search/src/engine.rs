use std::path::Path;
use std::time::Instant;
use serde::{Deserialize, Serialize};

use crate::io::{
    compute_adaptive_pocket_cutoff, compute_adaptive_pocket_radius, load_box_json,
    load_ligand_from_sdf, load_receptor_pocket_from_pdb, MoleculeTopology,
};
use crate::manifold::{add3, compute_chiral_volumes, norm3, scale3, sub3, TorsionManifold};
use crate::native_s03_parity_and_validator::{
    PoseOriginIdentity, ProvenanceOriginTrackingMode, RuntimeBranchId,
};
use crate::optimizer::{
    nms_pose_clustering_with_indices, ManifoldDockingOptimizer, OptimizerConfig,
};
use crate::scoring::{
    compute_pose_affinity_predictions, CandidatePoolReranker, EnergyBreakdown,
    KITE3ScoringFunction, PhysicalAffinityPrediction, PocketHotspot, PoolRerankerWeights,
    ScoringWeights, TrilinearGrid,
};
use crate::seeder::{generate_torsion_conformers, PharmacophoreCliqueSeeder};

/// Docking trajectory ensemble mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnsembleMode {
    /// Fast single-pool trajectory (`~0.23 s/complex`, preserves Slot 0 input conformer).
    Fast,
    /// Dual-Pool Reference-Free Strategy-B trajectory (Track 1 Slot-0 + Track 2 Canonicalized Conformer/Frame Pool,
    /// unified PoseBusters full-shell + 1-5 DG gate + CandidatePoolReranker).
    StrategyB,
}

impl Default for EnsembleMode {
    fn default() -> Self {
        Self::Fast
    }
}

impl EnsembleMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::StrategyB => "strategy-b",
        }
    }

    pub fn from_cli_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" | "track1" | "default" => Ok(Self::Fast),
            "strategy-b" | "strategy_b" | "strategyb" | "hybrid" => Ok(Self::StrategyB),
            other => Err(format!(
                "Unknown --ensemble-mode '{}': expected 'fast' or 'strategy-b'",
                other
            )),
        }
    }
}

fn default_min_locked_hh_dist_engine() -> f64 {
    99.0
}

/// Physical & stereochemical validity audit (Buttenschoen et al., 2024, Chem. Sci.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseBustersCheckResult {
    pub all_valid: bool,
    pub max_bond_length_dev: f64,
    pub chirality_preserved: bool,
    pub min_internal_nonbonded_dist: f64,
    pub min_intermolecular_dist: f64,
    #[serde(default)]
    pub min_rel_intra_vdw: f64,
    #[serde(default)]
    pub min_rel_inter_vdw: f64,
    #[serde(default = "default_min_locked_hh_dist_engine")]
    pub min_nonlocal_locked_hh_dist: f64,
}

/// Selector mode for the unified Strategy-B / Native S03 / R6 `TOR_PRIOR_ALPHA_MINUS3` / R8 `R8_H1_4G_ECLIPSED_ROTOR_BRAKE` union selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectorMode {
    /// Legacy Strategy-B selector (direct coordinate RMSD without serialized pre-NMS trace).
    LegacyStrategyB,
    /// Control arm (`B0_STRATEGY_B_TRACE`, `beta = 0.0`, `tor_prior_alpha = 0.0`) with full pre-NMS start-group & candidate trace emission.
    B0StrategyBTrace,
    /// S03 arm (`S03_NATIVE_TRACE`, frozen `beta = 0.35`, `delta = 1.50 A`) with pre-NMS start-group consensus & trace emission.
    S03NativeTrace,
    /// Incumbent R6/R8 baseline arm (`TOR_PRIOR_ALPHA_MINUS3_TRACE`, `S_TOR = S_B0 - 3.0 * tor_prior_unit`, `beta = 0.0`, `eclipsed_rotor_beta = 0.0`).
    TorPriorAlphaMinus3Trace,
    /// Selected R8 candidate arm (`R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE`, `S_R8 = S_B0 - 3.0 * tor_prior_unit + 6.0 * max(0.0, tor_max_single_bond - 1.0)`).
    R8TorMinus3EclipsedBrakeTrace,
}

impl Default for SelectorMode {
    fn default() -> Self {
        Self::LegacyStrategyB
    }
}

impl SelectorMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::LegacyStrategyB => "legacy_strategy_b",
            Self::B0StrategyBTrace => "B0_STRATEGY_B_TRACE",
            Self::S03NativeTrace => "S03_NATIVE_TRACE",
            Self::TorPriorAlphaMinus3Trace => "TOR_PRIOR_ALPHA_MINUS3_TRACE",
            Self::R8TorMinus3EclipsedBrakeTrace => "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE",
        }
    }

    pub fn from_cli_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "legacy" | "legacy_strategy_b" | "default" => Ok(Self::LegacyStrategyB),
            "b0_strategy_b_trace" | "b0" | "b0-strategy-b-trace" => Ok(Self::B0StrategyBTrace),
            "s03_native_trace" | "s03" | "s03-native-trace" => Ok(Self::S03NativeTrace),
            "tor_prior_alpha_minus3_trace"
            | "tor_prior_alpha_minus3"
            | "tor_minus3"
            | "tor-prior-alpha-minus3-trace" => Ok(Self::TorPriorAlphaMinus3Trace),
            "r8_tor_minus3_eclipsed_brake_trace"
            | "r8_h1_4g_eclipsed_rotor_brake"
            | "r8_eclipsed_brake_trace"
            | "r8-tor-minus3-eclipsed-brake-trace" => Ok(Self::R8TorMinus3EclipsedBrakeTrace),
            other => Err(format!(
                "Unknown --selector-mode '{}': expected 'b0_strategy_b_trace', 's03_native_trace', 'tor_prior_alpha_minus3_trace', or 'r8_tor_minus3_eclipsed_brake_trace'",
                other
            )),
        }
    }
}

/// Job-level provenance metadata stamped into `RealNativePreNmsTraceArchive`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NativeTraceJobMeta {
    pub job_id: String,
    pub run_id: String,
    pub complex_id: String,
    pub panel: String,
    pub seed_id: u64,
    pub receptor_sha256: String,
    pub ligand_sha256: String,
    pub box_sha256: String,
    pub input_command_sha256: String,
    pub source_tree_sha256: String,
    pub binary_sha256: String,
    pub main_weights_sha256: String,
    pub track2_weights_sha256: String,
}

impl Default for NativeTraceJobMeta {
    fn default() -> Self {
        let default_main_w = crate::native_s03_parity_and_validator::sha256_bytes_hex(
            include_bytes!("calibrated_weights.json"),
        );
        let default_t2_w = crate::native_s03_parity_and_validator::sha256_bytes_hex(
            include_bytes!("track2/calibrated_weights.json"),
        );
        let mut src_concat = Vec::new();
        src_concat.extend_from_slice(include_bytes!("engine.rs"));
        src_concat.extend_from_slice(include_bytes!("track2/engine.rs"));
        src_concat.extend_from_slice(include_bytes!("native_s03_parity_and_validator.rs"));
        src_concat.extend_from_slice(include_bytes!("io.rs"));
        src_concat.extend_from_slice(include_bytes!("scoring.rs"));
        let src_tree_sha = crate::native_s03_parity_and_validator::sha256_bytes_hex(&src_concat);
        let zero_sha =
            "0000000000000000000000000000000000000000000000000000000000000000".to_string();
        Self {
            job_id: "KITE3_NATIVE_JOB".to_string(),
            run_id: "KITE3_NATIVE_RUN".to_string(),
            complex_id: "UNKNOWN_COMPLEX".to_string(),
            panel: "seen_dev".to_string(),
            seed_id: 42,
            receptor_sha256: zero_sha.clone(),
            ligand_sha256: zero_sha.clone(),
            box_sha256: zero_sha.clone(),
            input_command_sha256: zero_sha.clone(),
            source_tree_sha256: src_tree_sha,
            binary_sha256: zero_sha,
            main_weights_sha256: default_main_w,
            track2_weights_sha256: default_t2_w,
        }
    }
}

/// Per-stage wall-clock timing breakdown in milliseconds (Q1-EXP-04).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageTimingsMs {
    pub receptor_load_ms: f64,
    pub ligand_load_and_tree_ms: f64,
    pub grid_and_hotspot_ms: f64,
    pub seeding_and_conformer_ms: f64,
    pub manifold_opt_ms: f64,
    pub rerank_nms_affinity_ms: f64,
    pub output_write_ms: f64,
    #[serde(default)]
    pub symmetry_plan_ms: f64,
    #[serde(default)]
    pub s03_selector_ms: f64,
    #[serde(default)]
    pub t2_clash_polish_ms: f64,
    #[serde(default)]
    pub t2_clash_polish_candidate_count: usize,
    #[serde(default)]
    pub grid_evalcount: u64,
    #[serde(default)]
    pub grid_grad_evalcount: u64,
    #[serde(default)]
    pub exact_evalcount: u64,
}

fn default_eclipsed_rotor_tau_engine() -> f64 {
    1.0
}

/// Per-pose torsion and eclipsed-rotor score breakdown serialized in `docking_result.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PoseEclipsedRotorMetrics {
    pub rank: usize,
    pub pose_id: String,
    pub pre_nms_union_idx: usize,
    pub b0_total_score_units: f64,
    pub tor_prior_unit: f64,
    pub tor_prior_alpha_score_units: f64,
    pub tor_prior_adjustment_units: f64,
    pub tor_max_single_bond: f64,
    pub eclipsed_rotor_beta_score_units: f64,
    pub eclipsed_rotor_tau_unit: f64,
    pub eclipsed_rotor_excess: f64,
    pub eclipsed_rotor_penalty_score_units: f64,
    pub total_selector_score_units: f64,
}

/// A retained physical candidate before final pose clustering.
#[derive(Debug, Clone)]
pub struct PreNmsPose {
    pub coordinates: Vec<[f64; 3]>,
    pub energy: f64,
    pub rerank_score: Option<f64>,
}

/// Output of a KITE3 docking run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockingResult {
    #[serde(skip)]
    pub pre_nms_pool: Vec<PreNmsPose>,
    pub poses: Vec<Vec<[f64; 3]>>,
    pub energies: Vec<f64>,
    #[serde(default)]
    pub rerank_scores: Vec<f64>,
    pub manifold_states: Vec<Vec<f64>>,
    pub top_pose_breakdown: EnergyBreakdown,
    pub top_pose_validity: PoseBustersCheckResult,
    #[serde(default)]
    pub affinity_prediction: PhysicalAffinityPrediction,
    #[serde(default)]
    pub pose_affinity_dg_kcal: Vec<f64>,
    #[serde(default)]
    pub pose_congeneric_dg_kcal: Vec<f64>,
    #[serde(default)]
    pub ensemble_mode: EnsembleMode,
    #[serde(default)]
    pub selector_mode: SelectorMode,
    #[serde(default)]
    pub tor_prior_alpha_score_units: f64,
    #[serde(default)]
    pub eclipsed_rotor_beta_score_units: f64,
    #[serde(default = "default_eclipsed_rotor_tau_engine")]
    pub eclipsed_rotor_tau_unit: f64,
    #[serde(default)]
    pub tor_max_single_bond: f64,
    #[serde(default)]
    pub eclipsed_rotor_excess: f64,
    #[serde(default)]
    pub eclipsed_rotor_penalty_score_units: f64,
    #[serde(default)]
    pub pose_tor_prior_unit: Vec<f64>,
    #[serde(default)]
    pub pose_tor_max_single_bond: Vec<f64>,
    #[serde(default)]
    pub pose_eclipsed_rotor_excess: Vec<f64>,
    #[serde(default)]
    pub pose_eclipsed_rotor_penalty_score_units: Vec<f64>,
    #[serde(default)]
    pub pose_r8_eclipsed_metrics: Vec<PoseEclipsedRotorMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_nms_trace_archive:
        Option<crate::native_s03_parity_and_validator::RealNativePreNmsTraceArchive>,
    pub num_ligand_atoms: usize,
    pub num_rotatable_bonds: usize,
    pub num_rec_pocket_atoms: usize,
    pub num_walkers: usize,
    pub dual_track_enabled: bool,
    pub cavity_centroid_shift: f64,
    pub elapsed_seconds: f64,
    #[serde(default)]
    pub grid_evalcount: u64,
    #[serde(default)]
    pub grid_grad_evalcount: u64,
    #[serde(default)]
    pub exact_evalcount: u64,
    #[serde(default)]
    pub stage_timings_ms: StageTimingsMs,
}

pub struct KITE3Engine {
    pub weights: ScoringWeights,
    pub trajectory_weights: ScoringWeights,
    pub opt_config: OptimizerConfig,
    pub enable_pool_reranker: bool,
    pub enable_dual_track: bool,
    pub pool_reranker: CandidatePoolReranker,
    pub orthogonalize_torsions: bool,
    pub enable_c1_late_union: bool,
    pub ensemble_mode: EnsembleMode,
    pub selector_mode: SelectorMode,
    pub s03_config: crate::native_s03_parity_and_validator::FrozenS03PilotConfig,
    pub trace_job_meta: NativeTraceJobMeta,
    retain_pre_nms_pool: bool,
}

impl KITE3Engine {
    pub fn new(
        weights: Option<ScoringWeights>,
        opt_config: Option<OptimizerConfig>,
        reranker_weights: Option<PoolRerankerWeights>,
        enable_pool_reranker: bool,
        enable_dual_track: bool,
        orthogonalize_torsions: bool,
    ) -> Self {
        let w = weights
            .clone()
            .unwrap_or_else(|| ScoringWeights::from_calibrated_json(None));
        let traj_w = weights.unwrap_or_else(ScoringWeights::trajectory_defaults);
        Self {
            weights: w,
            trajectory_weights: traj_w,
            opt_config: opt_config.unwrap_or_default(),
            enable_pool_reranker,
            enable_dual_track,
            pool_reranker: CandidatePoolReranker::new(reranker_weights),
            orthogonalize_torsions,
            enable_c1_late_union: true,
            ensemble_mode: EnsembleMode::Fast,
            selector_mode: SelectorMode::LegacyStrategyB,
            s03_config: crate::native_s03_parity_and_validator::FrozenS03PilotConfig::default(),
            trace_job_meta: NativeTraceJobMeta::default(),
            retain_pre_nms_pool: false,
        }
    }

    pub fn with_pre_nms_pool(mut self) -> Self {
        self.retain_pre_nms_pool = true;
        self
    }

    pub fn with_c1_late_union(mut self, enabled: bool) -> Self {
        self.enable_c1_late_union = enabled;
        self
    }

    pub fn with_ensemble_mode(mut self, mode: EnsembleMode) -> Self {
        self.ensemble_mode = mode;
        self
    }

    pub fn with_selector_mode(
        mut self,
        mode: SelectorMode,
        s03_config: crate::native_s03_parity_and_validator::FrozenS03PilotConfig,
        meta: NativeTraceJobMeta,
    ) -> Self {
        crate::seeder::set_cli_seed(meta.seed_id);
        crate::track2::seeder::set_cli_seed(meta.seed_id);
        self.selector_mode = mode;
        self.s03_config = s03_config;
        self.trace_job_meta = meta;
        self
    }

    pub fn audit_pose_physical_validity(
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pose_coords: &[[f64; 3]],
    ) -> PoseBustersCheckResult {
        // 1. Bond length preservation (< 0.05 A)
        let mut max_bond_dev = 0.0_f64;
        for &[u, v] in &ligand.bond_pairs {
            let d_ref = norm3(sub3(ligand.coords_ref[u], ligand.coords_ref[v]));
            let d_cur = norm3(sub3(pose_coords[u], pose_coords[v]));
            let dev = (d_cur - d_ref).abs();
            if dev > max_bond_dev {
                max_bond_dev = dev;
            }
        }

        // 2. Tetrahedral chirality sign preservation
        let chirality_ok = if !ligand.chiral_quads.is_empty() {
            let v_ref = compute_chiral_volumes(&ligand.coords_ref, &ligand.chiral_quads);
            let v_cur = compute_chiral_volumes(pose_coords, &ligand.chiral_quads);
            v_ref
                .iter()
                .zip(v_cur.iter())
                .all(|(&vr, &vc)| vr.signum() == vc.signum())
        } else {
            true
        };

        // 3. Minimum 1-4+ internal nonbonded distance (>= 1.80 A), relative Bondi vdW (1-5+ >= 0.70),
        //    and constrained 1-5 distance-geometry lower bounds (d / d_dg_lower >= 0.705)
        let mut min_int_dist = 99.0_f64;
        let mut min_rel_intra_vdw = 9.99_f64;
        for &[u, v] in &ligand.nonbonded_pairs {
            let d = norm3(sub3(pose_coords[u], pose_coords[v]));
            if d < min_int_dist {
                min_int_dist = d;
            }
            if ligand.topo_dist[u][v] >= 4 {
                let r_sum = (ligand.bondi_radii[u] + ligand.bondi_radii[v]).max(1e-6);
                let rel = d / r_sum;
                if rel < min_rel_intra_vdw {
                    min_rel_intra_vdw = rel;
                }
            }
        }
        for ([u, v], d_dg_lower) in ligand.constrained_15_dg_pairs() {
            let d = norm3(sub3(pose_coords[u], pose_coords[v]));
            let rel = d / d_dg_lower.max(1e-6);
            if rel < min_rel_intra_vdw {
                min_rel_intra_vdw = rel;
            }
        }
        for [u, v] in ligand.acyclic_oh_csp3_pairs() {
            let d = norm3(sub3(pose_coords[u], pose_coords[v]));
            let rel = d / 4.20;
            if rel < min_rel_intra_vdw {
                min_rel_intra_vdw = rel;
            }
        }

        // 4. Minimum intermolecular ligand-receptor distance (>= 1.75 A) & relative Bondi vdW (>= 0.75)
        //    across both inner pocket (`coords_ref`) and outer shell (`outer_coords_ref`)
        let mut min_inter_dist = 99.0_f64;
        let mut min_rel_inter_vdw = 9.99_f64;
        for (i, &lp) in pose_coords.iter().enumerate() {
            let r_l = ligand.bondi_radii[i];
            let lig_metal = ligand.is_metal[i];
            for (a, &rp) in receptor.coords_ref.iter().enumerate() {
                let d = norm3(sub3(lp, rp));
                if d < min_inter_dist {
                    min_inter_dist = d;
                }
                if !lig_metal && !receptor.is_metal[a] {
                    let rel = d / (r_l + receptor.bondi_radii[a]).max(1e-6);
                    if rel < min_rel_inter_vdw {
                        min_rel_inter_vdw = rel;
                    }
                }
            }
            for (a, &rp) in receptor.outer_coords_ref.iter().enumerate() {
                let d = norm3(sub3(lp, rp));
                if d < min_inter_dist {
                    min_inter_dist = d;
                }
                if !lig_metal && !receptor.outer_is_metal.get(a).copied().unwrap_or(false) {
                    let r_rec = receptor.outer_bondi_radii.get(a).copied().unwrap_or(1.70);
                    let rel = d / (r_l + r_rec).max(1e-6);
                    if rel < min_rel_inter_vdw {
                        min_rel_inter_vdw = rel;
                    }
                }
            }
        }

        // 5. Non-local (>= 5 covalent bonds apart) scaffold-locked virtual hydrogen collision check
        //    (>= 1.10 A; catches chain folding where fixed-heavy-atom H-only UFF minimization blows up)
        let min_nonlocal_locked_hh_dist =
            ligand.min_nonlocal_scaffold_locked_virtual_hh_dist(pose_coords);

        let all_valid = max_bond_dev < 0.05
            && chirality_ok
            && min_int_dist >= 1.80
            && min_inter_dist >= 1.75
            && min_rel_intra_vdw >= 0.705
            && min_rel_inter_vdw >= 0.75
            && min_nonlocal_locked_hh_dist.is_finite()
            && min_nonlocal_locked_hh_dist >= crate::io::MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM;

        PoseBustersCheckResult {
            all_valid,
            max_bond_length_dev: max_bond_dev,
            chirality_preserved: chirality_ok,
            min_internal_nonbonded_dist: min_int_dist,
            min_intermolecular_dist: min_inter_dist,
            min_rel_intra_vdw,
            min_rel_inter_vdw,
            min_nonlocal_locked_hh_dist,
        }
    }

    pub fn dock_pool(
        &self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        pocket_radius: f64,
    ) -> (
        Vec<Vec<[f64; 3]>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        KITE3ScoringFunction,
        Vec<PocketHotspot>,
        Vec<[f64; 3]>,
        bool,
        f64,
        StageTimingsMs,
    ) {
        let (poses, energies, q_states, scoring_fn, hotspots, hotspot_clusters, run_dual_track, cavity_shift, st_ms, _pose_origins) =
            self.dock_pool_with_provenance(receptor, ligand, pocket_center, pocket_radius);
        (
            poses,
            energies,
            q_states,
            scoring_fn,
            hotspots,
            hotspot_clusters,
            run_dual_track,
            cavity_shift,
            st_ms,
        )
    }

    pub fn dock_pool_with_provenance(
        &self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        mut pocket_radius: f64,
    ) -> (
        Vec<Vec<[f64; 3]>>,
        Vec<f64>,
        Vec<Vec<f64>>,
        KITE3ScoringFunction,
        Vec<PocketHotspot>,
        Vec<[f64; 3]>,
        bool,
        f64,
        StageTimingsMs,
        Vec<PoseOriginIdentity>,
    ) {
        let has_catalytic_metal = receptor.has_catalytic_metal_near(&pocket_center, 10.0);

        if pocket_radius > 10.0 {
            if !has_catalytic_metal && (ligand.num_atoms() >= 34 || ligand.num_torsions() >= 8) {
                pocket_radius = pocket_radius.min(12.5);
            } else {
                pocket_radius = pocket_radius.min(9.5);
            }
        }

        let mut st_ms = StageTimingsMs::default();
        let t_tree = Instant::now();
        let manifold = TorsionManifold::new(ligand, self.orthogonalize_torsions);
        st_ms.ligand_load_and_tree_ms += t_tree.elapsed().as_secs_f64() * 1000.0;
        let mut seeder = PharmacophoreCliqueSeeder::new();

        let run_dual_track = self.enable_dual_track
            && ligand.num_torsions() >= 1
            && self.opt_config.num_walkers >= 48;

        let mut w_track_a = self.trajectory_weights.clone();
        if run_dual_track {
            w_track_a.w_torsion_prior = 0.0;
        }
        let mut scoring_fn = KITE3ScoringFunction::new(
            receptor.clone(),
            ligand.clone(),
            Some(w_track_a.clone()),
            Some(pocket_center),
        );

        let t_hs = Instant::now();
        let _ = seeder.extract_pocket_hotspots(receptor, pocket_center, pocket_radius, 1.5);
        st_ms.grid_and_hotspot_ms += t_hs.elapsed().as_secs_f64() * 1000.0;

        let t_seed = Instant::now();
        let q_lig_seeds_a = seeder.generate_clique_seeds(
            receptor,
            ligand,
            pocket_center,
            self.opt_config.num_walkers,
            pocket_radius,
            !run_dual_track,
            true,
        );
        scoring_fn.cavity_centroid = seeder.cavity_centroid;

        let (hop_thetas, _) = generate_torsion_conformers(ligand, 24, 2026);
        st_ms.seeding_and_conformer_ms += t_seed.elapsed().as_secs_f64() * 1000.0;
        let sub_targets = seeder.subpocket_centers.clone();

        let (cavity_shift, grid_center) = if let Some(cc) = seeder.cavity_centroid {
            let shift = norm3(sub3(cc, pocket_center));
            let gc = scale3(add3(pocket_center, cc), 0.5);
            (shift, gc)
        } else {
            (0.0, pocket_center)
        };

        let t_grid = Instant::now();
        let fast_grid = TrilinearGrid::from_receptor(
            receptor,
            grid_center,
            (2.2 * pocket_radius + cavity_shift).max(22.0),
            0.45,
            Some(&w_track_a),
        );
        st_ms.grid_and_hotspot_ms += t_grid.elapsed().as_secs_f64() * 1000.0;
        let t_opt_start = Instant::now();

        let optimizer_a = ManifoldDockingOptimizer::new(
            &manifold,
            &scoring_fn,
            self.opt_config.clone(),
            Some(&fast_grid),
            Some(pocket_center),
        )
        .with_basin_hopping_targets(sub_targets.clone(), hop_thetas.clone());
        let (mut poses, mut energies, mut q_states, mut walker_archive, lbfgs_a, walker_slots_a) =
            optimizer_a.optimize_with_archive_and_provenance(&q_lig_seeds_a);
        let mut track_lbfgs = vec![lbfgs_a];
        let mut pose_origins: Vec<PoseOriginIdentity> = Vec::with_capacity(poses.len());
        for (idx, &w_slot) in walker_slots_a.iter().enumerate() {
            pose_origins.push(PoseOriginIdentity::new_at_creation_time(
                &self.trace_job_meta.run_id,
                RuntimeBranchId::Track1CliqueSlot0,
                self.trace_job_meta.seed_id,
                w_slot,
                idx as u32,
            ));
        }

        if run_dual_track {
            let mut w_track_b = self.trajectory_weights.clone();
            w_track_b.w_torsion_prior = 0.06;
            let scoring_fn_b = KITE3ScoringFunction::new(
                receptor.clone(),
                ligand.clone(),
                Some(w_track_b),
                Some(pocket_center),
            );
            let q_lig_seeds_b = seeder.generate_clique_seeds(
                receptor,
                ligand,
                pocket_center,
                self.opt_config.num_walkers,
                pocket_radius,
                true,
                true,
            );
            let mut cfg_b = self.opt_config.clone();
            cfg_b.enable_soft_to_hard_annealing = true;
            let optimizer_b = ManifoldDockingOptimizer::new(
                &manifold,
                &scoring_fn_b,
                cfg_b,
                Some(&fast_grid),
                Some(pocket_center),
            )
            .with_basin_hopping_targets(sub_targets, hop_thetas);
            let (poses_b, energies_b, q_states_b, archive_b, lbfgs_b, walker_slots_b) =
                optimizer_b.optimize_with_archive_and_provenance(&q_lig_seeds_b);
            for (idx, &w_slot) in walker_slots_b.iter().enumerate() {
                pose_origins.push(PoseOriginIdentity::new_at_creation_time(
                    &self.trace_job_meta.run_id,
                    RuntimeBranchId::Track1TorsionAnnealed,
                    self.trace_job_meta.seed_id,
                    w_slot,
                    idx as u32,
                ));
            }
            poses.extend(poses_b);
            energies.extend(energies_b);
            q_states.extend(q_states_b);
            walker_archive.extend(archive_b);
            track_lbfgs.push(lbfgs_b);
        }

        let run_groove_track = self.enable_dual_track
            && !has_catalytic_metal
            && (ligand.num_atoms() >= 34 || ligand.num_torsions() >= 8)
            && self.opt_config.num_walkers >= 48;

        if run_groove_track {
            let q_groove_seeds = seeder.generate_principal_axis_groove_seeds(
                receptor,
                ligand,
                pocket_center,
                64,
                pocket_radius,
                true,
            );
            let (poses_g, energies_g, q_states_g) =
                optimizer_a.optimize_hierarchical_groove(&q_groove_seeds, 32, 20);
            let (poses_g_nms, energies_g_nms, q_states_g_nms, groove_keep_idx) =
                nms_pose_clustering_with_indices(&poses_g, &energies_g, &q_states_g, 1.15, 16);
            for (idx, &g_slot) in groove_keep_idx.iter().enumerate() {
                pose_origins.push(PoseOriginIdentity::new_at_creation_time(
                    &self.trace_job_meta.run_id,
                    RuntimeBranchId::Track1PrincipalAxisGroove,
                    self.trace_job_meta.seed_id,
                    g_slot as u32,
                    idx as u32,
                ));
            }
            walker_archive.extend(poses_g_nms.iter().cloned());
            track_lbfgs.push(poses_g_nms.clone());
            poses.extend(poses_g_nms);
            energies.extend(energies_g_nms);
            q_states.extend(q_states_g_nms);
        }

        optimizer_a.polish_posebusters_clashes(&mut poses, &mut energies, &mut q_states);
        st_ms.manifold_opt_ms += t_opt_start.elapsed().as_secs_f64() * 1000.0;
        scoring_fn.walker_basin_coords = walker_archive;
        scoring_fn.track_lbfgs_coords = track_lbfgs;

        (
            poses,
            energies,
            q_states,
            scoring_fn,
            seeder.last_hotspots,
            seeder.hotspot_clusters,
            run_dual_track,
            cavity_shift,
            st_ms,
            pose_origins,
        )
    }

    pub fn dock(
        &self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        pocket_radius: f64,
    ) -> DockingResult {
        crate::optimizer::reset_eval_counters();
        let t0 = Instant::now();
        let (
            mut poses,
            mut energies,
            mut q_states,
            scoring_fn_final,
            hotspots,
            hotspot_clusters,
            run_dual_track,
            cavity_shift,
            mut stage_timings_ms,
            mut t1_pose_origins,
        ) = self.dock_pool_with_provenance(receptor, ligand, pocket_center, pocket_radius);

        let t1_pre_nms_branch_poses: Vec<(PoseOriginIdentity, Vec<[f64; 3]>, f64)> = t1_pose_origins
            .iter()
            .cloned()
            .zip(poses.iter().cloned().zip(energies.iter().copied()))
            .map(|(orig, (p, e))| (orig, p, e))
            .collect();

        let mut pre_nms_pool = Vec::new();
        if self.retain_pre_nms_pool && self.ensemble_mode != EnsembleMode::StrategyB {
            pre_nms_pool.extend(poses.iter().zip(&energies).map(|(coords, &energy)| {
                PreNmsPose {
                    coordinates: coords.clone(),
                    energy,
                    rerank_score: None,
                }
            }));
        }

        let t_rr_start = Instant::now();
        let ablation_mode = crate::seeder::get_ablation_mode();
        let use_reranker = self.enable_pool_reranker && ablation_mode != 2;
        let mut rerank_scores = energies.clone();
        if !(self.enable_c1_late_union && self.ensemble_mode == EnsembleMode::StrategyB) {
            if use_reranker && poses.len() > 1 {
                let (p, e, q, rr, keep_idx) = self.pool_reranker.rerank_pool_with_indices(
                    &poses,
                    &energies,
                    &q_states,
                    &scoring_fn_final,
                    pocket_center,
                    &hotspots,
                    &hotspot_clusters,
                    self.opt_config.rmsd_cluster_cutoff,
                    10,
                );
                poses = p;
                energies = e;
                q_states = q;
                rerank_scores = rr;
                t1_pose_origins = keep_idx
                    .into_iter()
                    .filter_map(|i| t1_pose_origins.get(i).cloned())
                    .collect();
            } else if poses.len() > 1 {
                let (p, e, q, keep_idx) = nms_pose_clustering_with_indices(
                    &poses,
                    &energies,
                    &q_states,
                    self.opt_config.rmsd_cluster_cutoff,
                    10,
                );
                poses = p;
                energies = e;
                q_states = q;
                rerank_scores = energies.clone();
                t1_pose_origins = keep_idx
                    .into_iter()
                    .filter_map(|i| t1_pose_origins.get(i).cloned())
                    .collect();
            }
        }

        let mut pre_nms_trace_archive: Option<
            crate::native_s03_parity_and_validator::RealNativePreNmsTraceArchive,
        > = None;

        if self.ensemble_mode == EnsembleMode::StrategyB {
            let t_t2 = Instant::now();
            let mut lig_canon = ligand.clone();
            if ablation_mode != 5 {
                lig_canon.canonicalize_conformation_and_frame();
            }

            let mut opt_t2 = crate::track2::optimizer::OptimizerConfig::default();
            opt_t2.num_walkers = self.opt_config.num_walkers;
            opt_t2.adadelta_steps = self.opt_config.adadelta_steps;
            opt_t2.bpmc_cycles = self.opt_config.bpmc_cycles;
            opt_t2.lbfgs_top_k = self.opt_config.lbfgs_top_k;
            opt_t2.lbfgs_steps = self.opt_config.lbfgs_steps;
            opt_t2.rmsd_cluster_cutoff = self.opt_config.rmsd_cluster_cutoff;

            let engine_t2 = crate::track2::engine::KITE3Engine::new(
                None,
                Some(opt_t2),
                None,
                use_reranker,
                self.enable_dual_track,
                self.orthogonalize_torsions,
            )
            .with_c1_late_union(self.enable_c1_late_union)
            .with_provenance_run_context(
                self.trace_job_meta.run_id.clone(),
                self.trace_job_meta.seed_id,
            );

            let has_cat_metal = receptor.has_catalytic_metal_near(&pocket_center, 10.0);
            let span_canon = crate::io::compute_ligand_span(&lig_canon);
            let pocket_radius_t2 = if !has_cat_metal && span_canon >= 18.0 {
                pocket_radius.max((0.55 * span_canon).min(12.5))
            } else {
                pocket_radius
            };

            let res_t2 = engine_t2.dock(receptor, ligand, pocket_center, pocket_radius_t2);
            let mut poses_t2 = res_t2.poses;
            let mut energies_t2 = res_t2.energies;
            let mut q_states_t2 = res_t2.manifold_states;
            let mut t2_pre_nms_branch_poses = res_t2.pre_nms_branch_poses;
            let t2_selected_pose_origins = res_t2.selected_pose_origins;

            // Construct the canonical union scoring function (matching frozen_rescore)
            let mut seeder_u = PharmacophoreCliqueSeeder::new();
            let hotspots_u =
                seeder_u.extract_pocket_hotspots(receptor, pocket_center, pocket_radius, 1.5);
            let mut tw_u = ScoringWeights::trajectory_defaults();
            if lig_canon.num_torsions() >= 1 {
                tw_u.w_torsion_prior = 0.0;
            }
            let mut sf_union = KITE3ScoringFunction::new(
                receptor.clone(),
                lig_canon.clone(),
                Some(tw_u.clone()),
                Some(pocket_center),
            );
            sf_union.cavity_centroid = seeder_u.cavity_centroid;
            sf_union.walker_basin_coords = Vec::new();
            sf_union.track_lbfgs_coords = Vec::new();

            // Polish any Track-2 candidate pose that has an outer-shell or internal 1..4/1..5 DG clash
            let manifold_canon = TorsionManifold::new(&lig_canon, self.orthogonalize_torsions);
            let optimizer_u = ManifoldDockingOptimizer::new(
                &manifold_canon,
                &sf_union,
                self.opt_config.clone(),
                None,
                Some(pocket_center),
            );
            let t_t2_polish = Instant::now();
            stage_timings_ms.t2_clash_polish_candidate_count = poses_t2.len();
            optimizer_u.polish_posebusters_clashes(
                &mut poses_t2,
                &mut energies_t2,
                &mut q_states_t2,
            );
            stage_timings_ms.t2_clash_polish_ms = t_t2_polish.elapsed().as_secs_f64() * 1000.0;
            for (idx, sel_orig) in t2_selected_pose_origins.iter().enumerate() {
                if let Some(p_pol) = poses_t2.get(idx) {
                    let e_pol = energies_t2.get(idx).copied().unwrap_or(0.0);
                    if let Some((_orig, coords_slot, e_slot)) = t2_pre_nms_branch_poses
                        .iter_mut()
                        .find(|(orig, _, _)| {
                            orig.branch_id == sel_orig.branch_id
                                && orig.trajectory_id == sel_orig.trajectory_id
                        })
                    {
                        *coords_slot = p_pol.clone();
                        *e_slot = e_pol;
                    }
                }
            }

            // Deduplicate Track-1 and Track-2 poses at 0.25 A direct RMSD
            let rmsd_direct = |pa: &[[f64; 3]], pb: &[[f64; 3]]| -> f64 {
                let n = pa.len().min(pb.len()).max(1) as f64;
                let s: f64 = pa
                    .iter()
                    .zip(pb.iter())
                    .map(|(&a, &b)| {
                        let d = sub3(a, b);
                        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                    })
                    .sum();
                (s / n).sqrt()
            };

            let mut union_poses: Vec<Vec<[f64; 3]>> = Vec::with_capacity(poses.len() + poses_t2.len());
            let mut union_orig_energies: Vec<f64> = Vec::with_capacity(poses.len() + poses_t2.len());
            let mut union_q: Vec<Vec<f64>> = Vec::with_capacity(poses.len() + poses_t2.len());
            let mut union_from_t2: Vec<bool> = Vec::with_capacity(poses.len() + poses_t2.len());
            let mut union_origins: Vec<PoseOriginIdentity> =
                Vec::with_capacity(poses.len() + poses_t2.len());
            let mut union_dedup_dropped_count = 0usize;

            stage_timings_ms.manifold_opt_ms += t_t2.elapsed().as_secs_f64() * 1000.0;
            if ablation_mode == 1 {
                poses.clear();
                energies.clear();
                q_states.clear();
                t1_pose_origins.clear();
            }
            for i in 0..poses.len() {
                if union_poses.iter().all(|ref_p| rmsd_direct(&poses[i], ref_p) >= 0.25) {
                    union_poses.push(poses[i].clone());
                    union_orig_energies.push(energies[i]);
                    union_q.push(q_states[i].clone());
                    union_from_t2.push(false);
                    if let Some(orig) = t1_pose_origins.get(i) {
                        union_origins.push(orig.clone());
                    }
                } else {
                    union_dedup_dropped_count += 1;
                }
            }
            for i in 0..poses_t2.len() {
                if union_poses
                    .iter()
                    .all(|ref_p| rmsd_direct(&poses_t2[i], ref_p) >= 0.25)
                {
                    union_poses.push(poses_t2[i].clone());
                    union_orig_energies.push(energies_t2[i]);
                    union_q.push(q_states_t2[i].clone());
                    union_from_t2.push(true);
                    if let Some(orig) = t2_selected_pose_origins.get(i) {
                        union_origins.push(orig.clone());
                    }
                } else {
                    union_dedup_dropped_count += 1;
                }
            }

            let union_energies_eval: Vec<f64> = union_poses
                .iter()
                .map(|p| sf_union.evaluate_detailed(p, Some(&tw_u), None).total)
                .collect();

            let mut feats = CandidatePoolReranker::extract_pool_features_with_energies(
                &union_poses,
                Some(&union_energies_eval),
                &sf_union,
                pocket_center,
                &hotspots_u,
                &seeder_u.hotspot_clusters,
            );

            let mut union_rr: Vec<f64> = Vec::with_capacity(union_poses.len());
            let mut union_base_rr: Vec<f64> = Vec::with_capacity(union_poses.len());
            let mut union_ec: Vec<f64> = Vec::with_capacity(union_poses.len());
            let mut union_pb_ok: Vec<bool> = Vec::with_capacity(union_poses.len());

            for idx in 0..union_poses.len() {
                let tor_slot0 = scoring_fn_final.compute_torsion_dihedral_prior_with_grad(
                    &union_poses[idx],
                    1.0,
                    None,
                );
                feats[idx].tor_prior_unit = feats[idx].tor_prior_unit.min(tor_slot0);
                let tor_max_slot0 =
                    scoring_fn_final.compute_max_single_rotor_torsion_prior(&union_poses[idx]);
                feats[idx].tor_max_single_bond = feats[idx].tor_max_single_bond.min(tor_max_slot0);
                let base_rr = if !use_reranker {
                    union_energies_eval[idx]
                } else {
                    feats[idx].score(&self.pool_reranker.weights)
                };
                let rw = &self.pool_reranker.weights;
                let db0 = (feats[idx].dist_box - rw.r_box0).max(0.0);
                let db_out = (feats[idx].dist_box - rw.r_box_outer).max(0.0);
                let ec_val = rw.w_box * db0 * db0 + rw.w_box_outer * db_out * db_out;
                let conf_restructure_prior = if union_from_t2[idx] && ablation_mode != 1 && use_reranker {
                    2.10
                } else {
                    0.0
                };
                let val = Self::audit_pose_physical_validity(receptor, ligand, &union_poses[idx]);
                let pen = if val.all_valid || ablation_mode == 3 { 0.0 } else { 500.0 };
                union_base_rr.push(base_rr);
                union_ec.push(ec_val);
                union_pb_ok.push(val.all_valid);
                union_rr.push(base_rr + conf_restructure_prior + pen);
            }

            if self.retain_pre_nms_pool {
                pre_nms_pool.extend(union_poses.iter().enumerate().map(|(i, coords)| {
                    PreNmsPose {
                        coordinates: coords.clone(),
                        energy: union_orig_energies[i],
                        rerank_score: Some(union_rr[i]),
                    }
                }));
            }

            if self.selector_mode != SelectorMode::LegacyStrategyB {
                use crate::native_s03_parity_and_validator::{
                    build_canonical_to_original_atom_map, compute_ligand_topology_sha256,
                    compute_pre_selector_union_pool_sha256, evaluate_native_pre_nms_archive,
                    AtomOrderConvention, PrecomputedLigandSymmetryPlan,
                    RealCandidateScoreComponents, RealNativePreNmsTraceArchive,
                    RealPreNmsUnionCandidate, RealStartGroupBasinArchive, RealStartGroupMemberPose,
                };

                let t_sym = Instant::now();
                let sym_plan = PrecomputedLigandSymmetryPlan::from_topology_with_cap(ligand, 4096, 4096)
                    .expect("PrecomputedLigandSymmetryPlan extraction failed closed");
                stage_timings_ms.symmetry_plan_ms = t_sym.elapsed().as_secs_f64() * 1000.0;

                let t_s03 = Instant::now();
                let meta = &self.trace_job_meta;
                let topo_sha = compute_ligand_topology_sha256(ligand);
                let (canon_to_orig_map, orig_to_canon_map, atom_map_sha) =
                    build_canonical_to_original_atom_map(ligand);

                let canonical_branches = [
                    RuntimeBranchId::Track1CliqueSlot0,
                    RuntimeBranchId::Track1TorsionAnnealed,
                    RuntimeBranchId::Track1PrincipalAxisGroove,
                    RuntimeBranchId::Track2CanonClique,
                    RuntimeBranchId::Track2CanonAnnealed,
                    RuntimeBranchId::Track2PrincipalAxisGroove,
                    RuntimeBranchId::Track2RingBridge,
                ];

                let mut start_groups = Vec::with_capacity(canonical_branches.len());
                for br_id in canonical_branches {
                    let branch_entries: Vec<&(PoseOriginIdentity, Vec<[f64; 3]>, f64)> =
                        t1_pre_nms_branch_poses
                            .iter()
                            .chain(t2_pre_nms_branch_poses.iter())
                            .filter(|(orig, _, _)| orig.branch_id == br_id)
                            .collect();
                    if branch_entries.is_empty() {
                        continue;
                    }
                    let gid = br_id.canonical_group_id();
                    let fam = br_id.expected_seeding_family();
                    let first_proof = branch_entries[0].0.rng_proof.clone();
                    let mut members = Vec::with_capacity(branch_entries.len());
                    for (m_idx, (orig, coords, e_lbfgs)) in branch_entries.iter().enumerate() {
                        members.push(RealStartGroupMemberPose {
                            pose_id: format!("{}_{}_m{}", meta.complex_id, gid, m_idx),
                            walker_id: orig.producer_walker_slot,
                            trajectory_id: orig.trajectory_id.clone(),
                            post_lbfgs_energy_kcal_mol: *e_lbfgs,
                            heavy_coords: (*coords).clone(),
                            origin: Some((*orig).clone()),
                        });
                    }
                    let cap = members.len().max(64);
                    start_groups.push(RealStartGroupBasinArchive {
                        group_id: gid.to_string(),
                        run_id: meta.run_id.clone(),
                        branch_id: br_id,
                        seeding_family: fam,
                        origin_tracking_mode: ProvenanceOriginTrackingMode::CreationTimeTrackedPayload,
                        rng_proof: Some(first_proof.clone()),
                        rng_stream_seed: first_proof.seeder_rng_initial_state_u64,
                        atom_order_convention: AtomOrderConvention::CanonicalMorganWl,
                        ligand_topology_sha256: topo_sha.clone(),
                        weight_wb: 1.0,
                        max_group_member_cap: cap,
                        raw_generated_trajectory_count: members.len(),
                        dropped_or_capped_member_count: 0,
                        is_lossy_truncated: false,
                        member_poses: members,
                    });
                }

                let mut pre_nms_candidates = Vec::with_capacity(union_poses.len());
                for idx in 0..union_poses.len() {
                    let orig = union_origins
                        .get(idx)
                        .expect("Every pre-NMS union candidate must carry creation-time PoseOriginIdentity");
                    let br_id = orig.branch_id;
                    let cb_term = if br_id.is_track2() {
                        self.s03_config.c_b_score_units
                    } else {
                        0.0
                    };
                    let phys_pen = if union_pb_ok[idx] {
                        0.0
                    } else {
                        self.s03_config.physical_invalid_penalty_score_units
                    };
                    let b0_tot = union_base_rr[idx] + cb_term + phys_pen;

                    pre_nms_candidates.push(RealPreNmsUnionCandidate {
                        pose_id: format!("{}_cand_{}", meta.complex_id, idx),
                        pre_nms_union_idx: idx,
                        branch_id: br_id,
                        start_group_id: orig.group_id.clone(),
                        walker_id: orig.producer_walker_slot,
                        trajectory_id: orig.trajectory_id.clone(),
                        rng_stream_seed: orig.rng_proof.seeder_rng_initial_state_u64,
                        origin: Some(orig.clone()),
                        tor_max_single_bond: feats[idx].tor_max_single_bond,
                        eclipsed_rotor_beta_score_units: 0.0,
                        eclipsed_rotor_tau_unit: self.s03_config.eclipsed_rotor_tau_unit,
                        eclipsed_rotor_excess: 0.0,
                        eclipsed_rotor_penalty_score_units: 0.0,
                        heavy_coords: union_poses[idx].clone(),
                        score_components: RealCandidateScoreComponents {
                            traj_energy_kcal_mol: union_energies_eval[idx],
                            base_rerank_score_without_branch_or_penalty_units: union_base_rr[idx],
                            b0_center_prior_ec_units: union_ec[idx],
                            track2_branch_prior_cb_units: cb_term,
                            physical_all_valid: union_pb_ok[idx],
                            physical_validity_penalty_units: phys_pen,
                            b0_total_score_units: b0_tot,
                            tor_prior_unit: feats[idx].tor_prior_unit,
                            tor_prior_alpha_score_units: 0.0,
                            tor_prior_adjustment_units: 0.0,
                            tor_max_single_bond: feats[idx].tor_max_single_bond,
                            eclipsed_rotor_beta_score_units: 0.0,
                            eclipsed_rotor_tau_unit: self.s03_config.eclipsed_rotor_tau_unit,
                            eclipsed_rotor_excess: 0.0,
                            eclipsed_rotor_penalty_score_units: 0.0,
                            s03_group_votes: Vec::new(),
                            s03_group_min_d_sym_angstrom: Vec::new(),
                            s03_supported_weight_numerator: 0.0,
                            s03_total_weight_denominator: start_groups.len() as f64,
                            s03_consensus_fraction_c: 0.0,
                            s03_consensus_bonus_units: 0.0,
                            total_selector_score_units: b0_tot,
                        },
                    });
                }

                let pool_sha =
                    compute_pre_selector_union_pool_sha256(&start_groups, &pre_nms_candidates);
                let raw_archive = RealNativePreNmsTraceArchive {
                    schema_version: "1.1.0".to_string(),
                    job_id: meta.job_id.clone(),
                    run_id: meta.run_id.clone(),
                    complex_id: meta.complex_id.clone(),
                    panel: meta.panel.clone(),
                    seed_id: meta.seed_id,
                    arm: self.selector_mode.as_str().to_string(),
                    eclipsed_rotor_beta_score_units: self.s03_config.eclipsed_rotor_beta_score_units,
                    eclipsed_rotor_tau_unit: self.s03_config.eclipsed_rotor_tau_unit,
                    frozen_config: self.s03_config,
                    atom_order_convention: AtomOrderConvention::CanonicalMorganWl,
                    canonical_to_original_atom_indices: canon_to_orig_map,
                    original_to_canonical_atom_indices: orig_to_canon_map,
                    atom_map_sha256: atom_map_sha,
                    expected_heavy_atoms: sym_plan.num_atoms,
                    explicit_automorphism_count: sym_plan.explicit_automorphisms.len(),
                    automorphism_cap: sym_plan.max_explicit_automorphisms_cap,
                    receptor_sha256: meta.receptor_sha256.clone(),
                    ligand_sha256: meta.ligand_sha256.clone(),
                    box_sha256: meta.box_sha256.clone(),
                    input_command_sha256: meta.input_command_sha256.clone(),
                    source_tree_sha256: meta.source_tree_sha256.clone(),
                    binary_sha256: meta.binary_sha256.clone(),
                    main_weights_sha256: meta.main_weights_sha256.clone(),
                    track2_weights_sha256: meta.track2_weights_sha256.clone(),
                    ligand_topology_sha256: topo_sha,
                    pre_selector_union_pool_sha256: pool_sha,
                    max_pre_nms_candidates_cap: pre_nms_candidates.len().max(192),
                    start_groups,
                    pre_nms_candidates,
                    pre_nms_to_post_nms_map: Vec::new(),
                    post_nms_top10_pose_ids: Vec::new(),
                    selected_top1_pose_id: String::new(),
                    selected_top1_pre_nms_idx: 0,
                    selected_top1_total_score_units: 0.0,
                    quarantined_candidates: Vec::new(),
                    quarantined_group_members: Vec::new(),
                    union_dedup_dropped_count,
                    nms_suppressed_count: 0,
                    total_d_sym_calls: 0,
                    total_automorphism_perms_evaluated: 0,
                    total_centroid_pruned_pairs: 0,
                };

                let eval_archive = evaluate_native_pre_nms_archive(&raw_archive, &sym_plan)
                    .expect("evaluate_native_pre_nms_archive failed closed");
                stage_timings_ms.s03_selector_ms = t_s03.elapsed().as_secs_f64() * 1000.0;

                let mut keep_idx: Vec<usize> =
                    Vec::with_capacity(eval_archive.post_nms_top10_pose_ids.len());
                for pid in &eval_archive.post_nms_top10_pose_ids {
                    if let Some(c) = eval_archive
                        .pre_nms_candidates
                        .iter()
                        .find(|c| &c.pose_id == pid)
                    {
                        keep_idx.push(c.pre_nms_union_idx);
                    }
                }
                poses = keep_idx.iter().map(|&i| union_poses[i].clone()).collect();
                energies = keep_idx
                    .iter()
                    .map(|&i| union_orig_energies[i])
                    .collect();
                q_states = keep_idx.iter().map(|&i| union_q[i].clone()).collect();
                rerank_scores = keep_idx
                    .iter()
                    .map(|&i| {
                        eval_archive
                            .pre_nms_candidates
                            .iter()
                            .find(|c| c.pre_nms_union_idx == i)
                            .map(|c| c.score_components.total_selector_score_units)
                            .unwrap_or(union_rr[i])
                    })
                    .collect();
                pre_nms_trace_archive = Some(eval_archive);
            } else {
                let mut ord: Vec<usize> = (0..union_poses.len()).collect();
                ord.sort_by(|&a, &b| union_rr[a].total_cmp(&union_rr[b]));

                let mut keep_idx: Vec<usize> = Vec::new();
                let cut = self.opt_config.rmsd_cluster_cutoff;
                for &idx in &ord {
                    let cand = &union_poses[idx];
                    let distinct = keep_idx
                        .iter()
                        .all(|&k| rmsd_direct(cand, &union_poses[k]) >= cut);
                    if distinct {
                        keep_idx.push(idx);
                        if keep_idx.len() >= 10 {
                            break;
                        }
                    }
                }
                for &idx in &ord {
                    if keep_idx.len() >= 10 {
                        break;
                    }
                    if !keep_idx.contains(&idx) {
                        keep_idx.push(idx);
                    }
                }

                poses = keep_idx.iter().map(|&i| union_poses[i].clone()).collect();
                energies = keep_idx
                    .iter()
                    .map(|&i| union_orig_energies[i])
                    .collect();
                q_states = keep_idx.iter().map(|&i| union_q[i].clone()).collect();
                rerank_scores = keep_idx.iter().map(|&i| union_rr[i]).collect();
            }
        }

        let (affinity_prediction, pose_affinity_dg_kcal, pose_congeneric_dg_kcal) =
            compute_pose_affinity_predictions(&poses, &scoring_fn_final, pocket_center);

        let top_pose_breakdown = scoring_fn_final.evaluate_detailed(&poses[0], None, None);
        let top_pose_validity = Self::audit_pose_physical_validity(receptor, ligand, &poses[0]);
        let eff_tor_alpha = self.s03_config.tor_prior_alpha_score_units;
        let eff_eclipsed_beta = self.s03_config.eclipsed_rotor_beta_score_units;
        let eff_eclipsed_tau = self.s03_config.eclipsed_rotor_tau_unit;
        let mut pose_tor_prior_unit = Vec::with_capacity(poses.len());
        let mut pose_tor_max_single_bond = Vec::with_capacity(poses.len());
        let mut pose_eclipsed_rotor_excess = Vec::with_capacity(poses.len());
        let mut pose_eclipsed_rotor_penalty_score_units = Vec::with_capacity(poses.len());
        let mut pose_r8_eclipsed_metrics = Vec::with_capacity(poses.len());
        if let Some(ref arch) = pre_nms_trace_archive {
            for (rk, pid) in arch.post_nms_top10_pose_ids.iter().enumerate() {
                if let Some(c) = arch.pre_nms_candidates.iter().find(|c| &c.pose_id == pid) {
                    let sc = &c.score_components;
                    pose_tor_prior_unit.push(sc.tor_prior_unit);
                    pose_tor_max_single_bond.push(sc.tor_max_single_bond);
                    pose_eclipsed_rotor_excess.push(sc.eclipsed_rotor_excess);
                    pose_eclipsed_rotor_penalty_score_units
                        .push(sc.eclipsed_rotor_penalty_score_units);
                    pose_r8_eclipsed_metrics.push(PoseEclipsedRotorMetrics {
                        rank: rk,
                        pose_id: c.pose_id.clone(),
                        pre_nms_union_idx: c.pre_nms_union_idx,
                        b0_total_score_units: sc.b0_total_score_units,
                        tor_prior_unit: sc.tor_prior_unit,
                        tor_prior_alpha_score_units: sc.tor_prior_alpha_score_units,
                        tor_prior_adjustment_units: sc.tor_prior_adjustment_units,
                        tor_max_single_bond: sc.tor_max_single_bond,
                        eclipsed_rotor_beta_score_units: sc.eclipsed_rotor_beta_score_units,
                        eclipsed_rotor_tau_unit: sc.eclipsed_rotor_tau_unit,
                        eclipsed_rotor_excess: sc.eclipsed_rotor_excess,
                        eclipsed_rotor_penalty_score_units: sc.eclipsed_rotor_penalty_score_units,
                        total_selector_score_units: sc.total_selector_score_units,
                    });
                }
            }
        } else {
            for (rk, p_coords) in poses.iter().enumerate() {
                let t_u = scoring_fn_final.compute_torsion_dihedral_prior_with_grad(p_coords, 1.0, None);
                let t_max = scoring_fn_final.compute_max_single_rotor_torsion_prior(p_coords);
                let ex = (t_max - eff_eclipsed_tau).max(0.0);
                let pen = if eff_eclipsed_beta == 0.0 {
                    0.0
                } else {
                    eff_eclipsed_beta * ex
                };
                let rr_s = rerank_scores
                    .get(rk)
                    .copied()
                    .unwrap_or_else(|| energies.get(rk).copied().unwrap_or(0.0));
                pose_tor_prior_unit.push(t_u);
                pose_tor_max_single_bond.push(t_max);
                pose_eclipsed_rotor_excess.push(ex);
                pose_eclipsed_rotor_penalty_score_units.push(pen);
                pose_r8_eclipsed_metrics.push(PoseEclipsedRotorMetrics {
                    rank: rk,
                    pose_id: format!("pose_{rk}"),
                    pre_nms_union_idx: rk,
                    b0_total_score_units: rr_s,
                    tor_prior_unit: t_u,
                    tor_prior_alpha_score_units: eff_tor_alpha,
                    tor_prior_adjustment_units: eff_tor_alpha * t_u,
                    tor_max_single_bond: t_max,
                    eclipsed_rotor_beta_score_units: eff_eclipsed_beta,
                    eclipsed_rotor_tau_unit: eff_eclipsed_tau,
                    eclipsed_rotor_excess: ex,
                    eclipsed_rotor_penalty_score_units: pen,
                    total_selector_score_units: rr_s,
                });
            }
        }
        let top1_tor_max = pose_tor_max_single_bond.first().copied().unwrap_or(0.0);
        let top1_excess = pose_eclipsed_rotor_excess.first().copied().unwrap_or(0.0);
        let top1_eclipsed_pen = pose_eclipsed_rotor_penalty_score_units
            .first()
            .copied()
            .unwrap_or(0.0);
        stage_timings_ms.rerank_nms_affinity_ms = t_rr_start.elapsed().as_secs_f64() * 1000.0;
        let (grid_evalcount, grid_grad_evalcount, exact_evalcount) =
            crate::optimizer::get_eval_counters();
        stage_timings_ms.grid_evalcount = grid_evalcount;
        stage_timings_ms.grid_grad_evalcount = grid_grad_evalcount;
        stage_timings_ms.exact_evalcount = exact_evalcount;
        let elapsed = t0.elapsed().as_secs_f64();

        DockingResult {
            pre_nms_pool,
            poses,
            energies,
            rerank_scores,
            manifold_states: q_states,
            top_pose_breakdown,
            top_pose_validity,
            affinity_prediction,
            pose_affinity_dg_kcal,
            pose_congeneric_dg_kcal,
            ensemble_mode: self.ensemble_mode,
            selector_mode: self.selector_mode,
            tor_prior_alpha_score_units: eff_tor_alpha,
            eclipsed_rotor_beta_score_units: eff_eclipsed_beta,
            eclipsed_rotor_tau_unit: eff_eclipsed_tau,
            tor_max_single_bond: top1_tor_max,
            eclipsed_rotor_excess: top1_excess,
            eclipsed_rotor_penalty_score_units: top1_eclipsed_pen,
            pose_tor_prior_unit,
            pose_tor_max_single_bond,
            pose_eclipsed_rotor_excess,
            pose_eclipsed_rotor_penalty_score_units,
            pose_r8_eclipsed_metrics,
            pre_nms_trace_archive,
            num_ligand_atoms: ligand.num_atoms(),
            num_rotatable_bonds: ligand.num_torsions(),
            num_rec_pocket_atoms: receptor.num_atoms(),
            num_walkers: self.opt_config.num_walkers,
            dual_track_enabled: run_dual_track,
            cavity_centroid_shift: cavity_shift,
            elapsed_seconds: elapsed,
            grid_evalcount,
            grid_grad_evalcount,
            exact_evalcount,
            stage_timings_ms,
        }
    }

    /// Convenience end-to-end docking from receptor `.pdb`/`.pdbqt`, query `.sdf`, and `box.json`.
    pub fn dock_from_files<P1: AsRef<Path>, P2: AsRef<Path>, P3: AsRef<Path>>(
        &self,
        receptor_pdb_path: P1,
        query_sdf_path: P2,
        box_json_path: P3,
        base_pocket_cutoff: f64,
    ) -> Result<(DockingResult, MoleculeTopology, MoleculeTopology), String> {
        let box_spec = load_box_json(box_json_path)?;
        let pocket_center = box_spec.center;
        let box_size = box_spec.size;
        let raw_pocket_radius =
            0.5 * box_size[0].max(box_size[1]).max(box_size[2]);

        let t_rec0 = Instant::now();
        let mut rec_topo = load_receptor_pocket_from_pdb(
            &receptor_pdb_path,
            &pocket_center,
            base_pocket_cutoff,
            true,
        )?;
        let mut rec_ms = t_rec0.elapsed().as_secs_f64() * 1000.0;

        let t_lig0 = Instant::now();
        let lig_topo = load_ligand_from_sdf(&query_sdf_path)?;
        let lig_ms = t_lig0.elapsed().as_secs_f64() * 1000.0;

        let t_rec1 = Instant::now();
        let has_catalytic_metal = rec_topo.has_catalytic_metal_near(&pocket_center, 10.0);
        let effective_radius = if !has_catalytic_metal {
            let adaptive_cutoff =
                compute_adaptive_pocket_cutoff(&box_size, base_pocket_cutoff, Some(&lig_topo));
            if adaptive_cutoff > base_pocket_cutoff + 1e-4 {
                rec_topo = load_receptor_pocket_from_pdb(
                    &receptor_pdb_path,
                    &pocket_center,
                    adaptive_cutoff,
                    true,
                )?;
            }
            compute_adaptive_pocket_radius(raw_pocket_radius, Some(&lig_topo))
        } else {
            if lig_topo.num_atoms() >= 40 && base_pocket_cutoff < 12.05 {
                rec_topo = load_receptor_pocket_from_pdb(
                    &receptor_pdb_path,
                    &pocket_center,
                    12.05,
                    true,
                )?;
            }
            raw_pocket_radius.min(9.5)
        };
        rec_ms += t_rec1.elapsed().as_secs_f64() * 1000.0;

        let mut result = self.dock(&rec_topo, &lig_topo, pocket_center, effective_radius);
        result.stage_timings_ms.receptor_load_ms = rec_ms;
        result.stage_timings_ms.ligand_load_and_tree_ms += lig_ms;
        Ok((result, rec_topo, lig_topo))
    }
}

#[cfg(test)]
mod c1_late_union_tests {
    use super::*;
    use crate::native_s03_parity_and_validator::{
        FrozenS03PilotConfig, PrecomputedLigandSymmetryPlan,
        validate_and_rescore_serialized_native_trace_json,
    };

    #[test]
    fn test_c1_late_union_flag_defaults_and_toggle() {
        let eng_default = KITE3Engine::new(None, None, None, true, true, false);
        assert!(eng_default.enable_c1_late_union);
        let eng_disabled = eng_default.with_c1_late_union(false);
        assert!(!eng_disabled.enable_c1_late_union);

        let t2_default = crate::track2::engine::KITE3Engine::new(None, None, None, true, true, false);
        assert!(t2_default.enable_c1_late_union);
        let t2_disabled = t2_default.with_c1_late_union(false);
        assert!(!t2_disabled.enable_c1_late_union);
    }

    #[test]
    fn test_c1_late_union_vs_r8b_disabled_parity_and_pool_expansion() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(sample_dir.exists(), "Fixture ../fixtures/5SIS_JSM must exist");
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");

        let mut opt_cfg = OptimizerConfig::default();
        opt_cfg.num_walkers = 24;
        opt_cfg.adadelta_steps = 6;
        opt_cfg.bpmc_cycles = 1;
        opt_cfg.lbfgs_top_k = 12;
        opt_cfg.lbfgs_steps = 6;

        let mut s03_cfg = FrozenS03PilotConfig::default();
        s03_cfg.beta_score_units = 0.0;
        s03_cfg.tor_prior_alpha_score_units = -3.0;
        s03_cfg.eclipsed_rotor_beta_score_units = 6.0;
        s03_cfg.eclipsed_rotor_tau_unit = 1.0;

        let mut meta = NativeTraceJobMeta::default();
        meta.complex_id = "5SIS_JSM".to_string();
        meta.seed_id = 42;

        // 1. Run with C1 disabled (exact R8b behavior: intra-track top-10 cut active)
        let eng_r8b = KITE3Engine::new(None, Some(opt_cfg.clone()), None, true, true, false)
            .with_c1_late_union(false)
            .with_ensemble_mode(EnsembleMode::StrategyB)
            .with_selector_mode(
                SelectorMode::R8TorMinus3EclipsedBrakeTrace,
                s03_cfg,
                meta.clone(),
            );
        let (res_r8b, _, lig_topo) = eng_r8b
            .dock_from_files(&rec_path, &query_path, &box_path, 12.0)
            .expect("R8b-mode dock_from_files should succeed");
        let arch_r8b = res_r8b
            .pre_nms_trace_archive
            .as_ref()
            .expect("R8b-mode trace archive must be emitted");
        assert_eq!(res_r8b.stage_timings_ms.t2_clash_polish_candidate_count, 10);
        assert!(arch_r8b.pre_nms_candidates.len() <= 20);

        // Second run with C1 disabled must be bit-for-bit deterministic
        let eng_r8b_repeat = KITE3Engine::new(None, Some(opt_cfg.clone()), None, true, true, false)
            .with_c1_late_union(false)
            .with_ensemble_mode(EnsembleMode::StrategyB)
            .with_selector_mode(
                SelectorMode::R8TorMinus3EclipsedBrakeTrace,
                s03_cfg,
                meta.clone(),
            );
        let (res_r8b_2, _, _) = eng_r8b_repeat
            .dock_from_files(&rec_path, &query_path, &box_path, 12.0)
            .expect("Repeated R8b-mode dock_from_files should succeed");
        let arch_r8b_2 = res_r8b_2.pre_nms_trace_archive.as_ref().unwrap();
        assert_eq!(
            arch_r8b.pre_selector_union_pool_sha256,
            arch_r8b_2.pre_selector_union_pool_sha256
        );
        assert_eq!(arch_r8b.selected_top1_pose_id, arch_r8b_2.selected_top1_pose_id);

        // 2. Run with C1 enabled (late union: no intra-track top-10 cut)
        let eng_c1 = KITE3Engine::new(None, Some(opt_cfg), None, true, true, false)
            .with_c1_late_union(true)
            .with_ensemble_mode(EnsembleMode::StrategyB)
            .with_selector_mode(SelectorMode::R8TorMinus3EclipsedBrakeTrace, s03_cfg, meta);
        let (res_c1, _, _) = eng_c1
            .dock_from_files(&rec_path, &query_path, &box_path, 12.0)
            .expect("C1-mode dock_from_files should succeed");
        let arch_c1 = res_c1
            .pre_nms_trace_archive
            .as_ref()
            .expect("C1-mode trace archive must be emitted");

        assert!(
            res_c1.stage_timings_ms.t2_clash_polish_candidate_count > 10,
            "C1 must pass all Track-2 branch candidates (>10) to clash polish, got {}",
            res_c1.stage_timings_ms.t2_clash_polish_candidate_count
        );
        assert!(res_c1.stage_timings_ms.t2_clash_polish_ms >= 0.0);
        assert!(
            arch_c1.pre_nms_candidates.len() > arch_r8b.pre_nms_candidates.len(),
            "C1 late union pool ({}) must exceed early-truncated R8b union pool ({})",
            arch_c1.pre_nms_candidates.len(),
            arch_r8b.pre_nms_candidates.len()
        );
        assert_eq!(arch_c1.start_groups.len(), arch_r8b.start_groups.len());

        // Round-trip rescore validation on C1 archive must pass with 0 discrepancy
        let sym_plan = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&lig_topo, 4096, 4096)
            .expect("Symmetry plan should build");
        let json_str = serde_json::to_string(arch_c1).expect("Serialize C1 archive");
        let validated = validate_and_rescore_serialized_native_trace_json(&json_str, &sym_plan)
            .expect("C1 trace archive roundtrip validation must pass");
        assert_eq!(validated.selected_top1_pose_id, arch_c1.selected_top1_pose_id);
        assert_eq!(res_c1.poses.len(), 10);
    }
}
