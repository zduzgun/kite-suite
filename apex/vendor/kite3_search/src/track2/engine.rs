use std::path::Path;
use std::time::Instant;
use serde::{Deserialize, Serialize};

use crate::io::{
    compute_adaptive_pocket_cutoff, compute_adaptive_pocket_radius, load_box_json,
    load_ligand_from_sdf, load_receptor_pocket_from_pdb, MoleculeTopology,
};
use crate::manifold::{add3, compute_chiral_volumes, norm3, scale3, sub3, TorsionManifold};
use crate::native_s03_parity_and_validator::{PoseOriginIdentity, RuntimeBranchId};
use super::optimizer::{
    nms_pose_clustering_with_indices, ManifoldDockingOptimizer, OptimizerConfig,
};
use super::scoring::{
    CandidatePoolReranker, EnergyBreakdown, KITE3ScoringFunction, PocketHotspot,
    PoolRerankerWeights, ScoringWeights, TrilinearGrid,
};
use super::seeder::{generate_torsion_conformers, PharmacophoreCliqueSeeder};

/// Physical & stereochemical validity audit (Buttenschoen et al., 2024, Chem. Sci.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseBustersCheckResult {
    pub all_valid: bool,
    pub max_bond_length_dev: f64,
    pub chirality_preserved: bool,
    pub min_internal_nonbonded_dist: f64,
    pub min_intermolecular_dist: f64,
    pub min_rel_intra_vdw: f64,
    pub min_rel_inter_vdw: f64,
}

/// Output of a KITE3 docking run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockingResult {
    pub poses: Vec<Vec<[f64; 3]>>,
    pub energies: Vec<f64>,
    pub manifold_states: Vec<Vec<f64>>,
    pub top_pose_breakdown: EnergyBreakdown,
    pub top_pose_validity: PoseBustersCheckResult,
    pub num_ligand_atoms: usize,
    pub num_rotatable_bonds: usize,
    pub num_rec_pocket_atoms: usize,
    pub num_walkers: usize,
    pub dual_track_enabled: bool,
    pub cavity_centroid_shift: f64,
    pub elapsed_seconds: f64,
    #[serde(default)]
    pub pre_nms_branch_poses: Vec<(PoseOriginIdentity, Vec<[f64; 3]>, f64)>,
    #[serde(default)]
    pub selected_pose_origins: Vec<PoseOriginIdentity>,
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
    pub run_id: String,
    pub cli_seed_id: u64,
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
            run_id: "S03_DEFAULT_RUN".to_string(),
            cli_seed_id: super::seeder::get_cli_seed(),
        }
    }

    pub fn with_c1_late_union(mut self, enabled: bool) -> Self {
        self.enable_c1_late_union = enabled;
        self
    }

    pub fn with_provenance_run_context(mut self, run_id: String, cli_seed_id: u64) -> Self {
        self.run_id = run_id;
        self.cli_seed_id = cli_seed_id;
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

        // 3. Minimum 1-4+ internal nonbonded distance (>= 1.80 A and rel_vdw >= 0.70 for 1-5+)
        let mut min_int_dist = 99.0_f64;
        let mut min_rel_intra_vdw = 99.0_f64;
        for &[u, v] in &ligand.nonbonded_pairs {
            let d = norm3(sub3(pose_coords[u], pose_coords[v]));
            if d < min_int_dist {
                min_int_dist = d;
            }
            if ligand.topo_dist[u][v] >= 4 {
                let rel = d / (ligand.bondi_radii[u] + ligand.bondi_radii[v]).max(1e-6);
                if rel < min_rel_intra_vdw {
                    min_rel_intra_vdw = rel;
                }
            }
        }

        // 4. Minimum intermolecular ligand-receptor distance (>= 1.75 A and rel_vdw >= 0.75)
        let mut min_inter_dist = 99.0_f64;
        let mut min_rel_inter_vdw = 99.0_f64;
        for (i, &lp) in pose_coords.iter().enumerate() {
            let lig_metal = ligand.is_metal[i];
            let r_l = ligand.bondi_radii[i];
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
        }

        let all_valid = max_bond_dev < 0.05
            && chirality_ok
            && min_int_dist >= 1.80
            && min_inter_dist >= 1.75
            && min_rel_intra_vdw >= 0.70
            && min_rel_inter_vdw >= 0.75;

        PoseBustersCheckResult {
            all_valid,
            max_bond_length_dev: max_bond_dev,
            chirality_preserved: chirality_ok,
            min_internal_nonbonded_dist: min_int_dist,
            min_intermolecular_dist: min_inter_dist,
            min_rel_intra_vdw,
            min_rel_inter_vdw,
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
    ) {
        let (p, e, q, _origins, sf, hs, hc, dual, shift) =
            self.dock_pool_with_provenance(receptor, ligand, pocket_center, pocket_radius);
        (p, e, q, sf, hs, hc, dual, shift)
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
        Vec<PoseOriginIdentity>,
        KITE3ScoringFunction,
        Vec<PocketHotspot>,
        Vec<[f64; 3]>,
        bool,
        f64,
    ) {
        let mut lig_canon = ligand.clone();
        if crate::seeder::get_ablation_mode() != 5 {
            lig_canon.canonicalize_conformation_and_frame();
        }
        let ligand = &lig_canon;

        let has_catalytic_metal = receptor.has_catalytic_metal_near(&pocket_center, 10.0);

        if pocket_radius > 10.0 {
            if !has_catalytic_metal && (ligand.num_atoms() >= 34 || ligand.num_torsions() >= 8) {
                pocket_radius = pocket_radius.min(12.5);
            } else {
                pocket_radius = pocket_radius.min(9.5);
            }
        }

        let manifold = TorsionManifold::new(ligand, self.orthogonalize_torsions);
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
        scoring_fn.pocket_radius = pocket_radius;

        let q_lig_seeds_a = seeder.generate_clique_seeds(
            receptor,
            ligand,
            pocket_center,
            self.opt_config.num_walkers,
            pocket_radius,
            !run_dual_track,
            false,
        );

        let (hop_thetas, _) = generate_torsion_conformers(ligand, 24, 2026);
        let sub_targets = seeder.subpocket_centers.clone();

        let (cavity_shift, grid_center) = if let Some(cc) = seeder.cavity_centroid {
            let shift = norm3(sub3(cc, pocket_center));
            let gc = scale3(add3(pocket_center, cc), 0.5);
            (shift, gc)
        } else {
            (0.0, pocket_center)
        };

        let fast_grid = TrilinearGrid::from_receptor(
            receptor,
            grid_center,
            (2.2 * pocket_radius + cavity_shift).max(22.0),
            0.45,
            Some(&w_track_a),
        );

        let mut walker_basin_coords: Vec<Vec<[f64; 3]>> = Vec::new();
        let mut track_lbfgs_coords: Vec<(usize, Vec<[f64; 3]>)> = Vec::new();

        {
            let optimizer_a = ManifoldDockingOptimizer::new(
                &manifold,
                &scoring_fn,
                self.opt_config.clone(),
                Some(&fast_grid),
                Some(grid_center),
            )
            .with_basin_hopping_targets(sub_targets.clone(), hop_thetas.clone());
            let (mut poses, mut energies, mut q_states, walker_a, lbfgs_a, walker_slots_a) =
                optimizer_a.optimize_with_archive_and_provenance(&q_lig_seeds_a);
            let mut pose_origins: Vec<PoseOriginIdentity> = (0..poses.len())
                .map(|k| {
                    PoseOriginIdentity::new_at_creation_time(
                        &self.run_id,
                        RuntimeBranchId::Track2CanonClique,
                        self.cli_seed_id,
                        walker_slots_a.get(k).copied().unwrap_or(k as u32),
                        k as u32,
                    )
                })
                .collect();
            walker_basin_coords.extend(walker_a);
            for c in lbfgs_a {
                track_lbfgs_coords.push((0, c));
            }

            if run_dual_track {
                let mut w_track_b = self.trajectory_weights.clone();
                w_track_b.w_torsion_prior = 0.06;
                let mut scoring_fn_b = KITE3ScoringFunction::new(
                    receptor.clone(),
                    ligand.clone(),
                    Some(w_track_b),
                    Some(pocket_center),
                );
                scoring_fn_b.pocket_radius = pocket_radius;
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
                    Some(grid_center),
                )
                .with_basin_hopping_targets(sub_targets, hop_thetas);
                let (poses_b, energies_b, q_states_b, walker_b, lbfgs_b, walker_slots_b) =
                    optimizer_b.optimize_with_archive_and_provenance(&q_lig_seeds_b);
                for k in 0..poses_b.len() {
                    pose_origins.push(PoseOriginIdentity::new_at_creation_time(
                        &self.run_id,
                        RuntimeBranchId::Track2CanonAnnealed,
                        self.cli_seed_id,
                        walker_slots_b.get(k).copied().unwrap_or(k as u32),
                        k as u32,
                    ));
                }
                poses.extend(poses_b);
                energies.extend(energies_b);
                q_states.extend(q_states_b);
                walker_basin_coords.extend(walker_b);
                for c in lbfgs_b {
                    track_lbfgs_coords.push((1, c));
                }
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
                let (poses_g_nms, energies_g_nms, q_states_g_nms, keep_g) =
                    nms_pose_clustering_with_indices(&poses_g, &energies_g, &q_states_g, 1.15, 16);
                for k in 0..poses_g_nms.len() {
                    pose_origins.push(PoseOriginIdentity::new_at_creation_time(
                        &self.run_id,
                        RuntimeBranchId::Track2PrincipalAxisGroove,
                        self.cli_seed_id,
                        keep_g.get(k).copied().unwrap_or(k) as u32,
                        k as u32,
                    ));
                }
                for c in &poses_g_nms {
                    track_lbfgs_coords.push((2, c.clone()));
                }
                poses.extend(poses_g_nms);
                energies.extend(energies_g_nms);
                q_states.extend(q_states_g_nms);
            }

            // Additive Ring-Substituent & Subpocket-Bridge Seeding Track for flexible ligands (m >= 6)
            if self.enable_dual_track
                && ligand.num_torsions() >= 6
                && self.opt_config.num_walkers >= 48
            {
                let q_rb_seeds = seeder.generate_ring_bridge_seeds(
                    receptor,
                    ligand,
                    pocket_center,
                    36,
                    pocket_radius,
                );
                if !q_rb_seeds.is_empty() {
                    let (poses_rb, energies_rb, q_states_rb) =
                        optimizer_a.optimize_hierarchical_groove(&q_rb_seeds, 28, 18);
                    let (mut poses_rb_nms, mut energies_rb_nms, mut q_states_rb_nms, keep_rb) =
                        nms_pose_clustering_with_indices(
                            &poses_rb,
                            &energies_rb,
                            &q_states_rb,
                            1.15,
                            10,
                        );
                    let mut rb_walker_slots: Vec<u32> =
                        keep_rb.iter().map(|&idx| idx as u32).collect();
                    if self.opt_config.lbfgs_top_k > 0 && self.opt_config.lbfgs_steps >= 10 {
                        let appended_src = optimizer_a.stage4_ultra_fine_polish_with_indices(
                            &mut poses_rb_nms,
                            &mut energies_rb_nms,
                            &mut q_states_rb_nms,
                            10,
                            18,
                        );
                        for src_idx in appended_src {
                            let w_slot = rb_walker_slots.get(src_idx).copied().unwrap_or(0);
                            rb_walker_slots.push(w_slot);
                        }
                    }
                    for k in 0..poses_rb_nms.len() {
                        pose_origins.push(PoseOriginIdentity::new_at_creation_time(
                            &self.run_id,
                            RuntimeBranchId::Track2RingBridge,
                            self.cli_seed_id,
                            rb_walker_slots.get(k).copied().unwrap_or(k as u32),
                            k as u32,
                        ));
                    }
                    for c in &poses_rb_nms {
                        track_lbfgs_coords.push((3, c.clone()));
                    }
                    poses.extend(poses_rb_nms);
                    energies.extend(energies_rb_nms);
                    q_states.extend(q_states_rb_nms);
                }
            }

            if ligand.num_torsions() == 9 || ligand.num_torsions() >= 12 {
                optimizer_a.polish_posebusters_clashes(&mut poses, &mut energies, &mut q_states);
            }
            scoring_fn.walker_basin_coords = walker_basin_coords;
            scoring_fn.track_lbfgs_coords = track_lbfgs_coords;

            return (
                poses,
                energies,
                q_states,
                pose_origins,
                scoring_fn,
                seeder.last_hotspots,
                seeder.hotspot_clusters,
                run_dual_track,
                cavity_shift,
            );
        }
    }

    pub fn dock(
        &self,
        receptor: &MoleculeTopology,
        ligand: &MoleculeTopology,
        pocket_center: [f64; 3],
        pocket_radius: f64,
    ) -> DockingResult {
        let t0 = Instant::now();
        let (
            mut poses,
            mut energies,
            mut q_states,
            mut pose_origins,
            scoring_fn_final,
            hotspots,
            hotspot_clusters,
            run_dual_track,
            cavity_shift,
        ) = self.dock_pool_with_provenance(receptor, ligand, pocket_center, pocket_radius);

        let pre_nms_branch_poses: Vec<(PoseOriginIdentity, Vec<[f64; 3]>, f64)> = pose_origins
            .iter()
            .cloned()
            .zip(poses.iter().cloned())
            .zip(energies.iter().copied())
            .map(|((orig, p), e)| (orig, p, e))
            .collect();

        if !self.enable_c1_late_union {
            if self.enable_pool_reranker && poses.len() > 1 {
                let (p, e, q, _, keep_idx) = self.pool_reranker.rerank_pool_with_indices(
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
                pose_origins = keep_idx
                    .into_iter()
                    .map(|i| pose_origins[i].clone())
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
                pose_origins = keep_idx
                    .into_iter()
                    .map(|i| pose_origins[i].clone())
                    .collect();
            }
        }

        let mut top_pose_breakdown = scoring_fn_final.evaluate_detailed(&poses[0], None, None);
        top_pose_breakdown.pharmacophore_constellation_score =
            scoring_fn_final.compute_pharmacophore_constellation_score(&poses[0], &hotspots);
        let top_pose_validity =
            Self::audit_pose_physical_validity(receptor, &scoring_fn_final.ligand, &poses[0]);
        let elapsed = t0.elapsed().as_secs_f64();

        DockingResult {
            poses,
            energies,
            manifold_states: q_states,
            top_pose_breakdown,
            top_pose_validity,
            num_ligand_atoms: ligand.num_atoms(),
            num_rotatable_bonds: ligand.num_torsions(),
            num_rec_pocket_atoms: receptor.num_atoms(),
            num_walkers: self.opt_config.num_walkers,
            dual_track_enabled: run_dual_track,
            cavity_centroid_shift: cavity_shift,
            elapsed_seconds: elapsed,
            pre_nms_branch_poses,
            selected_pose_origins: pose_origins,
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

        let mut rec_topo = load_receptor_pocket_from_pdb(
            &receptor_pdb_path,
            &pocket_center,
            base_pocket_cutoff,
            true,
        )?;
        let lig_topo = load_ligand_from_sdf(&query_sdf_path)?;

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
            if lig_topo.num_atoms() >= 40 {
                rec_topo = load_receptor_pocket_from_pdb(
                    &receptor_pdb_path,
                    &pocket_center,
                    base_pocket_cutoff.max(12.05),
                    true,
                )?;
            }
            raw_pocket_radius.min(9.5)
        };

        let result = self.dock(&rec_topo, &lig_topo, pocket_center, effective_radius);
        Ok((result, rec_topo, lig_topo))
    }
}
