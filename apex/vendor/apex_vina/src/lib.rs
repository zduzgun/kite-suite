//! `apex_vina`: Pure-Rust fresh-pose physical docking crate implementing QuickVina 2.1 (`Policy::Qvina2`)
//! and GNINA v1.3.3 (`Policy::Gnina` `smina` physical branch) search policies over shared receptor,
//! ligand, torsion-tree, and 3D affinity-grid preparation.
//!
//! Zero external crates (`std`-only), zero runtime binaries, zero Python, zero archived poses.

pub mod bfgs;
pub mod box_json;
pub mod grid;
pub mod prep;
pub mod search;
pub mod visited;
pub mod qvina;
pub mod qvina_pdbqt;
mod qvina_rng;
mod qvina_score;
mod qvina_sincos_dd;
mod qvina_tree;
#[allow(dead_code)]
mod mt19937;
pub mod xs;

use std::path::Path;

/// Physical search policy selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Policy {
    /// QuickVina 2.1 (`QVina_2.1`, `0d064d4760f231ca8acec22e3cea63daa25879de`) physical search policy.
    Qvina2,
    /// GNINA v1.3.3 (`v1.3.3`, `6fe1ce2bb9c35c8067de9f49bb9169857dfbad70`) physical search policy.
    Gnina,
}

impl Policy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Qvina2 => "qvina2",
            Self::Gnina => "gnina",
        }
    }
}

/// Freshly generated ligand pose in the exact original input SDF atom order.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    /// 3D atomic coordinates (`Å`) matching `0..N_sdf` of the input SDF V2000 record.
    pub coordinates: Vec<[f32; 3]>,
    /// Empirical AutoDock Vina / smina binding score (`kcal/mol`; more negative is stronger).
    pub native_score: f32,
}

/// Execution telemetry returned by [`search_with_diagnostics`] for standalone CLI & audit verification.
#[derive(Clone, Debug)]
pub struct SearchDiagnostics {
    pub policy: Policy,
    pub chains: usize,
    pub worker_threads: usize,
    pub ligand_sdf_atoms: usize,
    pub ligand_heavy_atoms: usize,
    pub active_torsions: usize,
    pub receptor_pocket_atoms: usize,
    pub mc_steps: u64,
    pub bfgs_calls: u64,
    pub bfgs_steps: u64,
    pub visited_skips: u64,
}

/// Runs fresh-pose physical docking from `receptor` (`.pdb`/`.pdbqt`), `ligand` (`.sdf` V2000),
/// and `box_json` under the selected [`Policy`].
pub fn search(
    receptor: &Path,
    ligand: &Path,
    box_json: &Path,
    policy: Policy,
    seed: u64,
    max_poses: usize,
) -> Result<Vec<Pose>, String> {
    let (poses, _) = search_with_diagnostics(receptor, ligand, box_json, policy, seed, max_poses)?;
    Ok(poses)
}

/// Runs [`search`] and returns internal execution telemetry alongside generated poses.
pub fn search_with_diagnostics(
    receptor: &Path,
    ligand: &Path,
    box_json: &Path,
    policy: Policy,
    seed: u64,
    max_poses: usize,
) -> Result<(Vec<Pose>, SearchDiagnostics), String> {
    let dbox = box_json::load_box_json(box_json)?;
    let lig = prep::load_ligand_sdf(ligand)?;
    let rec = prep::load_receptor_pocket(receptor, Some(&dbox))?;

    if max_poses == 0 {
        return Ok((
            Vec::new(),
            SearchDiagnostics {
                policy,
                chains: 0,
                worker_threads: 0,
                ligand_sdf_atoms: lig.num_sdf_atoms,
                ligand_heavy_atoms: lig.heavy_atoms.len(),
                active_torsions: lig.num_active_torsions,
                receptor_pocket_atoms: rec.len(),
                mc_steps: 0,
                bfgs_calls: 0,
                bfgs_steps: 0,
                visited_skips: 0,
            },
        ));
    }

    search::run_search_pipeline(&rec, &lig, &dbox, policy, seed, max_poses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::box_json::DockingBox;
    use crate::grid::{eval_conf_and_grad, eval_exact_pose, GridCache, PrecalcTables};
    use crate::prep::{
        dist_sq3, parse_receptor_str, parse_single_ligand_sdf, Conf, TreeScratch,
    };

    const SYNTH_REC_PDB: &str = "\
ATOM      1  CA  ALA A   1      18.200 142.000 148.000  1.00 10.00           C  
ATOM      2  C   ALA A   1      19.500 142.800 148.000  1.00 10.00           C  
ATOM      3  O   ALA A   1      20.550 142.200 148.200  1.00 10.00           O  
ATOM      4  CB  LEU A   2      26.800 140.500 146.500  1.00 10.00           C  
ATOM      5  CG  LEU A   2      27.600 141.800 146.200  1.00 10.00           C  
ATOM      6  NZ  LYS A   3      25.500 145.600 145.000  1.00 10.00           N1+
ATOM      7  OD1 ASP A   4      22.200 139.200 146.800  1.00 10.00           O  
ATOM      8  OD2 ASP A   4      22.900 139.800 145.000  1.00 10.00           O1-
END
";

    const TAURINE_BLIND_SDF: &str = "\
taurine_blind
  RDKit          3D

  7  6  0  0  0  0  0  0  0  0999 V2000
    2.8792   -0.3872    0.4126 N   0  0  0  0  0  0  0  0  0  0  0  0
    1.3976   -0.5567    0.5409 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6974    0.4157   -0.3708 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.0299    0.1679   -0.1747 S   0  0  0  0  0  6  0  0  0  0  0  0
   -1.1954    0.4424    1.2479 O   0  0  0  0  0  0  0  0  0  0  0  0
   -1.5880    1.1493   -1.0919 O   0  0  0  0  0  0  0  0  0  0  0  0
   -1.1610   -1.2314   -0.5640 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
  3  4  1  0
  4  5  2  0
  4  6  2  0
  4  7  1  0
M  CHG  2   1   1   7  -1
M  END
$$$$
";

    #[test]
    fn analytical_tree_gradients_match_central_finite_differences() {
        let dbox = DockingBox {
            center: [23.7, 142.5, 147.0],
            size: [22.0, 22.0, 22.0],
        };
        let rec = parse_receptor_str(SYNTH_REC_PDB, false, Some(&dbox)).unwrap();
        let lig = parse_single_ligand_sdf(TAURINE_BLIND_SDF).unwrap();
        assert_eq!(lig.num_active_torsions, 2);
        assert_eq!(lig.intra_pairs.len(), 3); // N1..O5, N1..O6, N1..O7 (1-5 pairs only!)

        let precalc = PrecalcTables::new();
        let grid = GridCache::build(&dbox, &rec, &lig, &precalc, 1);

        // Place at a smooth interior grid cell point to test exact analytical derivatives:
        let conf = Conf {
            position: [23.51, 142.31, 146.89],
            orientation: [0.9238795, 0.2209424, -0.1802399, 0.2523359],
            torsions: vec![0.42, -0.87],
        };
        let d = conf.dim();
        let mut scratch = TreeScratch::new(&lig);
        let mut grad = vec![0.0; d];
        let _e0 = eval_conf_and_grad(&lig, &grid, &dbox, &conf, &mut scratch, &mut grad);

        let eps = 1e-6;
        let mut grad_tmp = vec![0.0; d];
        for k in 0..d {
            let mut step_p = vec![0.0; d];
            let mut step_m = vec![0.0; d];
            step_p[k] = eps;
            step_m[k] = -eps;
            let mut cp = conf.clone();
            let mut cm = conf.clone();
            cp.apply_step(&step_p);
            cm.apply_step(&step_m);
            let ep = eval_conf_and_grad(&lig, &grid, &dbox, &cp, &mut scratch, &mut grad_tmp);
            let em = eval_conf_and_grad(&lig, &grid, &dbox, &cm, &mut scratch, &mut grad_tmp);
            let fd = (ep - em) / (2.0 * eps);
            let err = (grad[k] - fd).abs();
            assert!(
                err < 1e-4,
                "dim {k}: analytical={} vs finite_diff={} (err={err})",
                grad[k],
                fd
            );
        }
    }

    #[test]
    fn both_policies_preserve_covalent_geometry_and_original_sdf_order_and_determinism() {
        let dbox = DockingBox {
            center: [23.7, 142.5, 147.0],
            size: [22.0, 22.0, 22.0],
        };
        let rec = parse_receptor_str(SYNTH_REC_PDB, false, Some(&dbox)).unwrap();
        let lig = parse_single_ligand_sdf(TAURINE_BLIND_SDF).unwrap();
        let ref_bonds = [(0usize, 1usize), (1, 2), (2, 3), (3, 4), (3, 5), (3, 6)];
        let ref_lengths: Vec<f64> = ref_bonds
            .iter()
            .map(|&(u, v)| dist_sq3(lig.heavy_atoms[u].ref_xyz, lig.heavy_atoms[v].ref_xyz).sqrt())
            .collect();

        for policy in [Policy::Qvina2, Policy::Gnina] {
            let (poses1, diag1) =
                search::run_search_pipeline(&rec, &lig, &dbox, policy, 42, 5).unwrap();
            let (poses2, _) =
                search::run_search_pipeline(&rec, &lig, &dbox, policy, 42, 5).unwrap();
            assert!(!poses1.is_empty());
            assert_eq!(poses1, poses2, "must be deterministic for fixed seed");

            if policy == Policy::Qvina2 {
                assert!(diag1.visited_skips > 0, "Qvina2 Visited filter must engage");
            } else {
                assert_eq!(diag1.visited_skips, 0);
            }

            // Sorted ascending by `native_score` and bond lengths preserved in original SDF order:
            for w in poses1.windows(2) {
                assert!(w[0].native_score <= w[1].native_score);
            }
            for pose in &poses1 {
                assert_eq!(pose.coordinates.len(), 7);
                for (&(u, v), &len_ref) in ref_bonds.iter().zip(&ref_lengths) {
                    let a = [
                        pose.coordinates[u][0] as f64,
                        pose.coordinates[u][1] as f64,
                        pose.coordinates[u][2] as f64,
                    ];
                    let b = [
                        pose.coordinates[v][0] as f64,
                        pose.coordinates[v][1] as f64,
                        pose.coordinates[v][2] as f64,
                    ];
                    let d = dist_sq3(a, b).sqrt();
                    assert!(
                        (d - len_ref).abs() < 1e-3,
                        "bond ({u},{v}) length drifted: {d} vs {len_ref}"
                    );
                }
            }

            // Confirm exact score consistency on top pose:
            let top_heavy: Vec<[f64; 3]> = poses1[0]
                .coordinates
                .iter()
                .map(|&c| [c[0] as f64, c[1] as f64, c[2] as f64])
                .collect();
            let exact = eval_exact_pose(&lig, &rec, &top_heavy);
            assert!((exact.affinity_kcal_mol as f32 - poses1[0].native_score).abs() < 1e-3);
        }
    }
}
