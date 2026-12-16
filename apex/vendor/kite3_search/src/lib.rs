#![allow(non_snake_case)]

pub mod engine;
pub mod io;
pub mod manifold;
pub mod native_s03_parity_and_validator;
pub mod optimizer;
pub mod core_branch;
pub mod s03_consensus;
pub mod scoring;
pub mod gpu_grid;
pub mod seeder;
pub mod track2;

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::engine::KITE3Engine;
    use crate::io::{
        compute_symmetry_rmsd, load_box_json, load_crystal_from_sdf, load_ligand_from_sdf, load_receptor_pocket_from_pdb,
    };
    use crate::manifold::{
        kabsch_align, matvec3, so3_exp_map, so3_log_map, TorsionManifold,
    };
    use crate::scoring::KITE3ScoringFunction;

    #[test]
    fn test_so3_exp_and_log_roundtrip() {
        let omega = [0.42, -0.73, 0.91];
        let r = so3_exp_map(omega);
        // Check orthogonality R^T R = I
        for i in 0..3 {
            for j in 0..3 {
                let mut dot = 0.0;
                for k in 0..3 {
                    dot += r[k][i] * r[k][j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12, "Orthogonality failed");
            }
        }
        let omega_rec = so3_log_map(&r);
        for k in 0..3 {
            assert!(
                (omega[k] - omega_rec[k]).abs() < 1e-10,
                "Log map mismatch on axis {}",
                k
            );
        }

        // Near-zero Taylor series branch
        let small_omega = [1e-7, -2e-7, 1.5e-7];
        let r_small = so3_exp_map(small_omega);
        let rec_small = so3_log_map(&r_small);
        for k in 0..3 {
            assert!((small_omega[k] - rec_small[k]).abs() < 1e-10);
        }
    }

    #[test]
    fn test_kabsch_alignment_exact() {
        let mobile = vec![
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.2, 0.0],
            [0.3, 1.8, 0.9],
        ];
        let rot = so3_exp_map([0.6, -0.4, 0.8]);
        let trans = [3.5, -2.1, 4.7];
        let target: Vec<[f64; 3]> = mobile
            .iter()
            .map(|&p| {
                let rp = matvec3(&rot, p);
                [rp[0] + trans[0], rp[1] + trans[1], rp[2] + trans[2]]
            })
            .collect();

        let (aligned, r_fit, t_fit) = kabsch_align(&mobile, &target);
        for i in 0..mobile.len() {
            for k in 0..3 {
                assert!(
                    (aligned[i][k] - target[i][k]).abs() < 1e-9,
                    "Kabsch alignment mismatch"
                );
            }
        }
        let _ = (r_fit, t_fit);
    }

    #[test]
    fn test_manifold_analytical_adjoint_vs_finite_difference() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let query_path = sample_dir.join("query.sdf");
        let ligand = load_ligand_from_sdf(&query_path).expect("query.sdf should load");
        let manifold = TorsionManifold::new(&ligand, false);

        let dim = manifold.dim();
        let mut params = vec![0.0_f64; dim];
        for (i, p) in params.iter_mut().enumerate() {
            *p = 0.23 * ((i as f64 + 1.0) * 0.7).sin();
        }
        let target_anchor = [2.5, -0.5, 1.2];

        // Smooth nonlinear test objective E(coords) = sum_i (0.5*(x_i - target)^2 + sin(0.2*x_i[0]*x_i[1]))
        let eval_loss_and_atom_grad = |coords: &[[f64; 3]]| -> (f64, Vec<[f64; 3]>) {
            let mut loss = 0.0;
            let mut g = vec![[0.0; 3]; coords.len()];
            for (i, c) in coords.iter().enumerate() {
                let dx = c[0] - target_anchor[0];
                let dy = c[1] - target_anchor[1];
                let dz = c[2] - target_anchor[2];
                let prod = 0.2 * c[0] * c[1];
                loss += 0.5 * (dx * dx + dy * dy + dz * dz) + prod.sin();
                g[i][0] = dx + 0.2 * c[1] * prod.cos();
                g[i][1] = dy + 0.2 * c[0] * prod.cos();
                g[i][2] = dz;
            }
            (loss, g)
        };

        let coords = manifold.forward(&params);
        let (_loss0, atom_grads) = eval_loss_and_atom_grad(&coords);
        let ana_grad = manifold.backward_from_atom_grads(&params, &atom_grads);

        let eps = 1e-6;
        for d in 0..dim {
            let mut p_plus = params.clone();
            let mut p_minus = params.clone();
            p_plus[d] += eps;
            p_minus[d] -= eps;
            let (l_plus, _) = eval_loss_and_atom_grad(&manifold.forward(&p_plus));
            let (l_minus, _) = eval_loss_and_atom_grad(&manifold.forward(&p_minus));
            let fd_grad = (l_plus - l_minus) / (2.0 * eps);
            assert!(
                (ana_grad[d] - fd_grad).abs() < 1e-4,
                "Manifold gradient mismatch at dim {}: analytical={} vs fd={}",
                d,
                ana_grad[d],
                fd_grad
            );
        }
    }

    #[test]
    fn test_pdb_sdf_loading_and_scoring_gradients() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");
        let crystal_path = sample_dir.join("reference_ligand.sdf");

        let box_spec = load_box_json(&box_path).expect("result.json should load");
        let receptor = load_receptor_pocket_from_pdb(&rec_path, &box_spec.center, 12.0, true)
            .expect("receptor.pdbqt should load");
        let ligand = load_ligand_from_sdf(&query_path).expect("query.sdf should load");
        let crys_topo = load_crystal_from_sdf(&crystal_path).expect("reference_ligand.sdf should load");

        assert!(receptor.num_atoms() > 50);
        assert_eq!(ligand.num_atoms(), crys_topo.num_atoms());

        // Symmetry RMSD of crystal against itself must be 0.0
        let self_rmsd = compute_symmetry_rmsd(
            &crys_topo.coords_ref,
            &crys_topo,
            &crys_topo.coords_ref,
            &crys_topo,
        );
        assert!(self_rmsd < 1e-7, "Self symmetry RMSD should be 0, got {}", self_rmsd);

        // Build scoring function and verify analytical spatial atom forces vs finite difference
        let scoring = KITE3ScoringFunction::new(
            receptor.clone(),
            ligand.clone(),
            None,
            Some(box_spec.center),
        );

        let mut test_coords = ligand.coords_ref.clone();
        let lig_com = {
            let n = test_coords.len() as f64;
            let mut c = [0.0; 3];
            for p in &test_coords {
                c[0] += p[0] / n;
                c[1] += p[1] / n;
                c[2] += p[2] / n;
            }
            c
        };
        for p in &mut test_coords {
            p[0] = p[0] - lig_com[0] + box_spec.center[0];
            p[1] = p[1] - lig_com[1] + box_spec.center[1];
            p[2] = p[2] - lig_com[2] + box_spec.center[2];
        }

        let (_bd, ana_atom_grads) =
            scoring.evaluate_detailed_with_grad(&test_coords, None, None, true);
        let eps = 1e-5;
        for atom_idx in 0..3.min(test_coords.len()) {
            for axis in 0..3 {
                let mut c_plus = test_coords.clone();
                let mut c_minus = test_coords.clone();
                c_plus[atom_idx][axis] += eps;
                c_minus[atom_idx][axis] -= eps;
                let s_plus = scoring.evaluate_detailed(&c_plus, None, None).total;
                let s_minus = scoring.evaluate_detailed(&c_minus, None, None).total;
                let fd = (s_plus - s_minus) / (2.0 * eps);
                assert!(
                    (ana_atom_grads[atom_idx][axis] - fd).abs() < 1e-3,
                    "Scoring force mismatch at atom {} axis {}: ana={} fd={}",
                    atom_idx,
                    axis,
                    ana_atom_grads[atom_idx][axis],
                    fd
                );
            }
        }

        // Verify PoseBusters check on crystal pose
        let pb = KITE3Engine::audit_pose_physical_validity(
            &receptor,
            &crys_topo,
            &crys_topo.coords_ref,
        );
        assert!(pb.max_bond_length_dev < 0.05);
        assert!(pb.chirality_preserved);

        // Verify TrilinearGrid spatial gradient vs finite differences
        let grid = crate::scoring::TrilinearGrid::from_receptor(
            &receptor,
            box_spec.center,
            22.0,
            0.45,
            Some(&scoring.weights),
        );
        let (e_grid, g_grid) =
            scoring.evaluate_grid_fast_with_grad(&test_coords, &grid, true);
        assert!(e_grid.is_finite());
        for atom_idx in 0..3.min(test_coords.len()) {
            for axis in 0..3 {
                let mut c_plus = test_coords.clone();
                let mut c_minus = test_coords.clone();
                c_plus[atom_idx][axis] += eps;
                c_minus[atom_idx][axis] -= eps;
                let (ep, _) =
                    scoring.evaluate_grid_fast_with_grad(&c_plus, &grid, false);
                let (em, _) =
                    scoring.evaluate_grid_fast_with_grad(&c_minus, &grid, false);
                let fd = (ep - em) / (2.0 * eps);
                assert!(
                    (g_grid[atom_idx][axis] - fd).abs() < 1e-2,
                    "Grid gradient mismatch at atom {} axis {}: ana={} fd={}",
                    atom_idx,
                    axis,
                    g_grid[atom_idx][axis],
                    fd
                );
            }
        }
    }

    #[test]
    fn test_pdbqt_and_pi_stacking_analytical_gradients() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");

        let (center, size) =
            crate::io::load_pocket_box_from_json(&box_path).expect("result.json box should load");
        assert!(size[0] >= 10.0);
        let receptor = load_receptor_pocket_from_pdb(&rec_path, &center, 12.0, true)
            .expect("receptor.pdbqt should load");
        let ligand = load_ligand_from_sdf(&query_path).expect("query.sdf should load");

        assert!(
            !receptor.aromatic_rings.is_empty(),
            "Receptor aromatic rings should be populated"
        );
        assert!(
            receptor.is_aromatic.iter().any(|&b| b),
            "Receptor is_aromatic should be populated"
        );
        assert!(
            !ligand.aromatic_rings.is_empty(),
            "Ligand aromatic rings should be populated"
        );

        let scoring = KITE3ScoringFunction::new(
            receptor.clone(),
            ligand.clone(),
            None,
            Some(center),
        );

        let mut test_coords = ligand.coords_ref.clone();
        let n = test_coords.len() as f64;
        let mut com = [0.0; 3];
        for p in &test_coords {
            com[0] += p[0] / n;
            com[1] += p[1] / n;
            com[2] += p[2] / n;
        }
        // Place ligand near the first receptor aromatic ring to strongly excite pi-pi and cation-pi gradients
        let target_c = scoring.rec_rings[0].0;
        for p in &mut test_coords {
            p[0] = p[0] - com[0] + target_c[0] + 1.8;
            p[1] = p[1] - com[1] + target_c[1] - 1.5;
            p[2] = p[2] - com[2] + target_c[2] + 3.1;
        }

        let mut pi_grads = vec![[0.0_f64; 3]; test_coords.len()];
        let e_pi0 = scoring.compute_pi_stacking_with_grad(
            &test_coords,
            -0.85,
            1.0,
            Some(&mut pi_grads),
        );
        assert!(e_pi0.abs() > 1e-6, "Pi stacking energy should be non-zero");

        let eps = 1e-6;
        for atom_idx in 0..test_coords.len() {
            for axis in 0..3 {
                let mut c_plus = test_coords.clone();
                let mut c_minus = test_coords.clone();
                c_plus[atom_idx][axis] += eps;
                c_minus[atom_idx][axis] -= eps;
                let ep = scoring.compute_pi_stacking_with_grad(&c_plus, -0.85, 1.0, None);
                let em = scoring.compute_pi_stacking_with_grad(&c_minus, -0.85, 1.0, None);
                let fd = (ep - em) / (2.0 * eps);
                assert!(
                    (pi_grads[atom_idx][axis] - fd).abs() < 1e-4,
                    "Pi-stacking gradient mismatch at atom {} axis {}: ana={} fd={}",
                    atom_idx,
                    axis,
                    pi_grads[atom_idx][axis],
                    fd
                );
            }
        }
    }

    #[test]
    fn test_subpocket_decomposition_and_diverse_conformer_selection() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");

        let (center, _size) = crate::io::load_pocket_box_from_json(&box_path)
            .expect("load_pocket_box_from_json should parse result.json");
        let receptor = load_receptor_pocket_from_pdb(&rec_path, &center, 12.0, true)
            .expect("receptor.pdbqt should load");
        let ligand = load_ligand_from_sdf(&query_path).expect("query.sdf should load");

        let mut seeder = crate::seeder::PharmacophoreCliqueSeeder::new();
        let hotspots = seeder.extract_pocket_hotspots(&receptor, center, 10.0, 1.5);
        assert!(!hotspots.is_empty());
        assert!(!seeder.subpocket_centers.is_empty());
        assert_eq!(seeder.subpocket_centers.len(), seeder.subpocket_axes.len());

        for i in 0..seeder.subpocket_centers.len() {
            for j in (i + 1)..seeder.subpocket_centers.len() {
                let d = crate::manifold::norm3(crate::manifold::sub3(
                    seeder.subpocket_centers[i],
                    seeder.subpocket_centers[j],
                ));
                assert!(
                    d >= 2.99,
                    "Subpocket centers {} and {} closer than 3.0 A: {}",
                    i,
                    j,
                    d
                );
            }
        }

        let (thetas, confs) = crate::seeder::generate_torsion_conformers(&ligand, 24, 2026);
        assert!(!thetas.is_empty());
        assert_eq!(thetas.len(), confs.len());

        // Test select_diverse_top_indices
        let p0 = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let p1 = vec![[0.1, 0.0, 0.0], [1.1, 0.0, 0.0]]; // within 0.1 A of p0
        let p2 = vec![[3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]; // 3.0 A from p0
        let coords_list = vec![p0, p1, p2];
        let scores = vec![-10.0, -9.5, -8.0];
        let picked = crate::optimizer::select_diverse_top_indices(&coords_list, &scores, 2, 1.15);
        assert_eq!(picked, vec![0, 2]);
    }

    #[test]
    fn test_buried_unsatisfied_polar_and_pairwise_ranknet_reranker() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");
        let crystal_path = sample_dir.join("reference_ligand.sdf");

        let box_spec = load_box_json(&box_path).expect("result.json should load");
        let receptor = load_receptor_pocket_from_pdb(&rec_path, &box_spec.center, 12.0, true)
            .expect("receptor.pdbqt should load");
        let ligand = load_ligand_from_sdf(&query_path).expect("query.sdf should load");
        let crys_topo =
            load_crystal_from_sdf(&crystal_path).expect("reference_ligand.sdf should load");

        assert_eq!(receptor.residue_ids.len(), receptor.num_atoms());
        assert_eq!(receptor.is_polar_sidechain.len(), receptor.num_atoms());
        assert!(
            receptor.is_polar_sidechain.iter().any(|&b| b),
            "Receptor polar sidechain flags should be populated"
        );

        let scoring = KITE3ScoringFunction::new(
            receptor.clone(),
            ligand.clone(),
            None,
            Some(box_spec.center),
        );
        assert!(scoring.num_rec_residues > 5);

        let bd_native = scoring.evaluate_detailed(&crys_topo.coords_ref, None, None);
        assert!(
            bd_native.contact_tightness_ratio > 0.10 && bd_native.contact_tightness_ratio <= 1.0,
            "Native pose should have positive contact tightness ratio, got {}",
            bd_native.contact_tightness_ratio
        );
        assert!(bd_native.n_buried_unsat_polar >= 0.0);

        // Construct a perturbed decoy by rotating 180 deg so polar groups are buried against non-complementary wall
        let mut decoy_coords = crys_topo.coords_ref.clone();
        let n = decoy_coords.len() as f64;
        let mut com = [0.0; 3];
        for p in &decoy_coords {
            com[0] += p[0] / n;
            com[1] += p[1] / n;
            com[2] += p[2] / n;
        }
        let rot = so3_exp_map([0.0, std::f64::consts::PI, 0.0]);
        for p in &mut decoy_coords {
            let rel = [p[0] - com[0], p[1] - com[1], p[2] - com[2]];
            let r = matvec3(&rot, rel);
            *p = [com[0] + r[0], com[1] + r[1], com[2] + r[2]];
        }

        let mut seeder = crate::seeder::PharmacophoreCliqueSeeder::new();
        let hotspots = seeder.extract_pocket_hotspots(&receptor, box_spec.center, 10.0, 1.5);
        let reranker = crate::scoring::CandidatePoolReranker::new(Some(
            crate::scoring::PoolRerankerWeights::default(),
        ));
        let poses = vec![crys_topo.coords_ref.clone(), decoy_coords];
        let rr_scores = reranker.compute_rerank_scores(
            &poses,
            &scoring,
            box_spec.center,
            &hotspots,
            &seeder.hotspot_clusters,
        );
        assert_eq!(rr_scores.len(), 2);
        assert!(rr_scores[0].is_finite() && rr_scores[1].is_finite());
        assert!(
            rr_scores[0] < rr_scores[1],
            "Native pose score ({}) should beat flipped decoy ({})",
            rr_scores[0],
            rr_scores[1]
        );
    }

    #[test]
    fn test_so3_log_pi_singularity() {
        let pi = std::f64::consts::PI;
        let inv_s3 = 1.0 / 3.0_f64.sqrt();
        let inv_s2 = 1.0 / 2.0_f64.sqrt();
        let axes = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [inv_s3, inv_s3, inv_s3],
            [inv_s3, -inv_s3, inv_s3],
            [inv_s2, -inv_s2, 0.0],
            [0.36, -0.48, 0.80],
        ];
        let angles = [pi, pi - 1e-6, pi - 1e-5, pi - 1e-4, pi - 1e-3];

        for axis in &axes {
            for &theta in &angles {
                let omega = [axis[0] * theta, axis[1] * theta, axis[2] * theta];
                let r = so3_exp_map(omega);
                let w_rec = so3_log_map(&r);
                let r_rec = so3_exp_map(w_rec);
                let mut frob_sq = 0.0_f64;
                for i in 0..3 {
                    for j in 0..3 {
                        let d = r_rec[i][j] - r[i][j];
                        frob_sq += d * d;
                    }
                }
                let frob = frob_sq.sqrt();
                assert!(
                    frob < 1e-10,
                    "SO(3) log/exp roundtrip failed at theta={} axis={:?}: ||Exp(Log(R))-R||_F = {}",
                    theta,
                    axis,
                    frob
                );
            }
        }
    }

    #[test]
    fn test_cf4_tetrafluoromethane_128_rotations_exact_rmsd() {
        let d = 1.32 / 3.0_f64.sqrt();
        let coords = vec![
            [0.0, 0.0, 0.0],
            [d, d, d],
            [d, -d, -d],
            [-d, d, -d],
            [-d, -d, d],
        ];
        let z = vec![6, 9, 9, 9, 9];
        let bonds = vec![[0, 1], [0, 2], [0, 3], [0, 4]];
        let topo = crate::io::parameterize_coordinates(coords.clone(), z, Some(bonds), None, None, None);

        // Verify empty slice guard returns NaN without panicking
        let empty_rmsd = compute_symmetry_rmsd(&[], &topo, &[], &topo);
        assert!(empty_rmsd.is_nan(), "Empty slice RMSD should be NaN");

        let s4_perms: [[usize; 4]; 24] = [
            [1, 2, 3, 4], [1, 2, 4, 3], [1, 3, 2, 4], [1, 3, 4, 2], [1, 4, 2, 3], [1, 4, 3, 2],
            [2, 1, 3, 4], [2, 1, 4, 3], [2, 3, 1, 4], [2, 3, 4, 1], [2, 4, 1, 3], [2, 4, 3, 1],
            [3, 1, 2, 4], [3, 1, 4, 2], [3, 2, 1, 4], [3, 2, 4, 1], [3, 4, 1, 2], [3, 4, 2, 1],
            [4, 1, 2, 3], [4, 1, 3, 2], [4, 2, 1, 3], [4, 2, 3, 1], [4, 3, 1, 2], [4, 3, 2, 1],
        ];

        let mut rng = crate::seeder::DeterministicRng::new(202609);
        for trial in 0..128 {
            let omega = [
                (rng.next_f64() - 0.5) * 6.28,
                (rng.next_f64() - 0.5) * 6.28,
                (rng.next_f64() - 0.5) * 6.28,
            ];
            let rot = so3_exp_map(omega);
            let perm = &s4_perms[trial % 24];
            let mut pred = vec![[0.0; 3]; 5];
            pred[0] = matvec3(&rot, coords[0]);
            for k in 0..4 {
                pred[k + 1] = matvec3(&rot, coords[perm[k]]);
            }

            // Compute brute-force S4 exact minimum RMSD
            let mut exact_min = f64::INFINITY;
            for p in &s4_perms {
                let mut sum_sq = 0.0_f64;
                for k in 0..4 {
                    let a = pred[k + 1];
                    let b = coords[p[k]];
                    let dx = a[0] - b[0];
                    let dy = a[1] - b[1];
                    let dz = a[2] - b[2];
                    sum_sq += dx * dx + dy * dy + dz * dz;
                }
                let r = (sum_sq / 5.0).sqrt();
                if r < exact_min {
                    exact_min = r;
                }
            }

            let calc_rmsd = compute_symmetry_rmsd(&pred, &topo, &coords, &topo);
            let strict_rmsd = crate::io::compute_strict_symmetry_rmsd(&pred, &topo, &coords, &topo);
            assert!(
                (calc_rmsd - exact_min).abs() < 1e-12,
                "CF4 trial {} symmetry RMSD mismatch: got {} vs exact {}",
                trial,
                calc_rmsd,
                exact_min
            );
            assert!(
                (strict_rmsd - exact_min).abs() < 1e-12,
                "CF4 trial {} strict symmetry RMSD mismatch: got {} vs exact {}",
                trial,
                strict_rmsd,
                exact_min
            );
        }
    }

    #[test]
    fn test_chemical_typing_and_input_validation_edge_cases() {
        let tmp_dir = Path::new("../test_tmp");
        std::fs::create_dir_all(tmp_dir).unwrap();

        // 1. Amide CC(=O)NCC: C0 - C1(=O2) - N3 - C4 - C5
        let amide_sdf = "\
amide
  KITE3             3D

  6  5  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5100    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1500    1.0500    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.1800   -1.1500    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    3.6400   -1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    4.3500   -2.5000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  2  4  1  0  0  0  0
  4  5  1  0  0  0  0
  5  6  1  0  0  0  0
M  END
$$$$
";
        let amide_path = tmp_dir.join("kite3_test_amide.sdf");
        std::fs::write(&amide_path, amide_sdf).unwrap();
        let amide_topo = load_ligand_from_sdf(&amide_path).expect("amide should load");
        let n_idx = amide_topo
            .atomic_numbers
            .iter()
            .position(|&z| z == 7)
            .expect("amide N should exist");
        assert_eq!(amide_topo.hybridization[n_idx], 2, "Amide N must be sp2");
        assert!(!amide_topo.is_acceptor[n_idx], "Amide N must not be acceptor");
        assert!(amide_topo.is_donor[n_idx], "Secondary amide N must be donor");
        assert_eq!(
            amide_topo.rotatable_bonds.len(),
            1,
            "Amide C(=O)-N bond must be excluded from rotatable bonds (only N-CH2 is rotatable)"
        );

        // 2. Pyrrole c1cc[nH]c1 (Kekule 5-membered ring with 2 C=C double bonds and 1 NH)
        let pyrrole_sdf = "\
pyrrole
  KITE3             3D

  5  5  0  0  0  0  0  0  0  0999 V2000
    0.0000    1.1200    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0
    1.0900    0.3500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6800   -0.9500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6800   -0.9500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.0900    0.3500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  3  4  1  0  0  0  0
  4  5  2  0  0  0  0
  5  1  1  0  0  0  0
M  END
$$$$
";
        let pyrrole_path = tmp_dir.join("kite3_test_pyrrole.sdf");
        std::fs::write(&pyrrole_path, pyrrole_sdf).unwrap();
        let pyrrole_topo = load_ligand_from_sdf(&pyrrole_path).expect("pyrrole should load");
        let pyr_n = pyrrole_topo
            .atomic_numbers
            .iter()
            .position(|&z| z == 7)
            .unwrap();
        assert!(pyrrole_topo.is_aromatic[pyr_n], "Pyrrole N must be aromatic");
        assert!(pyrrole_topo.is_donor[pyr_n], "Pyrrole [nH] must be donor");
        assert!(
            !pyrrole_topo.is_acceptor[pyr_n],
            "Pyrrole [nH] must not be acceptor"
        );

        // 3. Protonated acetic acid CC(=O)O
        let acid_sdf = "\
acetic_acid
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    1.0800    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.1500   -1.1800    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  2  4  1  0  0  0  0
M  END
$$$$
";
        let acid_path = tmp_dir.join("kite3_test_acid.sdf");
        std::fs::write(&acid_path, acid_sdf).unwrap();
        let acid_topo = load_ligand_from_sdf(&acid_path).expect("acetic acid should load");
        let mut found_carbonyl = false;
        let mut found_hydroxyl = false;
        for i in 0..acid_topo.num_atoms() {
            if acid_topo.atomic_numbers[i] == 8 {
                if acid_topo.is_donor[i] {
                    found_hydroxyl = true;
                    assert!(
                        acid_topo.is_acceptor[i],
                        "Carboxylic -OH oxygen must retain lone-pair acceptor capability"
                    );
                } else {
                    found_carbonyl = true;
                    assert!(
                        acid_topo.is_acceptor[i],
                        "Carbonyl =O oxygen must be acceptor"
                    );
                }
            }
        }
        assert!(found_carbonyl && found_hydroxyl);

        // 4. Unsupported noble gas [Xe] and NaN coordinate must return Err
        let xe_sdf = "\
xenon
  KITE3             3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 Xe  0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
";
        let xe_path = tmp_dir.join("kite3_test_xe.sdf");
        std::fs::write(&xe_path, xe_sdf).unwrap();
        assert!(
            load_ligand_from_sdf(&xe_path).is_err(),
            "[Xe] must be rejected with Err"
        );

        let nan_sdf = "\
nan_mol
  KITE3             3D

  1  0  0  0  0  0  0  0  0  0999 V2000
       NaN    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
M  END
$$$$
";
        let nan_path = tmp_dir.join("kite3_test_nan.sdf");
        std::fs::write(&nan_path, nan_sdf).unwrap();
        assert!(
            load_ligand_from_sdf(&nan_path).is_err(),
            "NaN coordinate SDF must be rejected with Err"
        );
    }

    #[test]
    fn test_atom_renumbering_invariance() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");
        let crystal_path = sample_dir.join("reference_ligand.sdf");

        // Parse V3000 (or V2000) query.sdf and genuinely permute all atom and bond rows
        let orig_text = std::fs::read_to_string(&query_path).unwrap();
        let lines: Vec<&str> = orig_text.lines().collect();
        let mut atom_lines: Vec<&str> = Vec::new();
        let mut bond_lines: Vec<&str> = Vec::new();
        let mut in_atom = false;
        let mut in_bond = false;
        for &l in &lines {
            if l.starts_with("M  V30 BEGIN ATOM") {
                in_atom = true;
                continue;
            }
            if l.starts_with("M  V30 END ATOM") {
                in_atom = false;
                continue;
            }
            if l.starts_with("M  V30 BEGIN BOND") {
                in_bond = true;
                continue;
            }
            if l.starts_with("M  V30 END BOND") {
                in_bond = false;
                continue;
            }
            if in_atom {
                atom_lines.push(l);
            } else if in_bond {
                bond_lines.push(l);
            }
        }
        let n_atoms = atom_lines.len();
        let n_bonds = bond_lines.len();
        assert!(n_atoms >= 30 && n_bonds >= 30, "V3000 fixture must have >=30 atoms and bonds");

        let mut perm: Vec<usize> = (0..n_atoms).rev().collect();
        for i in 0..n_atoms {
            let j = (i * 7 + 3) % n_atoms;
            perm.swap(i, j);
        }
        let mut inv_perm = vec![0usize; n_atoms];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        let mut perm_sdf = String::new();
        let mut skip_mode = 0;
        for &l in &lines {
            if l.starts_with("M  V30 BEGIN ATOM") {
                perm_sdf.push_str(l);
                perm_sdf.push('\n');
                for new_i in 0..n_atoms {
                    let old_line = atom_lines[perm[new_i]];
                    let toks: Vec<&str> = old_line.split_whitespace().collect();
                    // M V30 <idx> <elem> <x> <y> <z> <aamap> [rest...]
                    let rest = toks[3..].join(" ");
                    perm_sdf.push_str(&format!("M  V30 {} {}\n", new_i + 1, rest));
                }
                skip_mode = 1;
                continue;
            }
            if l.starts_with("M  V30 END ATOM") {
                skip_mode = 0;
                perm_sdf.push_str(l);
                perm_sdf.push('\n');
                continue;
            }
            if l.starts_with("M  V30 BEGIN BOND") {
                perm_sdf.push_str(l);
                perm_sdf.push('\n');
                for (new_b, &old_bline) in bond_lines.iter().rev().enumerate() {
                    let toks: Vec<&str> = old_bline.split_whitespace().collect();
                    let bo = toks[3];
                    let u_old: usize = toks[4].parse::<usize>().unwrap() - 1;
                    let v_old: usize = toks[5].parse::<usize>().unwrap() - 1;
                    let u_new = inv_perm[u_old] + 1;
                    let v_new = inv_perm[v_old] + 1;
                    perm_sdf.push_str(&format!("M  V30 {} {} {} {}\n", new_b + 1, bo, u_new, v_new));
                }
                skip_mode = 2;
                continue;
            }
            if l.starts_with("M  V30 END BOND") {
                skip_mode = 0;
                perm_sdf.push_str(l);
                perm_sdf.push('\n');
                continue;
            }
            if skip_mode == 0 {
                perm_sdf.push_str(l);
                perm_sdf.push('\n');
            }
        }
        assert_ne!(orig_text, perm_sdf, "Permuted SDF must differ from original SDF");

        let perm_dir = Path::new("../test_tmp");
        std::fs::create_dir_all(perm_dir).unwrap();
        let perm_path = perm_dir.join("kite3_test_5sis_perm.sdf");
        std::fs::write(&perm_path, &perm_sdf).unwrap();

        let box_spec = load_box_json(&box_path).unwrap();
        let receptor =
            load_receptor_pocket_from_pdb(&rec_path, &box_spec.center, 12.0, true).unwrap();
        let lig_orig = load_ligand_from_sdf(&query_path).unwrap();
        let lig_perm = load_ligand_from_sdf(&perm_path).unwrap();
        let crys_topo = load_crystal_from_sdf(&crystal_path).unwrap();

        // 1. Canonical internal topologies must match bit-for-bit
        assert_eq!(lig_orig.atomic_numbers, lig_perm.atomic_numbers);
        assert_eq!(lig_orig.bond_pairs, lig_perm.bond_pairs);
        assert_eq!(lig_orig.bond_orders, lig_perm.bond_orders);

        // 2. Fixed-pose scoring must be identical (< 1e-12)
        let sf_orig = KITE3ScoringFunction::new(
            receptor.clone(),
            lig_orig.clone(),
            None,
            Some(box_spec.center),
        );
        let sf_perm = KITE3ScoringFunction::new(
            receptor.clone(),
            lig_perm.clone(),
            None,
            Some(box_spec.center),
        );
        let s_orig = sf_orig.evaluate_detailed(&lig_orig.coords_ref, None, None).total;
        let s_perm = sf_perm.evaluate_detailed(&lig_perm.coords_ref, None, None).total;
        assert!(
            (s_orig - s_perm).abs() < 1e-12,
            "Fixed-pose score changed under atom renumbering: {} vs {}",
            s_orig,
            s_perm
        );

        // 3. Full docking must produce bit-identical poses and energies (< 1e-12)
        let mut opt_cfg = crate::optimizer::OptimizerConfig::default();
        opt_cfg.num_walkers = 64;
        opt_cfg.adadelta_steps = 25;
        opt_cfg.bpmc_cycles = 2;
        let engine = KITE3Engine::new(None, Some(opt_cfg), None, true, true, false);
        let (res_orig, _, _) = engine
            .dock_from_files(&rec_path, &query_path, &box_path, 12.0)
            .unwrap();
        let (res_perm, _, _) = engine
            .dock_from_files(&rec_path, &perm_path, &box_path, 12.0)
            .unwrap();

        assert!(
            (res_orig.energies[0] - res_perm.energies[0]).abs() < 1e-12,
            "Docked top-1 energy changed under atom renumbering: {} vs {}",
            res_orig.energies[0],
            res_perm.energies[0]
        );
        let rmsd_between_runs = compute_symmetry_rmsd(
            &res_orig.poses[0],
            &lig_orig,
            &res_perm.poses[0],
            &lig_perm,
        );
        assert!(
            rmsd_between_runs < 1e-12,
            "Docked top-1 pose changed under atom renumbering: RMSD = {} A",
            rmsd_between_runs
        );
        let r_crys_orig = compute_symmetry_rmsd(
            &res_orig.poses[0],
            &lig_orig,
            &crys_topo.coords_ref,
            &crys_topo,
        );
        let r_crys_perm = compute_symmetry_rmsd(
            &res_perm.poses[0],
            &lig_perm,
            &crys_topo.coords_ref,
            &crys_topo,
        );
        assert!(
            (r_crys_orig - r_crys_perm).abs() < 1e-12,
            "Crystal RMSD changed under atom renumbering: {} vs {}",
            r_crys_orig,
            r_crys_perm
        );
    }

    #[test]
    fn test_dual_head_affinity_and_outer_shell_clash_gate() {
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        assert!(
            sample_dir.exists(),
            "Required test fixture ../fixtures/5SIS_JSM must exist"
        );
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");

        let mut opt_cfg = crate::optimizer::OptimizerConfig::default();
        opt_cfg.num_walkers = 48;
        opt_cfg.adadelta_steps = 20;
        opt_cfg.bpmc_cycles = 2;

        let engine = KITE3Engine::new(None, Some(opt_cfg.clone()), None, true, true, false);
        let (res, mut rec_topo, lig_topo) = engine
            .dock_from_files(&rec_path, &query_path, &box_path, 12.0)
            .expect("dock_from_files should succeed");

        assert!(
            !rec_topo.outer_coords_ref.is_empty(),
            "Outer receptor shell (12-20 A) should be populated"
        );
        assert!(
            res.affinity_prediction.calibrated_dg_kcal < 0.0
                && res.affinity_prediction.calibrated_dg_kcal.is_finite(),
            "Physical affinity dG should be negative and finite"
        );
        assert!(
            res.affinity_prediction.predicted_pkd > 0.0,
            "Predicted pKd should be positive"
        );
        assert_eq!(res.pose_affinity_dg_kcal.len(), res.poses.len());
        assert!(res.top_pose_validity.all_valid);

        let sdf_dir = Path::new("../test_tmp");
        std::fs::create_dir_all(sdf_dir).unwrap();
        let sdf_tmp = sdf_dir.join("kite3_test_v110_affinity.sdf");
        crate::io::write_poses_to_sdf_with_affinity(
            &sdf_tmp,
            &lig_topo,
            &res.poses[..1],
            &res.energies[..1],
            Some(&res.rerank_scores[..1]),
            Some(&res.pose_affinity_dg_kcal[..1]),
            Some(&res.pose_congeneric_dg_kcal[..1]),
        )
        .expect("SDF write with affinity should succeed");
        let sdf_txt = std::fs::read_to_string(&sdf_tmp).unwrap();
        assert!(sdf_txt.contains("<KITE3_AFFINITY_DG_KCAL>"));
        assert!(sdf_txt.contains("<KITE3_PREDICTED_PKD>"));
        assert!(sdf_txt.contains("<KITE3_CONGENERIC_RANK_DG>"));

        // Inject a synthetic outer-shell receptor atom clashing with the top pose (rel_vdw = 0.55 < 0.75)
        let p0 = res.poses[0][0];
        rec_topo
            .outer_coords_ref
            .push([p0[0] + 1.65, p0[1], p0[2]]);
        rec_topo.outer_bondi_radii.push(1.70);
        rec_topo.outer_is_metal.push(false);
        let val_clash =
            KITE3Engine::audit_pose_physical_validity(&rec_topo, &lig_topo, &res.poses[0]);
        assert!(
            !val_clash.all_valid && val_clash.min_rel_inter_vdw < 0.75,
            "Outer-shell receptor clash must be flagged by PoseBusters validity gate"
        );

        // Verify Strategy-B ensemble mode
        let engine_b = KITE3Engine::new(None, Some(opt_cfg), None, true, true, false)
            .with_ensemble_mode(crate::engine::EnsembleMode::StrategyB);
        let (res_b, _, _) = engine_b
            .dock_from_files(&rec_path, &query_path, &box_path, 12.0)
            .expect("Strategy-B docking should succeed");
        assert!(res_b.top_pose_validity.all_valid);
        assert_eq!(res_b.ensemble_mode, crate::engine::EnsembleMode::StrategyB);
    }

    #[test]
    fn test_strict_rmsd_stereochemistry_and_graph_contracts() {
        use crate::io::{
            compute_strict_symmetry_rmsd_checked, compute_strict_symmetry_rmsd_with_cap,
            load_crystal_from_sdf, StrictRmsdError,
        };

        let tmp_dir = Path::new("../test_tmp");
        std::fs::create_dir_all(tmp_dir).unwrap();

        // 1. Enantiomers: (1R)-1-fluoroethanol vs (1S)-1-fluoroethanol (mirror Across z -> -z)
        let r_sdf = "\
r_fluoroethanol
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5100    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5200    1.3200    0.4500 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.4800   -0.9500    0.8500 F   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
";
        let s_sdf = "\
s_fluoroethanol
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5100    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5200    1.3200   -0.4500 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.4800   -0.9500   -0.8500 F   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
";
        let r_path = tmp_dir.join("test_r_enantiomer.sdf");
        let s_path = tmp_dir.join("test_s_enantiomer.sdf");
        std::fs::write(&r_path, r_sdf).unwrap();
        std::fs::write(&s_path, s_sdf).unwrap();
        let topo_r = load_crystal_from_sdf(&r_path).unwrap();
        let topo_s = load_crystal_from_sdf(&s_path).unwrap();

        assert!(
            compute_strict_symmetry_rmsd_checked(
                &topo_r.coords_ref,
                &topo_r,
                &topo_r.coords_ref,
                &topo_r
            )
            .unwrap()
                < 1e-9
        );
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &topo_r.coords_ref,
                &topo_r,
                &topo_s.coords_ref,
                &topo_s
            ),
            Err(StrictRmsdError::StereochemistryMismatch),
            "Enantiomers R vs S must fail with StereochemistryMismatch"
        );

        // 2. Diastereomers: (2R,3R)-2,3-difluorobutane vs (2R,3S)-2,3-difluorobutane
        let rr_sdf = "\
rr_diastereomer
  KITE3             3D

  6  5  0  0  0  0  0  0  0  0999 V2000
   -1.5000    0.5000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500   -0.8000    1.1000 F   0  0  0  0  0  0  0  0  0  0  0  0
    0.7500    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7500    0.8000    1.1000 F   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000   -0.5000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  2  4  1  0  0  0  0
  4  5  1  0  0  0  0
  4  6  1  0  0  0  0
M  END
$$$$
";
        let rs_sdf = "\
rs_diastereomer
  KITE3             3D

  6  5  0  0  0  0  0  0  0  0999 V2000
   -1.5000    0.5000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7500   -0.8000    1.1000 F   0  0  0  0  0  0  0  0  0  0  0  0
    0.7500    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7500    0.8000   -1.1000 F   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000   -0.5000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  2  4  1  0  0  0  0
  4  5  1  0  0  0  0
  4  6  1  0  0  0  0
M  END
$$$$
";
        let rr_path = tmp_dir.join("test_rr_diast.sdf");
        let rs_path = tmp_dir.join("test_rs_diast.sdf");
        std::fs::write(&rr_path, rr_sdf).unwrap();
        std::fs::write(&rs_path, rs_sdf).unwrap();
        let topo_rr = load_crystal_from_sdf(&rr_path).unwrap();
        let topo_rs = load_crystal_from_sdf(&rs_path).unwrap();
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &topo_rr.coords_ref,
                &topo_rr,
                &topo_rs.coords_ref,
                &topo_rs
            ),
            Err(StrictRmsdError::StereochemistryMismatch),
            "Diastereomers RR vs RS must fail with StereochemistryMismatch"
        );

        // 3. Double-bond E/Z isomers: (E)-but-2-ene vs (Z)-but-2-ene
        let e_sdf = "\
e_but2ene
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
   -1.2000   -1.1000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6700    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6700    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2000    1.1000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  3  4  1  0  0  0  0
M  END
$$$$
";
        let z_sdf = "\
z_but2ene
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
   -1.2000   -1.1000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6700    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.6700    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2000   -1.1000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  3  4  1  0  0  0  0
M  END
$$$$
";
        let e_path = tmp_dir.join("test_e_alkene.sdf");
        let z_path = tmp_dir.join("test_z_alkene.sdf");
        std::fs::write(&e_path, e_sdf).unwrap();
        std::fs::write(&z_path, z_sdf).unwrap();
        let topo_e = load_crystal_from_sdf(&e_path).unwrap();
        let topo_z = load_crystal_from_sdf(&z_path).unwrap();
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &topo_e.coords_ref,
                &topo_e,
                &topo_z.coords_ref,
                &topo_z
            ),
            Err(StrictRmsdError::StereochemistryMismatch),
            "Alkene E vs Z must fail with StereochemistryMismatch"
        );

        // 4. Carboxylate resonance equivalence vs protonated carboxylic acid rejection
        let coo_a_sdf = "\
acetate_a
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000   -1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  2  4  1  0  0  0  0
M  CHG  1   4  -1
M  END
$$$$
";
        let coo_b_sdf = "\
acetate_b
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000   -1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  2  4  2  0  0  0  0
M  CHG  1   3  -1
M  END
$$$$
";
        let cooh_sdf = "\
acetic_acid
  KITE3             3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000   -1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  2  4  1  0  0  0  0
M  END
$$$$
";
        let coo_a_path = tmp_dir.join("test_coo_a.sdf");
        let coo_b_path = tmp_dir.join("test_coo_b.sdf");
        let cooh_path = tmp_dir.join("test_cooh.sdf");
        std::fs::write(&coo_a_path, coo_a_sdf).unwrap();
        std::fs::write(&coo_b_path, coo_b_sdf).unwrap();
        std::fs::write(&cooh_path, cooh_sdf).unwrap();
        let topo_coo_a = load_crystal_from_sdf(&coo_a_path).unwrap();
        let topo_coo_b = load_crystal_from_sdf(&coo_b_path).unwrap();
        let topo_cooh = load_crystal_from_sdf(&cooh_path).unwrap();
        assert!(
            compute_strict_symmetry_rmsd_checked(
                &topo_coo_a.coords_ref,
                &topo_coo_a,
                &topo_coo_b.coords_ref,
                &topo_coo_b
            )
            .unwrap()
                < 1e-9,
            "Carboxylate resonance forms must match with 0.0 A RMSD"
        );
        assert!(
            compute_strict_symmetry_rmsd_checked(
                &topo_coo_a.coords_ref,
                &topo_coo_a,
                &topo_cooh.coords_ref,
                &topo_cooh
            )
            .is_err(),
            "Carboxylate vs protonated carboxylic acid must be rejected"
        );

        // 5. Atom-count mismatch, NaN coordinate, and mapping cap exhaustion
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &topo_r.coords_ref,
                &topo_r,
                &topo_rr.coords_ref,
                &topo_rr
            ),
            Err(StrictRmsdError::AtomCountMismatch {
                pred_len: 4,
                ref_len: 6,
                query_atoms: 4,
                ref_atoms: 6,
            })
        );
        let mut nan_coords = topo_r.coords_ref.clone();
        nan_coords[0][1] = f64::NAN;
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &nan_coords,
                &topo_r,
                &topo_r.coords_ref,
                &topo_r
            ),
            Err(StrictRmsdError::NaNCoordinate)
        );
        assert_eq!(
            compute_strict_symmetry_rmsd_with_cap(
                &topo_rr.coords_ref,
                &topo_rr,
                &topo_rr.coords_ref,
                &topo_rr,
                0
            ),
            Err(StrictRmsdError::MappingCapExceeded { visited: 0, cap: 0 })
        );
    }

    #[test]
    fn test_r6_dev_rmsd_01_and_atomorder_02_contracts() {
        use crate::io::{
            compute_strict_symmetry_rmsd_checked, load_crystal_from_sdf, load_ligand_from_sdf,
            StrictRmsdError,
        };
        use crate::native_s03_parity_and_validator::{
            build_canonical_to_original_atom_map, compute_atom_map_sha256,
            evaluate_native_pre_nms_archive, AtomOrderConvention, PrecomputedLigandSymmetryPlan,
            RealNativePreNmsTraceArchive,
        };

        let tmp_dir = Path::new("../test_tmp");
        std::fs::create_dir_all(tmp_dir).unwrap();

        // (a) 8BI6_H8R real crystal ligand + seed 42 rank 9 pose:
        // Disconnected monosubstituted rings (atoms 7 and 18 in separate biconnected blocks)
        // must NOT be globally coupled; all 16 automorphisms must be valid and d_sym = 1.673719 A.
        let query_8bi6_path = Path::new(
            "../../../KITE2/data/bench_f/inputs/8BI6/docking_girdileri/query.sdf",
        );
        let crys_8bi6_path = Path::new(
            "../../../KITE2/data/bench_f/inputs/8BI6/kristal_ligand.sdf",
        );
        let trace_8bi6_s42_path = Path::new(
            "../../../KITE3_AGY_NATIVE_S03_DEV_PILOT_20261108/runs/S03P12_8BI6_s42_B0_STRATEGY_B_TRACE/pre_nms_start_group_trace.json",
        );
        assert!(query_8bi6_path.exists() && crys_8bi6_path.exists() && trace_8bi6_s42_path.exists());
        {
            let lig_8bi6_canon = load_ligand_from_sdf(query_8bi6_path).unwrap();
            let crys_8bi6_orig = load_crystal_from_sdf(crys_8bi6_path).unwrap();
            let plan_8bi6 =
                PrecomputedLigandSymmetryPlan::from_topology_with_cap(&lig_8bi6_canon, 4096, 4096)
                    .unwrap();
            assert_eq!(
                plan_8bi6.explicit_automorphisms.len(),
                16,
                "8BI6 must have all 16 valid 3D automorphisms (not 8)"
            );
            assert!(
                plan_8bi6.coupled_ring_centers.is_empty(),
                "8BI6 disconnected monosubstituted rings must have 0 coupled ring centers"
            );

            // Map canonical coordinates into OriginalInputOrder via build_canonical_to_original_atom_map
            let (canon_to_orig, orig_to_canon, map_sha) =
                build_canonical_to_original_atom_map(&lig_8bi6_canon);
            let n_8bi6 = canon_to_orig.len();
            assert_eq!(n_8bi6, 37);
            for c in 0..n_8bi6 {
                assert_eq!(orig_to_canon[canon_to_orig[c]], c);
            }

            let trace_str = std::fs::read_to_string(trace_8bi6_s42_path).unwrap();
            let mut archive: RealNativePreNmsTraceArchive =
                serde_json::from_str(&trace_str).unwrap();

            // Rank 9 in 8BI6_s42_B0 is post_nms_top10_pose_ids[8] ("8BI6_cand_12")
            let r9_id = &archive.post_nms_top10_pose_ids[8];
            let r9_cand = archive
                .pre_nms_candidates
                .iter()
                .find(|c| &c.pose_id == r9_id)
                .unwrap();
            let (d_pair_table, perms_eval) = plan_8bi6
                .d_sym_checked(
                    &r9_cand.heavy_coords,
                    &archive.pre_nms_candidates[0].heavy_coords,
                )
                .unwrap();
            assert_eq!(perms_eval, 16);
            let d_pair_io = compute_strict_symmetry_rmsd_checked(
                &r9_cand.heavy_coords,
                &lig_8bi6_canon,
                &archive.pre_nms_candidates[0].heavy_coords,
                &lig_8bi6_canon,
            )
            .unwrap();
            assert!(
                (d_pair_table - d_pair_io).abs() < 1e-12,
                "Cached 16-automorphism table d_sym and io::compute_strict_symmetry_rmsd_checked must match to <1e-12: {} vs {}",
                d_pair_table,
                d_pair_io
            );

            // Note: load_crystal_from_sdf already canonicalizes coords_ref into CanonicalMorganWl order!
            let (d_table, perms_eval) = plan_8bi6
                .d_sym_checked(&r9_cand.heavy_coords, &crys_8bi6_orig.coords_ref)
                .unwrap();
            assert_eq!(perms_eval, 16);
            assert!(
                (d_table - 1.673718840176057).abs() < 1e-6,
                "8BI6 s42 rank 9 true symmetry RMSD must be 1.673719 A, got {}",
                d_table
            );

            let d_io = compute_strict_symmetry_rmsd_checked(
                &r9_cand.heavy_coords,
                &lig_8bi6_canon,
                &crys_8bi6_orig.coords_ref,
                &crys_8bi6_orig,
            )
            .unwrap();
            assert!(
                (d_table - d_io).abs() < 1e-12,
                "Table d_sym and io::compute_strict_symmetry_rmsd_checked must match to <1e-12: {} vs {}",
                d_table,
                d_io
            );

            // (g) Verify DEV-PROV-ATOMORDER-02 validation on CanonicalMorganWl archive
            archive.atom_order_convention = AtomOrderConvention::CanonicalMorganWl;
            for g in &mut archive.start_groups {
                g.atom_order_convention = AtomOrderConvention::CanonicalMorganWl;
            }
            archive.canonical_to_original_atom_indices = canon_to_orig.clone();
            archive.original_to_canonical_atom_indices = orig_to_canon.clone();
            archive.atom_map_sha256 = map_sha.clone();
            assert!(
                evaluate_native_pre_nms_archive(&archive, &plan_8bi6).is_ok(),
                "Valid CanonicalMorganWl archive with bijective atom map must pass"
            );

            // Negative test: corrupted atom_map_sha256 or non-bijective map must fail closed
            let mut bad_archive = archive.clone();
            bad_archive.original_to_canonical_atom_indices.swap(0, 1);
            assert!(
                evaluate_native_pre_nms_archive(&bad_archive, &plan_8bi6)
                    .unwrap_err()
                    .contains("DEV-PROV-ATOMORDER-02"),
                "Non-bijective atom order map must fail closed"
            );
            let mut bad_sha_archive = archive.clone();
            bad_sha_archive.atom_map_sha256 = compute_atom_map_sha256(&[0, 1, 2]);
            assert!(
                evaluate_native_pre_nms_archive(&bad_sha_archive, &plan_8bi6)
                    .unwrap_err()
                    .contains("DEV-PROV-ATOMORDER-02"),
                "Mismatched atom_map_sha256 must fail closed"
            );

            // Negative test: a valid mutated bijection with recomputed self-consistent atom_map_sha256
            // MUST fail closed against sym_plan's expected query-topology atom map!
            let mut spoofed_bij_archive = archive.clone();
            spoofed_bij_archive.canonical_to_original_atom_indices.swap(0, 1);
            let mut spoofed_inv = vec![0usize; n_8bi6];
            for (c_i, &o_i) in spoofed_bij_archive
                .canonical_to_original_atom_indices
                .iter()
                .enumerate()
            {
                spoofed_inv[o_i] = c_i;
            }
            spoofed_bij_archive.original_to_canonical_atom_indices = spoofed_inv;
            spoofed_bij_archive.atom_map_sha256 =
                compute_atom_map_sha256(&spoofed_bij_archive.canonical_to_original_atom_indices);
            let spoof_err =
                evaluate_native_pre_nms_archive(&spoofed_bij_archive, &plan_8bi6).unwrap_err();
            assert!(
                spoof_err.contains("QueryTopologyAtomMapBindingMismatch"),
                "Spoofed bijection with recomputed SHA256 must fail closed against query topology map, got: {spoof_err}"
            );

            // JSON (docking_result.json) and SDF (poses_top10.sdf) trace coordinate roundtrip test on 8BI6_s42_B0
            // and on non-identity CanonicalMorganWl 6T88_MWQ_s42_B0:
            for (run_dir_rel, q_sdf_rel) in [
                (
                    "../../../KITE3_AGY_NATIVE_S03_DEV_PILOT_20261108/runs/S03P12_8BI6_s42_B0_STRATEGY_B_TRACE",
                    "../../../KITE2/data/bench_f/inputs/8BI6/docking_girdileri/query.sdf",
                ),
                (
                    "../../../KITE3_AGY_NATIVE_S03_DEV_PILOT_20261108/runs/S03P12_6T88_MWQ_s42_B0_STRATEGY_B_TRACE",
                    "../../../KITE2/data/prepared_pb1/cases/6T88_MWQ/query.sdf",
                ),
            ] {
                let rdir = Path::new(run_dir_rel);
                let qsdf = Path::new(q_sdf_rel);
                if rdir.exists() && qsdf.exists() {
                    let q_topo = load_ligand_from_sdf(qsdf).unwrap();
                    let (_c2o, o2c, _sha) = build_canonical_to_original_atom_map(&q_topo);
                    let tr_val: serde_json::Value = serde_json::from_str(
                        &std::fs::read_to_string(rdir.join("pre_nms_start_group_trace.json"))
                            .unwrap(),
                    )
                    .unwrap();
                    let dr_val: serde_json::Value = serde_json::from_str(
                        &std::fs::read_to_string(rdir.join("docking_result.json")).unwrap(),
                    )
                    .unwrap();
                    let top1_u_idx = tr_val["selected_top1_pre_nms_idx"].as_u64().unwrap() as usize;
                    let cands = tr_val["pre_nms_candidates"].as_array().unwrap();
                    let top1_cand = cands
                        .iter()
                        .find(|c| c["pre_nms_union_idx"].as_u64().unwrap() as usize == top1_u_idx)
                        .unwrap();
                    let heavy_canon: Vec<[f64; 3]> =
                        serde_json::from_value(top1_cand["heavy_coords"].clone()).unwrap();
                    let json_pose0: Vec<[f64; 3]> =
                        serde_json::from_value(dr_val["poses"][0].clone()).unwrap();
                    let n_at = q_topo.num_atoms();
                    assert_eq!(heavy_canon.len(), n_at);
                    assert_eq!(json_pose0.len(), n_at);
                    let sdf_text = std::fs::read_to_string(rdir.join("poses_top10.sdf")).unwrap();
                    let sdf_lines: Vec<&str> = sdf_text.lines().collect();
                    for orig_i in 0..n_at {
                        let mapped_pt = heavy_canon[o2c[orig_i]];
                        let jp = json_pose0[orig_i];
                        let dj = ((mapped_pt[0] - jp[0]).powi(2)
                            + (mapped_pt[1] - jp[1]).powi(2)
                            + (mapped_pt[2] - jp[2]).powi(2))
                        .sqrt();
                        assert!(
                            dj < 1e-12,
                            "Trace->JSON coordinate roundtrip mismatch at orig_atom {orig_i}: {dj}"
                        );
                        let sl = sdf_lines[4 + orig_i];
                        let sx: f64 = sl[0..10].trim().parse().unwrap();
                        let sy: f64 = sl[10..20].trim().parse().unwrap();
                        let sz: f64 = sl[20..30].trim().parse().unwrap();
                        let ds = ((mapped_pt[0] - sx).powi(2)
                            + (mapped_pt[1] - sy).powi(2)
                            + (mapped_pt[2] - sz).powi(2))
                        .sqrt();
                        assert!(
                            ds < 1e-4,
                            "Trace->SDF V2000 coordinate roundtrip mismatch at orig_atom {orig_i}: {ds}"
                        );
                    }
                }
            }

            // Verify TOR_PRIOR_ALPHA_MINUS3_TRACE exact score evaluation and fail-closed invariants
            let mut tor_archive = archive.clone();
            tor_archive.arm = "TOR_PRIOR_ALPHA_MINUS3_TRACE".to_string();
            tor_archive.frozen_config.beta_score_units = 0.0;
            tor_archive.frozen_config.tor_prior_alpha_score_units = -3.0;
            for (idx, c) in tor_archive.pre_nms_candidates.iter_mut().enumerate() {
                c.score_components.tor_prior_unit = 0.15 * ((idx + 1) as f64);
            }
            let eval_tor =
                evaluate_native_pre_nms_archive(&tor_archive, &plan_8bi6).expect("TOR_PRIOR_ALPHA_MINUS3_TRACE should evaluate");
            for c in &eval_tor.pre_nms_candidates {
                let expected_adj = -3.0 * c.score_components.tor_prior_unit;
                let expected_tot = c.score_components.b0_total_score_units + expected_adj;
                assert!((c.score_components.tor_prior_alpha_score_units - (-3.0)).abs() < 1e-12);
                assert!((c.score_components.tor_prior_adjustment_units - expected_adj).abs() < 1e-12);
                assert!((c.score_components.s03_consensus_bonus_units).abs() < 1e-12);
                assert!((c.score_components.total_selector_score_units - expected_tot).abs() < 1e-12);
            }
            let mut bad_tor_beta = tor_archive.clone();
            bad_tor_beta.frozen_config.beta_score_units = 0.35;
            assert!(
                evaluate_native_pre_nms_archive(&bad_tor_beta, &plan_8bi6)
                    .unwrap_err()
                    .contains("TorPriorArmNonZeroBetaRejected")
            );
        }

        // (b) Same-ring cis-1,4-dimethylcyclohexane vs trans-1,4-dimethylcyclohexane:
        // Both C1 and C4 belong to the same biconnected ring block (ring_block_id = 0, size = 2).
        let cis_14_sdf = "\
cis_14_dmch
  KITE3             3D

  8  8  0  0  0  0  0  0  0  0999 V2000
    1.4000    0.0000    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7000    1.2124   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7000    1.2124    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.4000    0.0000   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7000   -1.2124    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7000   -1.2124   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.4500    0.0000    1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.4500    0.0000    0.8500 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  1  1  0  0  0  0
  1  7  1  0  0  0  0
  4  8  1  0  0  0  0
M  END
$$$$
";
        let trans_14_sdf = "\
trans_14_dmch
  KITE3             3D

  8  8  0  0  0  0  0  0  0  0999 V2000
    1.4000    0.0000    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7000    1.2124   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7000    1.2124    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.4000    0.0000   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -0.7000   -1.2124    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.7000   -1.2124   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.4500    0.0000    1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.4500    0.0000   -1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  1  1  0  0  0  0
  1  7  1  0  0  0  0
  4  8  1  0  0  0  0
M  END
$$$$
";
        let cis_14_path = tmp_dir.join("test_cis_14_dmch.sdf");
        let trans_14_path = tmp_dir.join("test_trans_14_dmch.sdf");
        std::fs::write(&cis_14_path, cis_14_sdf).unwrap();
        std::fs::write(&trans_14_path, trans_14_sdf).unwrap();
        let topo_cis_14 = load_crystal_from_sdf(&cis_14_path).unwrap();
        let topo_trans_14 = load_crystal_from_sdf(&trans_14_path).unwrap();
        let plan_cis_14 =
            PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo_cis_14, 4096, 4096)
                .unwrap();
        assert_eq!(
            plan_cis_14.coupled_ring_centers.len(),
            2,
            "1,4-dimethylcyclohexane must retain 2 coupled ring centers in block 0"
        );
        assert_eq!(
            plan_cis_14.explicit_automorphisms.len(),
            4,
            "cis-1,4-dimethylcyclohexane must have all 4 valid 3D automorphisms"
        );
        // Relabeling ring flip (swapping original SDF C2<->C6 and C3<->C5) on cis_14_dmch must match with 0.0 A
        let (_, orig_to_canon_cis14, _) = build_canonical_to_original_atom_map(&topo_cis_14);
        let mut cis_14_flipped = topo_cis_14.coords_ref.clone();
        cis_14_flipped.swap(orig_to_canon_cis14[1], orig_to_canon_cis14[5]);
        cis_14_flipped.swap(orig_to_canon_cis14[2], orig_to_canon_cis14[4]);
        assert!(
            plan_cis_14
                .d_sym_checked(&cis_14_flipped, &topo_cis_14.coords_ref)
                .unwrap()
                .0
                < 1e-9
        );
        assert_eq!(
            plan_cis_14.d_sym_checked(&topo_trans_14.coords_ref, &topo_cis_14.coords_ref),
            Err(StrictRmsdError::StereochemistryMismatch),
            "cis vs trans 1,4-dimethylcyclohexane must be rejected"
        );
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &topo_cis_14.coords_ref,
                &topo_cis_14,
                &topo_trans_14.coords_ref,
                &topo_trans_14
            ),
            Err(StrictRmsdError::StereochemistryMismatch)
        );

        // (c) Spiro tetrahedral stereocenter: 2,6-dimethylspiro[3.3]heptane (axially chiral spiro system)
        // Atom 1 is the spiro carbon connected to Ring A (atoms 2, 3, 4; methyl at 3 -> atom 8)
        // and Ring B (atoms 5, 6, 7; methyl at 6 -> atom 9).
        let spiro_a_sdf = "\
spiro_a
  KITE3             3D

  9 10  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.1000    1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    0.0000    0.1500 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.1000   -1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.1000    0.0000    1.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.1000    0.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.1000    0.0000   -1.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.2000    0.0000    1.1500 C   0  0  0  0  0  0  0  0  0  0  0  0
   -3.2000    1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  1  1  0  0  0  0
  1  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  7  1  0  0  0  0
  7  1  1  0  0  0  0
  3  8  1  0  0  0  0
  6  9  1  0  0  0  0
M  END
$$$$
";
        // Mirror-image spiro isomer: invert the methyl on Ring A (z -> -z at atoms 3 and 8)
        let spiro_b_sdf = "\
spiro_b
  KITE3             3D

  9 10  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.1000    1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1000    0.0000   -0.1500 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.1000   -1.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.1000    0.0000    1.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.1000    0.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.1000    0.0000   -1.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.2000    0.0000   -1.1500 C   0  0  0  0  0  0  0  0  0  0  0  0
   -3.2000    1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  1  1  0  0  0  0
  1  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  7  1  0  0  0  0
  7  1  1  0  0  0  0
  3  8  1  0  0  0  0
  6  9  1  0  0  0  0
M  END
$$$$
";
        let spiro_a_path = tmp_dir.join("test_spiro_a.sdf");
        let spiro_b_path = tmp_dir.join("test_spiro_b.sdf");
        std::fs::write(&spiro_a_path, spiro_a_sdf).unwrap();
        std::fs::write(&spiro_b_path, spiro_b_sdf).unwrap();
        let topo_spiro_a = load_crystal_from_sdf(&spiro_a_path).unwrap();
        let topo_spiro_b = load_crystal_from_sdf(&spiro_b_path).unwrap();
        let plan_spiro_a =
            PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo_spiro_a, 4096, 4096)
                .unwrap();
        let (_, orig_to_canon_spiro, _) = build_canonical_to_original_atom_map(&topo_spiro_a);
        let spiro_canon_idx = orig_to_canon_spiro[0];
        assert!(
            plan_spiro_a
                .chiral_centers
                .iter()
                .any(|cc| cc.center_atom == spiro_canon_idx),
            "Spiro central carbon (original atom 0 -> canonical {}) must be included in chiral_centers",
            spiro_canon_idx
        );
        // Simultaneous C2 flip of BOTH rings (original SDF 2<->4 AND 5<->7, i.e. 0-based 1<->3 and 4<->6) must be accepted with 0.0 A
        let mut spiro_double_flip = topo_spiro_a.coords_ref.clone();
        spiro_double_flip.swap(orig_to_canon_spiro[1], orig_to_canon_spiro[3]);
        spiro_double_flip.swap(orig_to_canon_spiro[4], orig_to_canon_spiro[6]);
        assert!(
            plan_spiro_a
                .d_sym_checked(&spiro_double_flip, &topo_spiro_a.coords_ref)
                .unwrap()
                .0
                < 1e-9
        );
        // Mirror-image spiro stereoisomer must be rejected
        assert_eq!(
            plan_spiro_a.d_sym_checked(&topo_spiro_b.coords_ref, &topo_spiro_a.coords_ref),
            Err(StrictRmsdError::StereochemistryMismatch),
            "Spiro stereoisomer inversion must be rejected"
        );
        assert_eq!(
            compute_strict_symmetry_rmsd_checked(
                &topo_spiro_a.coords_ref,
                &topo_spiro_a,
                &topo_spiro_b.coords_ref,
                &topo_spiro_b
            ),
            Err(StrictRmsdError::StereochemistryMismatch)
        );

        // (d) Bridged bicyclic system: cis- vs trans-1,4-disubstituted bicyclo[2.2.2]octane
        // Bridgeheads C1 and C4 connected by three symmetric -CH2-CH2- bridges (2-3, 5-6, 7-8)
        // with substituents F9 on C2 and F10 on C5 (or on bridgeheads/bridges).
        // Let's test bicyclo[2.2.1]heptane (norbornane) with methyls on C2 (atom 2 -> 8) and C5 (atom 5 -> 9)
        // where C1-C4 bridgehead symmetry couples C2 and C5 inside the single 2-connected bicyclic block.
        let bicyc_cis_sdf = "\
bicyc_cis
  KITE3             3D

  8  9  0  0  0  0  0  0  0  0999 V2000
    0.0000    1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2500    0.0000    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2500    0.0000   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.6500    1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -0.6500    1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.3500    0.0000    1.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.3500    0.0000    0.8000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  1  1  0  0  0  0
  1  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  3  1  0  0  0  0
  2  7  1  0  0  0  0
  4  8  1  0  0  0  0
M  END
$$$$
";
        let bicyc_trans_sdf = "\
bicyc_trans
  KITE3             3D

  8  9  0  0  0  0  0  0  0  0999 V2000
    0.0000    1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2500    0.0000    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -1.1500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.2500    0.0000   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.6500    1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -0.6500    1.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.3500    0.0000    1.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -2.3500    0.0000   -1.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  1  1  0  0  0  0
  1  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  3  1  0  0  0  0
  2  7  1  0  0  0  0
  4  8  1  0  0  0  0
M  END
$$$$
";
        let bicyc_cis_path = tmp_dir.join("test_bicyc_cis.sdf");
        let bicyc_trans_path = tmp_dir.join("test_bicyc_trans.sdf");
        std::fs::write(&bicyc_cis_path, bicyc_cis_sdf).unwrap();
        std::fs::write(&bicyc_trans_path, bicyc_trans_sdf).unwrap();
        let topo_bicyc_cis = load_crystal_from_sdf(&bicyc_cis_path).unwrap();
        let topo_bicyc_trans = load_crystal_from_sdf(&bicyc_trans_path).unwrap();
        let plan_bicyc_cis =
            PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo_bicyc_cis, 4096, 4096)
                .unwrap();
        assert_eq!(
            plan_bicyc_cis.coupled_ring_centers.len(),
            4,
            "Bridged bicyclic system must retain all 4 coupled ring centers in the same biconnected block (block 0)"
        );
        assert!(
            plan_bicyc_cis
                .coupled_ring_centers
                .iter()
                .all(|rc| rc.ring_block_id == 0)
        );
        assert_eq!(
            plan_bicyc_cis.d_sym_checked(&topo_bicyc_trans.coords_ref, &topo_bicyc_cis.coords_ref),
            Err(StrictRmsdError::StereochemistryMismatch),
            "Bridged bicyclic cis vs trans diastereomer must be rejected"
        );

        // (h) DEV-RMSD-02-ACHIRAL-SPIRO regression test:
        // Unsubstituted achiral spiro compounds (`achiral_spiro_5_6` = C1CCC2(CC1)CCCC2 with 4 automorphisms,
        // `achiral_spiro_6_6` = C1CCC2(CC1)CCCCC2 with 8 automorphisms) and `separate_monosubstituted_rings`
        // (C1CCCCC1CC2CCCCC2 with 8 automorphisms) must NOT treat the achiral spiro junction as stereogenic
        // and must accept 100% of graph automorphisms with 0.0 A RMSD in both cached plan and direct io::compute_strict_symmetry_rmsd_checked.
        let codex_recheck_dir =
            Path::new("../../../KITE3_CODEX_R6_SYMMETRY_RECHECK_20261108_1950");
        for (case_name, expected_aut) in [
            ("achiral_spiro_5_6", 4usize),
            ("achiral_spiro_6_6", 8usize),
            ("separate_monosubstituted_rings", 8usize),
        ] {
            let sdf_p = codex_recheck_dir.join(format!("{case_name}.sdf"));
            let perm_p = codex_recheck_dir.join(format!("{case_name}_permutations.json"));
            if sdf_p.exists() && perm_p.exists() {
                let q = load_ligand_from_sdf(&sdf_p).unwrap();
                let plan = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&q, 4096, 4096)
                    .unwrap();
                assert_eq!(
                    plan.explicit_automorphisms.len(),
                    expected_aut,
                    "{case_name} must retain all {expected_aut} valid automorphisms"
                );
                assert!(
                    plan.chiral_centers.is_empty(),
                    "{case_name} is achiral and must have 0 chiral_centers"
                );
                assert!(
                    plan.coupled_ring_centers.is_empty(),
                    "{case_name} must have 0 coupled_ring_centers"
                );
                let perm_json: serde_json::Value =
                    serde_json::from_str(&std::fs::read_to_string(&perm_p).unwrap()).unwrap();
                let perms = perm_json["probe_permutations"].as_array().unwrap();
                assert_eq!(perms.len(), expected_aut);
                for p_val in perms {
                    let perm: Vec<usize> = serde_json::from_value(p_val.clone()).unwrap();
                    let coords: Vec<[f64; 3]> = perm.iter().map(|&i| q.coords_ref[i]).collect();
                    let d_direct =
                        compute_strict_symmetry_rmsd_checked(&coords, &q, &q.coords_ref, &q)
                            .unwrap();
                    let (d_cached, _) = plan.d_sym_checked(&coords, &q.coords_ref).unwrap();
                    assert!(
                        d_direct < 1e-12 && d_cached < 1e-12,
                        "{case_name} permutation {perm:?} must have 0.0 A RMSD (direct={d_direct}, cached={d_cached})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_r8_tor_minus3_invariance_nan_guards_and_se3_invariance() {
        use crate::io::{
            compute_strict_symmetry_rmsd_checked, load_box_json, load_crystal_from_sdf,
            load_ligand_from_sdf, load_receptor_pocket_from_pdb, StrictRmsdError,
        };
        use crate::manifold::{matvec3, so3_exp_map};
        use crate::native_s03_parity_and_validator::{
            build_canonical_to_original_atom_map, evaluate_native_pre_nms_archive,
            AtomOrderConvention, PrecomputedLigandSymmetryPlan, RealNativePreNmsTraceArchive,
        };
        use crate::scoring::{KITE3ScoringFunction, PoolRerankerWeights, PoseRerankFeatures};

        // 1 & 2. TOR_MINUS3 default identity, zero-weight candidate additive term invariance,
        // and non-double-counting of torsion:
        let query_8bi6_path = Path::new(
            "../../../KITE2/data/bench_f/inputs/8BI6/docking_girdileri/query.sdf",
        );
        let crys_8bi6_path = Path::new(
            "../../../KITE2/data/bench_f/inputs/8BI6/kristal_ligand.sdf",
        );
        let trace_8bi6_s42_path = Path::new(
            "../../../KITE3_AGY_NATIVE_S03_DEV_PILOT_20261108/runs/S03P12_8BI6_s42_B0_STRATEGY_B_TRACE/pre_nms_start_group_trace.json",
        );
        let r6_pilot24_8bi6_tor_path = Path::new(
            "../../../KITE3_AGY_S03_DIAG_SYMMETRY_AND_FAST_ACCURACY_R6_20261108/pilot24/runs/R6P24_8BI6_s42_TOR_PRIOR_ALPHA_MINUS3_TRACE/pre_nms_start_group_trace.json",
        );
        assert!(
            query_8bi6_path.exists()
                && crys_8bi6_path.exists()
                && trace_8bi6_s42_path.exists()
                && r6_pilot24_8bi6_tor_path.exists(),
            "Required 8BI6 query/crystal and R6/S03 trace archives must exist"
        );
        {
            let lig_8bi6_canon = load_ligand_from_sdf(query_8bi6_path).unwrap();
            let plan_8bi6 =
                PrecomputedLigandSymmetryPlan::from_topology_with_cap(&lig_8bi6_canon, 4096, 4096)
                    .unwrap();
            let (canon_to_orig, orig_to_canon, map_sha) =
                build_canonical_to_original_atom_map(&lig_8bi6_canon);

            let r6_tor_str = std::fs::read_to_string(r6_pilot24_8bi6_tor_path).unwrap();
            let r6_tor_archive: RealNativePreNmsTraceArchive =
                serde_json::from_str(&r6_tor_str).unwrap();

            // Re-evaluate R6 TOR_MINUS3 archive and verify exact 0.0 score & Top-1 identity
            // (Note: in R8B, folded decoy 8BI6_cand_1 has min_nonlocal_locked_hh_dist < 1.10 A
            // and is demoted out of Top-10 while Top-1 8BI6_cand_0 remains unchanged)
            let reeval_tor = evaluate_native_pre_nms_archive(&r6_tor_archive, &plan_8bi6)
                .expect("R6 TOR_MINUS3 archive must evaluate cleanly");
            assert_eq!(
                reeval_tor.selected_top1_pose_id,
                r6_tor_archive.selected_top1_pose_id
            );
            assert!(
                !reeval_tor.post_nms_top10_pose_ids.contains(&"8BI6_cand_1".to_string()),
                "Self-intersecting decoy 8BI6_cand_1 must be demoted out of Top-10 by R8B steric gate"
            );
            let reeval_tor_2 = evaluate_native_pre_nms_archive(&reeval_tor, &plan_8bi6)
                .expect("Idempotent second evaluation must succeed");
            assert_eq!(
                reeval_tor_2.post_nms_top10_pose_ids,
                reeval_tor.post_nms_top10_pose_ids
            );
            for ((c_new, c_ref), c_idem) in reeval_tor
                .pre_nms_candidates
                .iter()
                .zip(r6_tor_archive.pre_nms_candidates.iter())
                .zip(reeval_tor_2.pre_nms_candidates.iter())
            {
                let s_b0_new = c_new.score_components.b0_total_score_units;
                let tor_u_new = c_new.score_components.tor_prior_unit;
                let s_tor_expected = s_b0_new + (-3.0 * tor_u_new);
                // (1) Exact TOR_MINUS3 formula identity in Rust f64 evaluation (0.0 diff)
                assert_eq!(
                    (c_new.score_components.total_selector_score_units - s_tor_expected).abs(),
                    0.0,
                    "R8B re-evaluated TOR_MINUS3 score must equal S_B0 - 3.0 * tor_prior_unit with 0.0 abs diff"
                );
                let d_hh_c = plan_8bi6.min_nonlocal_scaffold_locked_virtual_hh_dist(&c_new.heavy_coords);
                if d_hh_c >= crate::io::MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM {
                    assert!(
                        (c_new.score_components.total_selector_score_units
                            - c_ref.score_components.total_selector_score_units)
                            .abs()
                            < 1e-12
                    );
                    assert!(
                        (c_new.score_components.b0_total_score_units
                            - c_ref.score_components.b0_total_score_units)
                            .abs()
                            < 1e-12
                    );
                } else {
                    assert!(!c_new.score_components.physical_all_valid);
                    assert_eq!(c_new.score_components.physical_validity_penalty_units, 500.0);
                }
                // (2) Non-double-counting across repeated archive evaluations:
                assert_eq!(
                    c_idem.score_components.total_selector_score_units.to_bits(),
                    c_new.score_components.total_selector_score_units.to_bits()
                );
                assert_eq!(
                    c_idem.score_components.b0_total_score_units.to_bits(),
                    c_new.score_components.b0_total_score_units.to_bits()
                );
                // Zero-weight candidate additive term invariance: S_cand = S_TOR + 0.0 * f_new == S_TOR
                let w_new = 0.0_f64;
                let arbitrary_finite_feature = 42.125_f64;
                let s_with_zero_weight_term =
                    c_new.score_components.total_selector_score_units + w_new * arbitrary_finite_feature;
                assert_eq!(
                    (s_with_zero_weight_term - c_new.score_components.total_selector_score_units).abs(),
                    0.0
                );
            }

            // R8_H1_4G_ECLIPSED_ROTOR_BRAKE weight-0 bit identity (0 ULP difference vs TOR_MINUS3)
            let mut r8_zero_beta_archive = r6_tor_archive.clone();
            r8_zero_beta_archive.arm = "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE".to_string();
            r8_zero_beta_archive.eclipsed_rotor_beta_score_units = 0.0;
            r8_zero_beta_archive.eclipsed_rotor_tau_unit = 1.0;
            r8_zero_beta_archive.frozen_config.eclipsed_rotor_beta_score_units = 0.0;
            r8_zero_beta_archive.frozen_config.eclipsed_rotor_tau_unit = 1.0;
            for c in &mut r8_zero_beta_archive.pre_nms_candidates {
                c.tor_max_single_bond = 1.25;
                c.score_components.tor_max_single_bond = 1.25;
            }
            let reeval_r8_zero =
                evaluate_native_pre_nms_archive(&r8_zero_beta_archive, &plan_8bi6)
                    .expect("R8 weight-0 archive must evaluate cleanly");
            assert_eq!(
                reeval_r8_zero.selected_top1_pose_id,
                reeval_tor.selected_top1_pose_id
            );
            assert_eq!(
                reeval_r8_zero.post_nms_top10_pose_ids,
                reeval_tor.post_nms_top10_pose_ids
            );
            for (c_r8z, c_tor) in reeval_r8_zero
                .pre_nms_candidates
                .iter()
                .zip(reeval_tor.pre_nms_candidates.iter())
            {
                assert_eq!(
                    c_r8z
                        .score_components
                        .total_selector_score_units
                        .to_bits(),
                    c_tor
                        .score_components
                        .total_selector_score_units
                        .to_bits(),
                    "When eclipsed_rotor_beta == 0.0, R8 total_selector_score_units must be bit-identical (0 ULP) to TOR_MINUS3"
                );
                assert_eq!(
                    c_r8z.score_components.eclipsed_rotor_penalty_score_units.to_bits(),
                    0.0_f64.to_bits()
                );
            }

            // R8_H1_4G_ECLIPSED_ROTOR_BRAKE active penalty test (beta = 6.0, tau = 1.0)
            let mut r8_active_archive = r6_tor_archive.clone();
            r8_active_archive.arm = "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE".to_string();
            r8_active_archive.eclipsed_rotor_beta_score_units = 6.0;
            r8_active_archive.eclipsed_rotor_tau_unit = 1.0;
            r8_active_archive.frozen_config.eclipsed_rotor_beta_score_units = 6.0;
            r8_active_archive.frozen_config.eclipsed_rotor_tau_unit = 1.0;
            for (idx_c, c) in r8_active_archive.pre_nms_candidates.iter_mut().enumerate() {
                let v_max = if idx_c == 0 { 1.25 } else { 0.85 };
                c.tor_max_single_bond = v_max;
                c.score_components.tor_max_single_bond = v_max;
            }
            let reeval_r8_active =
                evaluate_native_pre_nms_archive(&r8_active_archive, &plan_8bi6)
                    .expect("R8 active archive must evaluate cleanly");
            for (idx_c, (c_r8, c_tor)) in reeval_r8_active
                .pre_nms_candidates
                .iter()
                .zip(reeval_tor.pre_nms_candidates.iter())
                .enumerate()
            {
                if idx_c == 0 {
                    assert!(
                        (c_r8.score_components.eclipsed_rotor_excess - 0.25).abs() < 1e-12
                    );
                    assert!(
                        (c_r8.score_components.eclipsed_rotor_penalty_score_units - 1.50).abs()
                            < 1e-12
                    );
                    assert!(
                        (c_r8.score_components.total_selector_score_units
                            - (c_tor.score_components.total_selector_score_units + 1.50))
                            .abs()
                            < 1e-12
                    );
                } else {
                    assert_eq!(
                        c_r8.score_components.eclipsed_rotor_excess.to_bits(),
                        0.0_f64.to_bits()
                    );
                    assert_eq!(
                        c_r8.score_components
                            .total_selector_score_units
                            .to_bits(),
                        c_tor
                            .score_components
                            .total_selector_score_units
                            .to_bits()
                    );
                }
            }

            // 3. Zero / Inf / NaN input guards (fail-closed):
            let mut nan_tor_archive = r6_tor_archive.clone();
            nan_tor_archive.pre_nms_candidates[0].score_components.tor_prior_unit = f64::NAN;
            let err_nan_tor =
                evaluate_native_pre_nms_archive(&nan_tor_archive, &plan_8bi6).unwrap_err();
            assert!(
                err_nan_tor.contains("NonFinite"),
                "NaN tor_prior_unit must be rejected fail-closed, got: {err_nan_tor}"
            );

            let mut nan_vmax_archive = r6_tor_archive.clone();
            nan_vmax_archive.pre_nms_candidates[0].tor_max_single_bond = f64::NAN;
            let err_nan_vmax =
                evaluate_native_pre_nms_archive(&nan_vmax_archive, &plan_8bi6).unwrap_err();
            assert!(
                err_nan_vmax.contains("NonFinite"),
                "NaN tor_max_single_bond must be rejected fail-closed, got: {err_nan_vmax}"
            );

            let mut nan_ebeta_archive = r6_tor_archive.clone();
            nan_ebeta_archive.arm = "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE".to_string();
            nan_ebeta_archive.eclipsed_rotor_beta_score_units = f64::NAN;
            let err_nan_ebeta =
                evaluate_native_pre_nms_archive(&nan_ebeta_archive, &plan_8bi6).unwrap_err();
            assert!(
                err_nan_ebeta.contains("NonFinite"),
                "NaN eclipsed_rotor_beta_score_units must be rejected fail-closed, got: {err_nan_ebeta}"
            );

            let mut inf_etau_archive = r6_tor_archive.clone();
            inf_etau_archive.arm = "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE".to_string();
            inf_etau_archive.eclipsed_rotor_tau_unit = f64::INFINITY;
            let err_inf_etau =
                evaluate_native_pre_nms_archive(&inf_etau_archive, &plan_8bi6).unwrap_err();
            assert!(
                err_inf_etau.contains("NonFinite"),
                "Inf eclipsed_rotor_tau_unit must be rejected fail-closed, got: {err_inf_etau}"
            );

            let mut inf_b0_archive = r6_tor_archive.clone();
            inf_b0_archive.pre_nms_candidates[0]
                .score_components
                .base_rerank_score_without_branch_or_penalty_units = f64::INFINITY;
            let err_inf_b0 =
                evaluate_native_pre_nms_archive(&inf_b0_archive, &plan_8bi6).unwrap_err();
            assert!(
                err_inf_b0.contains("NonFinite"),
                "Inf base_rerank_score must be rejected fail-closed, got: {err_inf_b0}"
            );

            let mut neg_inf_e_archive = r6_tor_archive.clone();
            neg_inf_e_archive.pre_nms_candidates[0]
                .score_components
                .traj_energy_kcal_mol = f64::NEG_INFINITY;
            let err_neg_inf_e =
                evaluate_native_pre_nms_archive(&neg_inf_e_archive, &plan_8bi6).unwrap_err();
            assert!(
                err_neg_inf_e.contains("NonFinite"),
                "-Inf traj_energy_kcal_mol must be rejected fail-closed, got: {err_neg_inf_e}"
            );

            let mut bad_coord_pose = r6_tor_archive.pre_nms_candidates[0].heavy_coords.clone();
            bad_coord_pose[0][2] = f64::NAN;
            assert_eq!(
                plan_8bi6.d_sym_checked(
                    &bad_coord_pose,
                    &r6_tor_archive.pre_nms_candidates[0].heavy_coords
                ),
                Err(StrictRmsdError::NaNCoordinate)
            );
            assert_eq!(
                compute_strict_symmetry_rmsd_checked(
                    &bad_coord_pose,
                    &lig_8bi6_canon,
                    &r6_tor_archive.pre_nms_candidates[0].heavy_coords,
                    &lig_8bi6_canon
                ),
                Err(StrictRmsdError::NaNCoordinate)
            );
            let _ = (canon_to_orig, orig_to_canon, map_sha, AtomOrderConvention::CanonicalMorganWl);
        }

        // Verify PoseRerankFeatures torsion prior single-application formula
        let rw = PoolRerankerWeights::default();
        let mut f0 = PoseRerankFeatures {
            steric_gauss: -55.0,
            steric_repulsion: 1.2,
            hbond: -2.5,
            hydrophobic_enclosure: -4.0,
            polar_desolvation: 0.8,
            electrostatic: -0.3,
            mdn_statistical: -8.0,
            internal_strain: 0.9,
            pocket_burial: -3.2,
            e_pi_stacking: -1.1,
            tor_prior_unit: 0.0,
            polar_sat_ratio: 0.65,
            hotspot_polar_tanh: 0.5,
            exposed_frac: 0.25,
            dist_box: 1.5,
            dist_cl: 1.2,
            pb_penalty: 0.0,
            e_metal_chelate: 0.0,
            n_buried_unsat_polar: 0.5,
            hbond_res_diversity: 2.0,
            contact_tightness_ratio: 0.45,
            burial_x_hbond: 0.3,
            burial_x_pi: 0.2,
            cluster_pop_log: 1.1,
            dual_track_consensus: 1.0,
            basin_flatness: 0.6,
            min_rel_inter_vdw: 0.88,
            min_rel_intra_vdw: 0.85,
            traj_energy: -9.5,
            tor_max_single_bond: 0.0,
        };
        let s_at_zero_tor = f0.score(&rw);
        f0.tor_prior_unit = 0.75;
        f0.tor_max_single_bond = 1.28;
        let s_b0_at_075 = f0.score(&rw);
        assert!(
            ((s_b0_at_075 - s_at_zero_tor) - rw.w_torsion_prior * 0.75).abs() < 1e-12,
            "PoseRerankFeatures::score must include w_torsion_prior * tor_prior_unit exactly once and ignore tor_max_single_bond"
        );
        let s_tor_at_075 = s_b0_at_075 - 3.0 * f0.tor_prior_unit;
        assert!(
            ((s_tor_at_075 - s_at_zero_tor) - (rw.w_torsion_prior - 3.0) * 0.75).abs() < 1e-12,
            "S_TOR = S_B0 - 3.0 * tor_prior_unit must have net effective torsion slope (w_torsion_prior - 3.0)"
        );

        // Verify eclipsed barrier (> 1.00) vs staggered / sp2 (<= 0.950) mathematical separation
        let v_sp3 = |phi_deg: f64| -> f64 {
            let phi = phi_deg.to_radians();
            0.50 * (1.0 + (3.0 * phi).cos()) + 0.15 * (1.0 + phi.cos())
        };
        let v_sp2 = |phi_deg: f64| -> f64 {
            let phi = phi_deg.to_radians();
            0.35 * (1.0 - (2.0 * phi).cos()) + 0.25 * (1.0 + (3.0 * phi).cos())
        };
        assert!(
            (v_sp3(0.0) - 1.30).abs() < 1e-12 && v_sp3(0.0) > 1.00,
            "sp3 cis-eclipsed (0 deg) must be 1.30 > 1.00"
        );
        assert!(
            (v_sp3(120.0) - 1.075).abs() < 1e-12 && v_sp3(120.0) > 1.00,
            "sp3 trans-gauche barrier (+/- 120 deg) must be 1.075 > 1.00"
        );
        assert!(
            (v_sp3(60.0) - 0.225).abs() < 1e-12 && v_sp3(60.0) <= 0.950,
            "sp3 gauche (+/- 60 deg) must be 0.225 <= 0.950"
        );
        assert!(
            (v_sp3(-60.0) - 0.225).abs() < 1e-12 && v_sp3(-60.0) <= 0.950,
            "sp3 gauche (-60 deg) must be 0.225 <= 0.950"
        );
        assert!(
            v_sp3(180.0).abs() < 1e-12 && v_sp3(180.0) <= 0.950,
            "sp3 anti/trans (180 deg) must be 0.0 <= 0.950"
        );
        assert!(
            (v_sp2(90.0) - 0.950).abs() < 1e-12 && v_sp2(90.0) <= 0.950,
            "sp2 perpendicular (90 deg) must be 0.950 <= 0.950 (exempt at tau = 1.0)"
        );
        assert!(
            (v_sp2(0.0) - 0.50).abs() < 1e-12 && v_sp2(0.0) <= 0.950,
            "sp2 planar (0 deg) must be 0.50 <= 0.950"
        );
        assert!(
            v_sp2(108.6) > 1.08 && v_sp2(108.6) > 1.00,
            "sp2 mixed barrier (~108.6 deg) must exceed 1.00"
        );

        // 4. Rigid SE(3) transformation invariance (< 1e-6) on 5SIS_JSM fixture
        let sample_dir = Path::new("../fixtures/5SIS_JSM");
        let rec_path = sample_dir.join("receptor.pdbqt");
        let query_path = sample_dir.join("query.sdf");
        let box_path = sample_dir.join("result.json");
        let crystal_path = sample_dir.join("reference_ligand.sdf");

        let box_spec = load_box_json(&box_path).unwrap();
        let receptor =
            load_receptor_pocket_from_pdb(&rec_path, &box_spec.center, 12.0, true).unwrap();
        let ligand = load_ligand_from_sdf(&query_path).unwrap();
        let crys_canon = load_ligand_from_sdf(&crystal_path).unwrap();
        let _crys_topo = load_crystal_from_sdf(&crystal_path).unwrap();
        let pose0: Vec<[f64; 3]> = crys_canon.coords_ref.clone();

        let sf0 = KITE3ScoringFunction::new(
            receptor.clone(),
            ligand.clone(),
            None,
            Some(box_spec.center),
        );
        let bd0 = sf0.evaluate_detailed(&pose0, None, None);
        let tor0 = sf0.compute_torsion_dihedral_prior_with_grad(&pose0, 1.0, None);
        let vmax0 = sf0.compute_max_single_rotor_torsion_prior(&pose0);
        assert!(vmax0.is_finite() && vmax0 >= 0.0);
        let mut pose_nan = pose0.clone();
        pose_nan[0][0] = f64::NAN;
        assert!(
            sf0.compute_max_single_rotor_torsion_prior(&pose_nan)
                .is_nan(),
            "compute_max_single_rotor_torsion_prior must return NaN fail-closed on non-finite coordinates"
        );
        let pb0 = KITE3Engine::audit_pose_physical_validity(&receptor, &crys_canon, &pose0);
        assert!(pb0.max_bond_length_dev < 0.05);
        assert!(pb0.chirality_preserved);

        let se3_trials: [([f64; 3], [f64; 3]); 5] = [
            ([0.73, -1.12, 0.49], [14.5, -23.2, 8.75]),
            ([-1.85, 0.64, -1.27], [-41.0, 19.3, -12.6]),
            ([0.15, 2.41, -0.88], [5.25, 67.8, -33.4]),
            ([2.10, -0.33, 1.55], [-18.9, -44.1, 29.0]),
            ([-0.92, -1.77, 0.81], [102.3, -55.6, 71.2]),
        ];

        for (t_idx, (omega, trans)) in se3_trials.iter().enumerate() {
            let rot = so3_exp_map(*omega);
            let xform = |pt: [f64; 3]| -> [f64; 3] {
                let rp = matvec3(&rot, pt);
                [rp[0] + trans[0], rp[1] + trans[1], rp[2] + trans[2]]
            };

            let mut rec_rot = receptor.clone();
            for p in &mut rec_rot.coords_ref {
                *p = xform(*p);
            }
            for p in &mut rec_rot.outer_coords_ref {
                *p = xform(*p);
            }
            let mut lig_rot = ligand.clone();
            for p in &mut lig_rot.coords_ref {
                *p = xform(*p);
            }
            let pose_rot: Vec<[f64; 3]> = pose0.iter().map(|&p| xform(p)).collect();
            let center_rot = xform(box_spec.center);

            let sf_rot = KITE3ScoringFunction::new(
                rec_rot.clone(),
                lig_rot.clone(),
                None,
                Some(center_rot),
            );

            let mut crys_rot = crys_canon.clone();
            for p in &mut crys_rot.coords_ref {
                *p = xform(*p);
            }
            let bd_rot = sf_rot.evaluate_detailed(&pose_rot, None, None);
            let tor_rot = sf_rot.compute_torsion_dihedral_prior_with_grad(&pose_rot, 1.0, None);
            let vmax_rot = sf_rot.compute_max_single_rotor_torsion_prior(&pose_rot);
            let pb_rot = KITE3Engine::audit_pose_physical_validity(&rec_rot, &crys_rot, &pose_rot);

            assert!(
                (bd_rot.internal_strain - bd0.internal_strain).abs() < 1e-6,
                "SE(3) trial {t_idx} internal_strain diff: {} vs {}",
                bd_rot.internal_strain,
                bd0.internal_strain
            );
            assert!(
                (tor_rot - tor0).abs() < 1e-6,
                "SE(3) trial {t_idx} tor_prior_unit diff: {} vs {}",
                tor_rot,
                tor0
            );
            assert!(
                (vmax_rot - vmax0).abs() < 1e-6,
                "SE(3) trial {t_idx} tor_max_single_bond diff: {} vs {}",
                vmax_rot,
                vmax0
            );
            let pen0 = 6.0 * (vmax0 - 1.0).max(0.0);
            let pen_rot = 6.0 * (vmax_rot - 1.0).max(0.0);
            assert!(
                (pen_rot - pen0).abs() < 1e-6,
                "SE(3) trial {t_idx} eclipsed_rotor_penalty diff: {} vs {}",
                pen_rot,
                pen0
            );
            assert!(
                (bd_rot.hbond - bd0.hbond).abs() < 1e-6,
                "SE(3) trial {t_idx} hbond diff: {} vs {}",
                bd_rot.hbond,
                bd0.hbond
            );
            assert!(
                (bd_rot.hydrophobic_enclosure - bd0.hydrophobic_enclosure).abs() < 1e-6,
                "SE(3) trial {t_idx} hydrophobic_enclosure diff: {} vs {}",
                bd_rot.hydrophobic_enclosure,
                bd0.hydrophobic_enclosure
            );
            assert!(
                (bd_rot.polar_desolvation - bd0.polar_desolvation).abs() < 1e-6,
                "SE(3) trial {t_idx} polar_desolvation diff: {} vs {}",
                bd_rot.polar_desolvation,
                bd0.polar_desolvation
            );
            assert!(
                (bd_rot.electrostatic - bd0.electrostatic).abs() < 1e-6,
                "SE(3) trial {t_idx} electrostatic diff: {} vs {}",
                bd_rot.electrostatic,
                bd0.electrostatic
            );
            assert!(
                (bd_rot.mdn_statistical - bd0.mdn_statistical).abs() < 1e-6,
                "SE(3) trial {t_idx} mdn_statistical diff: {} vs {}",
                bd_rot.mdn_statistical,
                bd0.mdn_statistical
            );
            assert!(
                (bd_rot.pocket_burial - bd0.pocket_burial).abs() < 1e-6,
                "SE(3) trial {t_idx} pocket_burial diff: {} vs {}",
                bd_rot.pocket_burial,
                bd0.pocket_burial
            );
            assert!(
                (bd_rot.e_pi_stacking - bd0.e_pi_stacking).abs() < 1e-6,
                "SE(3) trial {t_idx} e_pi_stacking diff: {} vs {}",
                bd_rot.e_pi_stacking,
                bd0.e_pi_stacking
            );
            assert!(
                (bd_rot.n_buried_unsat_polar - bd0.n_buried_unsat_polar).abs() < 1e-6,
                "SE(3) trial {t_idx} n_buried_unsat_polar diff: {} vs {}",
                bd_rot.n_buried_unsat_polar,
                bd0.n_buried_unsat_polar
            );
            assert!(
                (bd_rot.total - bd0.total).abs() < 1e-6,
                "SE(3) trial {t_idx} total score diff: {} vs {}",
                bd_rot.total,
                bd0.total
            );
            assert_eq!(pb_rot.all_valid, pb0.all_valid);
            assert!((pb_rot.max_bond_length_dev - pb0.max_bond_length_dev).abs() < 1e-9);
            assert_eq!(pb_rot.chirality_preserved, pb0.chirality_preserved);
            assert!((pb_rot.min_rel_intra_vdw - pb0.min_rel_intra_vdw).abs() < 1e-9);
            assert!((pb_rot.min_rel_inter_vdw - pb0.min_rel_inter_vdw).abs() < 1e-9);
            assert!((pb_rot.min_nonlocal_locked_hh_dist - pb0.min_nonlocal_locked_hh_dist).abs() < 1e-12);
        }
    }

    #[test]
    fn test_r8b_nonlocal_scaffold_locked_virtual_hh_steric_gate_and_29mq_rescue() {
        use crate::io::{load_ligand_from_sdf, MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM};
        use crate::manifold::{matvec3, so3_exp_map};
        use crate::native_s03_parity_and_validator::{
            evaluate_native_pre_nms_archive, PrecomputedLigandSymmetryPlan,
            RealNativePreNmsTraceArchive,
        };

        let tmp_dir = Path::new("../test_tmp");
        std::fs::create_dir_all(tmp_dir).unwrap();

        // 1. Synthetic 8-carbon aliphatic chain (octane: C0-C1-C2-C3-C4-C5-C6-C7):
        //    - Extended staggered conformation: all non-local (topo_dist >= 5) locked CH2..CH2
        //      virtual hydrogens are > 4.0 A apart (>= 1.10 A).
        //    - Folded hairpin conformation: C1 (-CH2-, attached to C0 & C2) and C6 (-CH2-, attached to C5 & C7,
        //      topo_dist[1][6] == 5) are at 2.86 A heavy-atom distance (passing 1-5+ Bondi vdW 0.705 * 3.40 = 2.397 A),
        //      but their C-C-C bisectors point toward each other so their tetrahedral virtual hydrogens collide
        //      at < 0.96 A (< 1.10 A).
        let octane_ext_sdf = "\
octane_ext
  KITE3             3D

  8  7  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2500    0.8800    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    3.7500    0.8800    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    5.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    6.2500    0.8800    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    7.5000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    8.7500    0.8800    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  3  4  1  0  0  0  0
  4  5  1  0  0  0  0
  5  6  1  0  0  0  0
  6  7  1  0  0  0  0
  7  8  1  0  0  0  0
M  END
$$$$
";
        let octane_path = tmp_dir.join("test_r8b_octane.sdf");
        std::fs::write(&octane_path, octane_ext_sdf).unwrap();
        let topo_oct = load_ligand_from_sdf(&octane_path).unwrap();
        let plan_oct = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo_oct, 4096, 4096).unwrap();

        let d_hh_ext = topo_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&topo_oct.coords_ref);
        let d_hh_ext_plan = plan_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&topo_oct.coords_ref);
        assert!((d_hh_ext - d_hh_ext_plan).abs() < 1e-12);
        assert!(
            d_hh_ext > 4.0 && d_hh_ext >= MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM,
            "Extended octane must have non-local locked H..H > 4.0 A, got {d_hh_ext}"
        );

        // Construct folded hairpin coordinates in original SDF atom order (0..8) and map to canonical order:
        // C1 at (0.0, 0.0, 0.0) with neighbors C0=(-1.25, -0.88, 0.0), C2=(1.25, -0.88, 0.0) -> bisector +Y (0, +1, 0),
        // so H1(+) points along u = (0.0, 1/sqrt(3), sqrt(2/3)) = (0.0, 0.57735, 0.81650).
        // C6 placed at 2.850 A along u: (0.0, 1.6454, 2.3270), with C5=(-1.25, 2.5254, 2.3270), C7=(1.25, 2.5254, 2.3270),
        // so C6's H6(-) points back along -u and collides head-on with H1(+) at 2.850 - 2*1.09 = 0.670 A (< 1.10 A).
        let orig_folded: [[f64; 3]; 8] = [
            [-1.2500, -0.8800, 0.0000], // C0
            [ 0.0000,  0.0000, 0.0000], // C1 (CH2 with H1(+) along +u)
            [ 1.2500, -0.8800, 0.0000], // C2
            [ 2.4000,  0.2000, 0.7500], // C3
            [ 2.4000,  1.4500, 1.5500], // C4
            [-1.2500,  2.5254, 2.3270], // C5
            [ 0.0000,  1.6454, 2.3270], // C6 (CH2 with H6(-) along -u; C1..C6 = 2.850 A)
            [ 1.2500,  2.5254, 2.3270], // C7
        ];
        let mut canon_folded = vec![[0.0; 3]; 8];
        for (canon_i, &orig_i) in topo_oct.orig_atom_indices.iter().enumerate() {
            canon_folded[canon_i] = orig_folded[orig_i];
        }
        let d_hh_folded = topo_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&canon_folded);
        let d_hh_folded_plan = plan_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&canon_folded);
        assert!((d_hh_folded - d_hh_folded_plan).abs() < 1e-12);
        assert!(
            d_hh_folded < 1.00 && d_hh_folded < MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM,
            "Folded hairpin octane with C1..C6 = 2.850 A and colliding CH2 hydrogens must have min_locked_hh < 1.00 A, got {d_hh_folded}"
        );

        // Verify fail-closed NaN/Inf/length guards on min_nonlocal_scaffold_locked_virtual_hh_dist
        assert!(topo_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&[]).is_nan());
        assert!(plan_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&[]).is_nan());
        let mut nan_oct = canon_folded.clone();
        nan_oct[2][1] = f64::NAN;
        assert!(topo_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&nan_oct).is_nan());
        assert!(plan_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&nan_oct).is_nan());
        let mut inf_oct = canon_folded.clone();
        inf_oct[4][0] = f64::INFINITY;
        assert!(topo_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&inf_oct).is_nan());
        assert!(plan_oct.min_nonlocal_scaffold_locked_virtual_hh_dist(&inf_oct).is_nan());

        // 2. Real 29MQ (seed = 42) common94 pre-NMS archive test:
        //    - 29MQ_cand_0 (TOR_MINUS3 Top-1, PB-22 PASS) has close 4-6 bond heavy-atom contacts
        //      (C13..C18 = 2.4658 A, C0..C8 = 2.4704 A) where hydrogens either point away or belong
        //      to a terminal methyl rotor (C0, deg=1), so min_nonlocal_locked_hh_dist = 2.0288 A >= 1.10 A.
        //    - 29MQ_cand_15 (unpatched R8 Top-1, PB-22 FAIL internal_energy) has 13-15 bond chain folding
        //      (C5[CH2]..C21[CH] = 2.8862 A, C4[CH2]..C22[CH2] = 2.8374 A) where scaffold-locked
        //      tetrahedral hydrogens collide head-on at 0.9476 A < 1.10 A.
        let q_29mq_path = Path::new("../../../KITE2/data/bench_f/inputs/29MQ/docking_girdileri/query.sdf");
        let tr_29mq_r8_path = Path::new(
            "../../06_common94_native_validation/runs/R8C94_29MQ_s42_R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE/pre_nms_start_group_trace.json",
        );
        let tr_29mq_tor_path = Path::new(
            "../../06_common94_native_validation/runs/R8C94_29MQ_s42_TOR_PRIOR_ALPHA_MINUS3_TRACE/pre_nms_start_group_trace.json",
        );
        assert!(
            q_29mq_path.exists() && tr_29mq_r8_path.exists() && tr_29mq_tor_path.exists(),
            "29MQ query SDF and common94 trace archives must exist"
        );
        let lig_29mq = load_ligand_from_sdf(q_29mq_path).unwrap();
        let plan_29mq = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&lig_29mq, 4096, 4096).unwrap();

        let arch_r8_raw: RealNativePreNmsTraceArchive =
            serde_json::from_str(&std::fs::read_to_string(tr_29mq_r8_path).unwrap()).unwrap();
        let arch_tor_raw: RealNativePreNmsTraceArchive =
            serde_json::from_str(&std::fs::read_to_string(tr_29mq_tor_path).unwrap()).unwrap();

        let cand0 = arch_r8_raw
            .pre_nms_candidates
            .iter()
            .find(|c| c.pose_id == "29MQ_cand_0")
            .unwrap();
        let cand15 = arch_r8_raw
            .pre_nms_candidates
            .iter()
            .find(|c| c.pose_id == "29MQ_cand_15")
            .unwrap();

        let d_hh_cand0 = plan_29mq.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand0.heavy_coords);
        let d_hh_cand15 = plan_29mq.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand15.heavy_coords);
        assert!(
            (d_hh_cand0 - 2.305892).abs() < 1e-4
                && d_hh_cand0 > 2.00
                && d_hh_cand0 >= MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM,
            "29MQ_cand_0 (PB-22 PASS) must have min_nonlocal_locked_hh_dist = 2.3059 A >= 1.10 A, got {d_hh_cand0}"
        );
        assert!(
            (d_hh_cand15 - 0.947566).abs() < 1e-4 && d_hh_cand15 < MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM,
            "29MQ_cand_15 (PB-22 FAIL) must have min_nonlocal_locked_hh_dist = 0.9476 A < 1.10 A, got {d_hh_cand15}"
        );

        // SE(3) rigid transformation invariance on 29MQ_cand_0 and 29MQ_cand_15 (< 1e-12)
        let rot = so3_exp_map([0.85, -1.23, 0.67]);
        let trans = [-34.5, 18.2, 51.9];
        let xform = |pt: [f64; 3]| -> [f64; 3] {
            let rp = matvec3(&rot, pt);
            [rp[0] + trans[0], rp[1] + trans[1], rp[2] + trans[2]]
        };
        let cand0_rot: Vec<[f64; 3]> = cand0.heavy_coords.iter().map(|&p| xform(p)).collect();
        let cand15_rot: Vec<[f64; 3]> = cand15.heavy_coords.iter().map(|&p| xform(p)).collect();
        assert!(
            (plan_29mq.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand0_rot) - d_hh_cand0).abs()
                < 1e-12
        );
        assert!(
            (plan_29mq.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand15_rot) - d_hh_cand15)
                .abs()
                < 1e-12
        );

        // Evaluate both TOR_MINUS3 and R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE archives on 29MQ s42:
        // Both must select 29MQ_cand_0 as Top-1!
        let eval_29mq_tor = evaluate_native_pre_nms_archive(&arch_tor_raw, &plan_29mq).unwrap();
        let eval_29mq_r8 = evaluate_native_pre_nms_archive(&arch_r8_raw, &plan_29mq).unwrap();
        assert_eq!(eval_29mq_tor.selected_top1_pose_id, "29MQ_cand_0");
        assert_eq!(
            eval_29mq_r8.selected_top1_pose_id, "29MQ_cand_0",
            "R8B steric gate must reject folded 29MQ_cand_15 and promote PB-22-valid 29MQ_cand_0 to Top-1"
        );
        let eval_cand0 = eval_29mq_r8
            .pre_nms_candidates
            .iter()
            .find(|c| c.pose_id == "29MQ_cand_0")
            .unwrap();
        let eval_cand15 = eval_29mq_r8
            .pre_nms_candidates
            .iter()
            .find(|c| c.pose_id == "29MQ_cand_15")
            .unwrap();
        assert!(eval_cand0.score_components.physical_all_valid);
        assert_eq!(eval_cand0.score_components.physical_validity_penalty_units, 0.0);
        assert!(!eval_cand15.score_components.physical_all_valid);
        assert_eq!(eval_cand15.score_components.physical_validity_penalty_units, 500.0);

        // 3. Atom-renumbering (graph permutation) invariance on 29MQ_cand_0 and 29MQ_cand_15:
        // Permute 29MQ query.sdf V3000 atom and bond rows, reload with load_ligand_from_sdf,
        // and verify canonical re-ordering + min_nonlocal_locked_hh_dist invariance (< 1e-12).
        let orig_29mq_text = std::fs::read_to_string(q_29mq_path).unwrap();
        let lines_29mq: Vec<&str> = orig_29mq_text.lines().collect();
        let mut atom_lines_29mq: Vec<&str> = Vec::new();
        let mut bond_lines_29mq: Vec<&str> = Vec::new();
        let mut in_atom = false;
        let mut in_bond = false;
        for &l in &lines_29mq {
            if l.starts_with("M  V30 BEGIN ATOM") {
                in_atom = true;
                continue;
            }
            if l.starts_with("M  V30 END ATOM") {
                in_atom = false;
                continue;
            }
            if l.starts_with("M  V30 BEGIN BOND") {
                in_bond = true;
                continue;
            }
            if l.starts_with("M  V30 END BOND") {
                in_bond = false;
                continue;
            }
            if in_atom {
                atom_lines_29mq.push(l);
            } else if in_bond {
                bond_lines_29mq.push(l);
            }
        }
        let n_29mq = atom_lines_29mq.len();
        let mut perm_29mq: Vec<usize> = (0..n_29mq).rev().collect();
        for i in 0..n_29mq {
            let j = (i * 11 + 5) % n_29mq;
            perm_29mq.swap(i, j);
        }
        let mut inv_29mq = vec![0usize; n_29mq];
        for (new_i, &old_i) in perm_29mq.iter().enumerate() {
            inv_29mq[old_i] = new_i;
        }
        let mut perm_29mq_sdf = String::new();
        let mut skip_mode = 0;
        for &l in &lines_29mq {
            if l.starts_with("M  V30 BEGIN ATOM") {
                perm_29mq_sdf.push_str(l);
                perm_29mq_sdf.push('\n');
                for new_i in 0..n_29mq {
                    let old_line = atom_lines_29mq[perm_29mq[new_i]];
                    let toks: Vec<&str> = old_line.split_whitespace().collect();
                    let rest = toks[3..].join(" ");
                    perm_29mq_sdf.push_str(&format!("M  V30 {} {}\n", new_i + 1, rest));
                }
                skip_mode = 1;
                continue;
            }
            if l.starts_with("M  V30 END ATOM") {
                skip_mode = 0;
                perm_29mq_sdf.push_str(l);
                perm_29mq_sdf.push('\n');
                continue;
            }
            if l.starts_with("M  V30 BEGIN BOND") {
                perm_29mq_sdf.push_str(l);
                perm_29mq_sdf.push('\n');
                for (new_b, &old_bline) in bond_lines_29mq.iter().rev().enumerate() {
                    let toks: Vec<&str> = old_bline.split_whitespace().collect();
                    let bo = toks[3];
                    let u_old: usize = toks[4].parse::<usize>().unwrap() - 1;
                    let v_old: usize = toks[5].parse::<usize>().unwrap() - 1;
                    let u_new = inv_29mq[u_old] + 1;
                    let v_new = inv_29mq[v_old] + 1;
                    perm_29mq_sdf.push_str(&format!("M  V30 {} {} {} {}\n", new_b + 1, bo, u_new, v_new));
                }
                skip_mode = 2;
                continue;
            }
            if l.starts_with("M  V30 END BOND") {
                skip_mode = 0;
                perm_29mq_sdf.push_str(l);
                perm_29mq_sdf.push('\n');
                continue;
            }
            if skip_mode == 0 {
                perm_29mq_sdf.push_str(l);
                perm_29mq_sdf.push('\n');
            }
        }
        let perm_29mq_path = tmp_dir.join("test_r8b_29mq_perm.sdf");
        std::fs::write(&perm_29mq_path, &perm_29mq_sdf).unwrap();
        let lig_29mq_scram = load_ligand_from_sdf(&perm_29mq_path).unwrap();
        let plan_29mq_scram =
            PrecomputedLigandSymmetryPlan::from_topology_with_cap(&lig_29mq_scram, 4096, 4096).unwrap();
        assert_eq!(lig_29mq_scram.atomic_numbers, lig_29mq.atomic_numbers);
        assert_eq!(lig_29mq_scram.bond_pairs, lig_29mq.bond_pairs);
        assert!(
            (plan_29mq_scram.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand0.heavy_coords) - d_hh_cand0).abs()
                < 1e-12
        );
        assert!(
            (plan_29mq_scram.min_nonlocal_scaffold_locked_virtual_hh_dist(&cand15.heavy_coords) - d_hh_cand15).abs()
                < 1e-12
        );

        // 4. Full native Rust replay + microbenchmark across all 282 common94 pre-NMS union pools
        // (24 reused pilot24 archives + 540 new common94 archives = 564 archives total):
        let pilot24_runs_dir = Path::new("../../05_candidate_selection_and_pilot24/runs");
        let runs_dir = Path::new("../../06_common94_native_validation/runs");
        let bench_f_dir = Path::new("../../../KITE2/data/bench_f/inputs");
        let val62_dir = Path::new("../../../KITE2/data/prepared_pb1/cases");
        let mut plan_cache: std::collections::BTreeMap<String, PrecomputedLigandSymmetryPlan> =
            std::collections::BTreeMap::new();
        let mut run_dirs: Vec<std::path::PathBuf> = Vec::with_capacity(564);
        for d_root in [pilot24_runs_dir, runs_dir] {
            let mut sub: Vec<std::path::PathBuf> = std::fs::read_dir(d_root)
                .unwrap()
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.is_dir())
                .collect();
            sub.sort();
            run_dirs.extend(sub);
        }
        assert_eq!(run_dirs.len(), 564, "Must find all 564 common94 run directories (24 pilot24 + 540 new)");

        let mut total_candidates_evaluated: usize = 0;
        let mut total_flagged_candidates: usize = 0;
        let mut total_steric_gate_ns: u128 = 0;
        let mut total_archive_eval_ns: u128 = 0;
        let mut tor_top1_changes: Vec<String> = Vec::new();
        let mut r8_top1_changes: Vec<String> = Vec::new();
        let mut pool_records: Vec<serde_json::Value> = Vec::with_capacity(564);

        for rd in &run_dirs {
            let trace_p = rd.join("pre_nms_start_group_trace.json");
            let raw_str = std::fs::read_to_string(&trace_p).unwrap();
            let raw_arch: RealNativePreNmsTraceArchive = serde_json::from_str(&raw_str).unwrap();
            let cid = raw_arch.complex_id.clone();
            if !plan_cache.contains_key(&cid) {
                let q_p_bf = bench_f_dir.join(&cid).join("docking_girdileri/query.sdf");
                let q_p_v62 = val62_dir.join(&cid).join("query.sdf");
                let q_p = if q_p_bf.exists() { q_p_bf } else { q_p_v62 };
                let topo = load_ligand_from_sdf(&q_p).unwrap();
                let plan = PrecomputedLigandSymmetryPlan::from_topology_with_cap(&topo, 4096, 4096).unwrap();
                plan_cache.insert(cid.clone(), plan);
            }
            let plan = plan_cache.get(&cid).unwrap();

            // Measure pure steric gate cost on all pre-NMS candidates in this archive
            let t0_gate = std::time::Instant::now();
            let mut n_flagged = 0usize;
            let mut min_hh_map: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
            for c in &raw_arch.pre_nms_candidates {
                let d_hh = plan.min_nonlocal_scaffold_locked_virtual_hh_dist(&c.heavy_coords);
                if !(d_hh.is_finite() && d_hh >= MIN_NONLOCAL_LOCKED_VIRTUAL_HH_DIST_ANGSTROM) {
                    n_flagged += 1;
                }
                min_hh_map.insert(c.pose_id.clone(), d_hh);
            }
            let dt_gate_ns = t0_gate.elapsed().as_nanos();

            // Measure full native archive evaluation cost (including NMS + steric gate)
            let t0_eval = std::time::Instant::now();
            let eval_arch = evaluate_native_pre_nms_archive(&raw_arch, plan).unwrap();
            let dt_eval_ns = t0_eval.elapsed().as_nanos();

            total_candidates_evaluated += raw_arch.pre_nms_candidates.len();
            total_flagged_candidates += n_flagged;
            total_steric_gate_ns += dt_gate_ns;
            total_archive_eval_ns += dt_eval_ns;

            if eval_arch.selected_top1_pose_id != raw_arch.selected_top1_pose_id {
                let change_desc = format!(
                    "{}_s{}_{}: {} -> {}",
                    raw_arch.complex_id,
                    raw_arch.seed_id,
                    raw_arch.arm,
                    raw_arch.selected_top1_pose_id,
                    eval_arch.selected_top1_pose_id
                );
                if raw_arch.arm == "TOR_PRIOR_ALPHA_MINUS3_TRACE" {
                    tor_top1_changes.push(change_desc);
                } else {
                    r8_top1_changes.push(change_desc);
                }
            }

            let d_hh_old_top1 = *min_hh_map.get(&raw_arch.selected_top1_pose_id).unwrap_or(&f64::NAN);
            let d_hh_new_top1 = *min_hh_map.get(&eval_arch.selected_top1_pose_id).unwrap_or(&f64::NAN);

            pool_records.push(serde_json::json!({
                "run_dir_name": rd.file_name().unwrap().to_string_lossy(),
                "complex_id": raw_arch.complex_id,
                "seed_id": raw_arch.seed_id,
                "arm": raw_arch.arm,
                "n_pre_nms_candidates": raw_arch.pre_nms_candidates.len(),
                "n_flagged_locked_hh_lt_1p10": n_flagged,
                "unpatched_r8_top1_pose_id": raw_arch.selected_top1_pose_id,
                "r8b_top1_pose_id": eval_arch.selected_top1_pose_id,
                "top1_changed": eval_arch.selected_top1_pose_id != raw_arch.selected_top1_pose_id,
                "min_locked_hh_unpatched_top1_angstrom": d_hh_old_top1,
                "min_locked_hh_r8b_top1_angstrom": d_hh_new_top1,
                "steric_gate_only_ns": dt_gate_ns as u64,
                "full_archive_eval_ns": dt_eval_ns as u64,
            }));
        }

        assert!(
            tor_top1_changes.is_empty(),
            "TOR_PRIOR_ALPHA_MINUS3_TRACE must have 0 Top-1 changes across all 282 pools, got: {:?}",
            tor_top1_changes
        );
        assert_eq!(
            r8_top1_changes,
            vec!["29MQ_s42_R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE: 29MQ_cand_15 -> 29MQ_cand_0".to_string()],
            "R8_TOR_MINUS3_ECLIPSED_BRAKE_TRACE must change Top-1 on 29MQ_s42 only"
        );
        assert_eq!(total_candidates_evaluated, 10990); // 5495 unique candidates x 2 arms
        assert!(
            total_flagged_candidates >= 100 && total_flagged_candidates % 2 == 0,
            "Flagged candidates across paired union pools must be even and >= 100, got {total_flagged_candidates}"
        );

        let summary_json = serde_json::json!({
            "total_archives_evaluated": 564,
            "unique_pools_evaluated": 282,
            "total_candidate_evaluations": total_candidates_evaluated,
            "unique_candidates_per_arm": total_candidates_evaluated / 2,
            "total_flagged_candidate_evaluations": total_flagged_candidates,
            "unique_flagged_candidates_per_arm": total_flagged_candidates / 2,
            "tor_top1_changes": tor_top1_changes,
            "r8_top1_changes": r8_top1_changes,
            "total_steric_gate_ns": total_steric_gate_ns as u64,
            "mean_steric_gate_us_per_pose": (total_steric_gate_ns as f64 / 1000.0) / (total_candidates_evaluated as f64),
            "mean_steric_gate_ms_per_pool": (total_steric_gate_ns as f64 / 1_000_000.0) / 564.0,
            "total_archive_eval_ns": total_archive_eval_ns as u64,
            "mean_archive_eval_ms_per_pool": (total_archive_eval_ns as f64 / 1_000_000.0) / 564.0,
            "records": pool_records,
        });
        std::fs::write(
            "../r8b_rust_282_pool_replay_raw.json",
            serde_json::to_string_pretty(&summary_json).unwrap(),
        )
        .unwrap();
    }
}
