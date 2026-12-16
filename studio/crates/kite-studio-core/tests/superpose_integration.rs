use std::fs;
use std::path::PathBuf;

use kite_proto::{
    KiteErrorCode, ReceptorFormat, SuperposeMode, SuperposeRequest, UploadReceptorRequest,
};
use kite_studio_core::superpose::{apply_rigid_transform, kabsch_align};
use kite_studio_core::{parse_pdb_text, StudioCore};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn mat_det_3x3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mat_mul_vec(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

#[test]
fn kabsch_solver_recovers_exact_rotations_and_preserves_chirality() {
    // 1. Identity
    let pts = [
        [1.2, -3.4, 5.6],
        [4.1, 2.3, -1.7],
        [-2.8, 0.9, 3.2],
        [0.4, 6.5, 2.1],
    ];
    let id_sol = kabsch_align(&pts, &pts).expect("identity alignment");
    assert!(id_sol.rmsd < 1e-12);
    assert!((mat_det_3x3(&id_sol.rotation) - 1.0).abs() < 1e-10);

    // 2. Arbitrary 3D Euler rotation + translation (non-symmetric axis order verification)
    let (ax, ay, az) = (0.71_f64, -1.13_f64, 0.94_f64);
    let rx = [
        [1.0, 0.0, 0.0],
        [0.0, ax.cos(), -ax.sin()],
        [0.0, ax.sin(), ax.cos()],
    ];
    let ry = [
        [ay.cos(), 0.0, ay.sin()],
        [0.0, 1.0, 0.0],
        [-ay.sin(), 0.0, ay.cos()],
    ];
    let rz = [
        [az.cos(), -az.sin(), 0.0],
        [az.sin(), az.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ];
    let mul = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        let mut out = [[0.0_f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        out
    };
    let true_r = mul(rz, mul(ry, rx));
    let true_t = [18.5, -24.25, 11.75];

    let target: Vec<[f64; 3]> = pts
        .iter()
        .map(|&p| {
            let rp = mat_mul_vec(&true_r, p);
            [rp[0] + true_t[0], rp[1] + true_t[1], rp[2] + true_t[2]]
        })
        .collect();

    let sol = kabsch_align(&target, &pts).expect("arbitrary SE(3) recovery");
    assert!(sol.rmsd < 1e-10, "expected exact RMSD, got {}", sol.rmsd);
    assert!((mat_det_3x3(&sol.rotation) - 1.0).abs() < 1e-10);
    for (p, q) in pts.iter().zip(target.iter()) {
        let moved = apply_rigid_transform(&sol.rotation, &sol.translation, *p);
        let err = ((moved[0] - q[0]).powi(2) + (moved[1] - q[1]).powi(2) + (moved[2] - q[2]).powi(2)).sqrt();
        assert!(err < 1e-9, "point mismatch {err}");
    }

    // 3. Explicit +90 deg rotation around +Z (mobile [1,0,0] -> ref [0,1,0]) checks non-transposed R
    let mob_z = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.5]];
    let ref_z = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 1.0, 0.5]];
    let z_sol = kabsch_align(&ref_z, &mob_z).expect("90 deg +Z");
    assert!(z_sol.rmsd < 1e-10);
    assert!((z_sol.rotation[1][0] - 1.0).abs() < 1e-9);
    assert!((z_sol.rotation[0][1] + 1.0).abs() < 1e-9);

    // 4. Mirror reflection input must yield proper SO(3) rotation det(R) = +1 (never improper reflection)
    let mirror: Vec<[f64; 3]> = pts.iter().map(|p| [-p[0], p[1], p[2]]).collect();
    let mirror_sol = kabsch_align(&mirror, &pts).expect("chirality preservation");
    assert!(
        (mat_det_3x3(&mirror_sol.rotation) - 1.0).abs() < 1e-9,
        "det(R) must be +1, got {}",
        mat_det_3x3(&mirror_sol.rotation)
    );

    // 5. Planar 3-point collinear-free degenerate rank check (all Z = 0)
    let planar = [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.5, 3.0, 0.0]];
    let planar_ref = [[10.0, 5.0, 1.0], [10.0, 7.5, 1.0], [7.0, 5.5, 1.0]];
    let planar_sol = kabsch_align(&planar_ref, &planar).expect("planar 3-point fit");
    assert!(planar_sol.rmsd < 1e-9);
    assert!((mat_det_3x3(&planar_sol.rotation) - 1.0).abs() < 1e-9);
}

#[test]
fn self_superpose_2hyy_4dfr_and_3htb_are_exact() {
    let core = StudioCore::new(fixtures_dir());
    for id in ["2HYY", "4DFR", "3HTB"] {
        let res = core
            .superpose_complexes(&SuperposeRequest {
                reference_id: id.to_string(),
                mobile_id: id.to_string(),
                mode: SuperposeMode::CaSequence,
                iterative_prune: true,
                prune_cutoff_angstrom: 2.0,
                ..Default::default()
            })
            .expect("self superpose succeeds");
        assert!(res.rmsd_angstrom < 1e-3, "{id} rmsd {}", res.rmsd_angstrom);
        assert!(res.tm_score > 0.999, "{id} tm {}", res.tm_score);
        assert!((res.seq_identity_pct - 100.0).abs() < 1e-3);
        assert_eq!(res.pruned_residues, 0);
        assert!(res.aligned_residues > 90);
        let parsed = parse_pdb_text("SELF_ALIGNED", &res.aligned_pdb_text, "00000000".to_string())
            .expect("aligned PDB parses cleanly");
        assert!(!parsed.protein_atoms.is_empty());
    }
}

#[test]
fn rotated_copy_with_loop_outlier_prunes_and_supports_backbone_and_pocket_modes() {
    let core = StudioCore::new(fixtures_dir());
    let raw_3htb = fs::read_to_string(fixtures_dir().join("3HTB.pdb")).expect("read 3HTB.pdb");

    // Transform coordinates by +90 deg around Z and shift by (+42, -15, +9); move one residue CA +6.0 A in Z.
    let mut outlier_shifted = false;
    let mut target_res_seq: Option<i32> = None;
    let mut transformed = String::with_capacity(raw_3htb.len());
    for line in raw_3htb.lines() {
        if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            let x: f64 = line[30..38].trim().parse().unwrap();
            let y: f64 = line[38..46].trim().parse().unwrap();
            let z: f64 = line[46..54].trim().parse().unwrap();
            let atom_name = line[12..16].trim();
            let res_seq: i32 = line[22..26].trim().parse().unwrap();

            let mut nx = -y + 42.0;
            let mut ny = x - 15.0;
            let mut nz = z + 9.0;
            // Pick a surface residue far into the chain (around seq 50) once
            if !outlier_shifted && line.starts_with("ATOM  ") && res_seq >= 50 && atom_name == "CA" {
                target_res_seq = Some(res_seq);
                outlier_shifted = true;
            }
            if target_res_seq == Some(res_seq) && line.starts_with("ATOM  ") {
                nz += 6.0;
                nx += 1.0;
                ny -= 1.0;
            }
            let prefix = &line[..30];
            let suffix = if line.len() > 54 { &line[54..] } else { "" };
            transformed.push_str(&format!("{prefix}{nx:8.3}{ny:8.3}{nz:8.3}{suffix}\n"));
        } else {
            transformed.push_str(line);
            transformed.push('\n');
        }
    }
    assert!(outlier_shifted);
    let outlier_seq = target_res_seq.unwrap();

    let uploaded = core
        .register_receptor(UploadReceptorRequest {
            id: None,
            filename: "3HTB_ROTATED_OUTLIER.pdb".to_string(),
            content: transformed,
            format: Some(ReceptorFormat::Pdb),
        })
        .expect("upload rotated 3HTB");
    let mob_id = uploaded.summary.id;

    // Without pruning: RMSD is non-zero due to 6 A loop outlier
    let no_prune = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: mob_id.clone(),
            mode: SuperposeMode::CaSequence,
            iterative_prune: false,
            prune_cutoff_angstrom: 2.0,
            ..Default::default()
        })
        .expect("unpruned superpose");
    assert_eq!(no_prune.pruned_residues, 0);
    assert!(no_prune.rmsd_angstrom > 0.25);

    // With ChimeraX iterative pruning: outlier dropped -> core RMSD < 0.01 A!
    let pruned = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: mob_id.clone(),
            mode: SuperposeMode::CaSequence,
            iterative_prune: true,
            prune_cutoff_angstrom: 2.0,
            ..Default::default()
        })
        .expect("pruned superpose");
    assert!(pruned.pruned_residues >= 1);
    assert!(
        pruned.rmsd_angstrom < 0.01,
        "core RMSD after pruning outlier should collapse to ~0, got {}",
        pruned.rmsd_angstrom
    );
    let outlier_pair = pruned
        .pairs
        .iter()
        .find(|p| p.ref_res_seq == outlier_seq)
        .expect("outlier residue present");
    assert!(!outlier_pair.included_in_fit);
    assert!(outlier_pair.ca_distance_angstrom > 5.0);

    // Verify Backbone and Pocket5A modes also work cleanly
    let bb = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: mob_id.clone(),
            mode: SuperposeMode::Backbone,
            iterative_prune: true,
            prune_cutoff_angstrom: 2.0,
            ..Default::default()
        })
        .expect("backbone superpose");
    assert!(bb.fitted_atom_pairs >= (bb.aligned_residues - bb.pruned_residues) * 3);
    assert!(bb.rmsd_angstrom < 0.02);

    let pocket = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: mob_id,
            mode: SuperposeMode::Pocket5A,
            iterative_prune: true,
            prune_cutoff_angstrom: 2.0,
            ..Default::default()
        })
        .expect("pocket 5A superpose");
    assert!(pocket.aligned_residues >= 5 && pocket.aligned_residues < bb.aligned_residues);
    assert!(pocket.rmsd_angstrom < 0.02);
}

#[test]
fn cross_complex_superpose_and_json_serde_contract() {
    let core = StudioCore::new(fixtures_dir());
    let cross = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: "2HYY".to_string(),
            mode: SuperposeMode::CaSequence,
            iterative_prune: true,
            prune_cutoff_angstrom: 2.0,
            ..Default::default()
        })
        .expect("2HYY onto 3HTB superpose");
    assert!(cross.rmsd_angstrom.is_finite() && cross.rmsd_angstrom > 0.0);
    assert!(cross.all_pairs_rmsd_angstrom >= cross.rmsd_angstrom);
    assert!(cross.tm_score > 0.0 && cross.tm_score < 1.0);
    assert!(!cross.aligned_pdb_text.is_empty());

    // Serde round-trip & enum rename verification
    let req = SuperposeRequest {
        reference_id: "3HTB".to_string(),
        mobile_id: "2HYY".to_string(),
        mode: SuperposeMode::Pocket5A,
        ..Default::default()
    };
    let req_json = serde_json::to_string(&req).unwrap();
    assert!(req_json.contains("\"pocket_5a\""));
    let req_back: SuperposeRequest = serde_json::from_str(&req_json).unwrap();
    assert_eq!(req_back, req);

    // Structured error cases -> InvalidSuperpose / ComplexNotFound
    let bad_chain = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: "2HYY".to_string(),
            reference_chain: Some("Z".to_string()),
            ..Default::default()
        })
        .expect_err("missing chain Z");
    assert_eq!(bad_chain.to_structured_error().code, KiteErrorCode::InvalidSuperpose);

    let bad_cutoff = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "3HTB".to_string(),
            mobile_id: "2HYY".to_string(),
            prune_cutoff_angstrom: 0.1,
            ..Default::default()
        })
        .expect_err("cutoff < 0.5");
    assert_eq!(bad_cutoff.to_structured_error().code, KiteErrorCode::InvalidSuperpose);

    let missing_complex = core
        .superpose_complexes(&SuperposeRequest {
            reference_id: "NONEXISTENT_999".to_string(),
            mobile_id: "2HYY".to_string(),
            ..Default::default()
        })
        .expect_err("missing reference");
    assert_eq!(
        missing_complex.to_structured_error().code,
        KiteErrorCode::ComplexNotFound
    );
}
