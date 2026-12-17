//! Integration tests for `apex_ga::search_mmff94_files` and preservation of `apex_ga::search_files`.

use apex_ga::{search_mmff94_files, GaSettings};
use std::fs;
use std::path::PathBuf;

const TEST_REC_PDB: &str = "\
ATOM      1  N   ALA A   1       0.000   0.000   4.200  1.00 10.00           N
ATOM      2  CA  ALA A   1       1.200   0.000   4.800  1.00 10.00           C
ATOM      3  C   ALA A   1       2.400   0.500   4.000  1.00 10.00           C
ATOM      4  O   ALA A   1       2.350   1.600   3.450  1.00 10.00           O
ATOM      5  CB  ALA A   1       1.350  -1.450   5.250  1.00 10.00           C
ATOM      6  OD1 ASP A   2      -2.200   1.800   3.600  1.00 10.00           O
ATOM      7  OD2 ASP A   2      -2.800   0.200   2.500  1.00 10.00           O
ATOM      8  CG  ASP A   2      -3.100   1.200   3.100  1.00 10.00           C
HETATM    9  O   HOH A  99       0.500   0.500   2.200  1.00 20.00           O
END
";

#[cfg(feature = "mmff94")]
const TEST_REC_PDBQT: &str = "\
ATOM      1  N   ALA A   1       0.000   0.000   4.200  1.00 10.00    -0.350 NA
ATOM      2  H   ALA A   1      -0.800  -0.400   3.800  1.00 10.00     0.250 HD
ATOM      3  CA  ALA A   1       1.200   0.000   4.800  1.00 10.00     0.100 C
ATOM      4  C   ALA A   1       2.400   0.500   4.000  1.00 10.00     0.550 C
ATOM      5  O   ALA A   1       2.350   1.600   3.450  1.00 10.00    -0.550 OA
ATOM      6  CB  ALA A   1       1.350  -1.450   5.250  1.00 10.00     0.000 C
ATOM      7  OD1 ASP A   2      -2.200   1.800   3.600  1.00 10.00    -0.600 OA
ATOM      8  OD2 ASP A   2      -2.800   0.200   2.500  1.00 10.00    -0.600 OA
ATOM      9  CG  ASP A   2      -3.100   1.200   3.100  1.00 10.00     0.400 C
END
";

/// 1,2-dimethoxyethane (`C0-O1-C2-C3-O4-C5`, 6 heavy atoms, symmetric under reversal `[5, 4, 3, 2, 1, 0]`).
const TEST_LIG_SDF: &str = "\
dme
  RDKit          3D

  6  5  0  0  0  0  0  0  0  0999 V2000
   -2.8500    0.4500    0.1000 C   0  0  0  0  0  0  0  0  0  0  0  0
   -1.5200   -0.0500    0.0500 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.5500    0.9200   -0.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    0.8200    0.2800   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.7800    1.2500   -0.5000 O   0  0  0  0  0  0  0  0  0  0  0  0
    3.1100    0.7500   -0.4500 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
  3  4  1  0
  4  5  1  0
  5  6  1  0
M  END
$$$$
";

const TEST_BOX_JSON: &str = r#"{"center_A": [0.0, 0.5, 0.5], "size_A": [16.0, 16.0, 16.0]}"#;

fn temp_case_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("apex_ga_mmff94_test_{}_{}", std::process::id(), tag));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[cfg(feature = "mmff94")]
#[test]
fn search_mmff94_files_supports_archived_pdbqt_and_raw_pdb_with_exact_plp_rescore() {
    use apex_ga::{
        parse_box_json,
        prepare::{
            case::{prepare_case_mmff94, prepare_case_raw_mmff94, PrepOptions},
            grid::exact_plp,
        },
        search_files,
    };
    let dir = temp_case_dir("both_modes");
    let rec_pdb = dir.join("rec.pdb");
    let rec_pdbqt = dir.join("rec.pdbqt");
    let lig_sdf = dir.join("lig.sdf");
    let box_json = dir.join("box.json");
    fs::write(&rec_pdb, TEST_REC_PDB).unwrap();
    fs::write(&rec_pdbqt, TEST_REC_PDBQT).unwrap();
    fs::write(&lig_sdf, TEST_LIG_SDF).unwrap();
    fs::write(&box_json, TEST_BOX_JSON).unwrap();

    let settings = GaSettings {
        n_runs: 2,
        n_ops: 2_000,
        polish_evals: 120,
        threads: 2,
        max_poses: 5,
        ..GaSettings::default()
    };
    let sym_maps = vec![vec![0, 1, 2, 3, 4, 5], vec![5, 4, 3, 2, 1, 0]];

    // 1. Archived PDBQT + MMFF94 mode
    let rep_arch =
        search_mmff94_files(&rec_pdbqt, &lig_sdf, &box_json, 20_261_201, &settings, true, &sym_maps)
            .expect("archived_pdbqt=true search_mmff94_files");
    assert!(!rep_arch.poses.is_empty());
    for pose in &rep_arch.poses {
        assert_eq!(pose.coordinates.len(), 6, "output pose must keep exact 0..n_input SDF atom count");
        assert!(pose.native_score.is_finite());
    }
    // Determinism check
    let rep_arch_2 =
        search_mmff94_files(&rec_pdbqt, &lig_sdf, &box_json, 20_261_201, &settings, true, &sym_maps)
            .unwrap();
    assert_eq!(rep_arch.poses, rep_arch_2.poses);

    // 2. Raw PDB + MMFF94 mode (matching raw PDB water-dropping normalization)
    let bx = parse_box_json(TEST_BOX_JSON).unwrap();
    let prep_raw = prepare_case_raw_mmff94(TEST_REC_PDB, TEST_LIG_SDF, &bx, &PrepOptions::default()).unwrap();
    assert_eq!(prep_raw.receptor.stats.waters_dropped, 1, "raw PDB normalization must drop HOH");
    let prep_arch = prepare_case_mmff94(TEST_REC_PDBQT, TEST_LIG_SDF, &bx).unwrap();
    assert_eq!(prep_raw.ligand.torsion_table, prep_arch.ligand.torsion_table);

    let rep_raw =
        search_mmff94_files(&rec_pdb, &lig_sdf, &box_json, 20_261_201, &settings, false, &sym_maps)
            .expect("archived_pdbqt=false search_mmff94_files");
    assert!(!rep_raw.poses.is_empty());
    for pose in &rep_raw.poses {
        assert_eq!(pose.coordinates.len(), 6);
        assert!(pose.native_score.is_finite());
    }

    // Verify existing Tripos `search_files` API remains intact and uses Tripos (distinct torsion table):
    let rep_tripos = search_files(&rec_pdb, &lig_sdf, &box_json, 20_261_201, &settings)
        .expect("existing Tripos search_files");
    assert!(!rep_tripos.poses.is_empty());
    assert_eq!(rep_tripos.poses[0].coordinates.len(), 6);
    let prep_tripos =
        apex_ga::prepare::case::prepare_case(TEST_REC_PDB, TEST_LIG_SDF, &bx, &PrepOptions::default()).unwrap();
    assert_ne!(
        prep_raw.ligand.torsion_table, prep_tripos.ligand.torsion_table,
        "MMFF94 torsion table must differ from Tripos torsion table"
    );

    // Verify exact grid-free PLP rescore formula matches `ga_dev` on a prepared candidate:
    let mut outcome = apex_ga::run(&prep_arch.problem, &settings, 20_261_201).unwrap();
    let protein: Vec<_> = prep_arch
        .receptor
        .xyz
        .iter()
        .copied()
        .zip(prep_arch.receptor.ptype.iter().copied())
        .filter(|&(_, c)| c >= 0)
        .collect();
    let scorer = &prep_arch.problem.scorer;
    for cand in &mut outcome.candidates {
        let mut terms = scorer.terms(&cand.coords);
        terms[0] = exact_plp(&cand.coords, &scorer.heavy, &scorer.cls, &protein, scorer.cov_lo, scorer.cov_hi);
        cand.score = terms.iter().copied().sum();
    }
    let expected_poses = apex_ga::cluster(&outcome.candidates, &scorer.heavy, &sym_maps, &settings).unwrap();
    assert_eq!(rep_arch.poses.len(), expected_poses.len());
    for (got, want) in rep_arch.poses.iter().zip(&expected_poses) {
        assert_eq!(got.native_score.to_bits(), want.native_score.to_bits());
        assert_eq!(got.coordinates, &want.coordinates[..6]);
    }

    // Empty or malformed symmetry maps fail loudly:
    assert!(search_mmff94_files(&rec_pdbqt, &lig_sdf, &box_json, 1, &settings, true, &[]).is_err());
    assert!(
        search_mmff94_files(&rec_pdbqt, &lig_sdf, &box_json, 1, &settings, true, &[vec![0, 1]]).is_err()
    );

    let _ = fs::remove_file(&rec_pdb);
    let _ = fs::remove_file(&rec_pdbqt);
    let _ = fs::remove_file(&lig_sdf);
    let _ = fs::remove_file(&box_json);
    let _ = fs::remove_dir(&dir);
}

#[cfg(not(feature = "mmff94"))]
#[test]
fn search_mmff94_files_refuses_silent_tripos_fallback_when_feature_disabled() {
    use apex_ga::identity_maps;
    let dir = temp_case_dir("no_mmff_feature");
    let rec_pdb = dir.join("rec.pdb");
    let lig_sdf = dir.join("lig.sdf");
    let box_json = dir.join("box.json");
    fs::write(&rec_pdb, TEST_REC_PDB).unwrap();
    fs::write(&lig_sdf, TEST_LIG_SDF).unwrap();
    fs::write(&box_json, TEST_BOX_JSON).unwrap();

    let err = search_mmff94_files(
        &rec_pdb,
        &lig_sdf,
        &box_json,
        1,
        &GaSettings::default(),
        false,
        &identity_maps(6),
    )
    .unwrap_err();
    assert!(err.contains("mmff94") && err.contains("Tripos"), "unexpected error: {err}");

    let _ = fs::remove_file(&rec_pdb);
    let _ = fs::remove_file(&lig_sdf);
    let _ = fs::remove_file(&box_json);
    let _ = fs::remove_dir(&dir);
}
