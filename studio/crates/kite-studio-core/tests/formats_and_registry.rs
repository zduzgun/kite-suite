mod common;

use std::fs;
use std::path::PathBuf;

use kite_proto::{
    DockingJobSpec, InteractionKind, KiteErrorCode, KiteProfile, LigandFormat, ReceptorFormat,
    UploadLigandsRequest, UploadReceptorRequest,
};
use kite_studio_core::{CoreError, StudioCore};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn samples_dir() -> PathBuf {
    fixtures_dir().join("samples")
}

fn read_sample(name: &str) -> String {
    fs::read_to_string(samples_dir().join(name)).expect("sample fixture should read")
}

fn assert_error_code(err: CoreError, expected: KiteErrorCode) {
    let se = err.to_structured_error();
    assert_eq!(
        se.code, expected,
        "expected {:?}, got {:?}: {}",
        expected, se.code, se.message
    );
}

#[test]
fn initial_list_complexes_preserves_builtin_leukemia_and_lysozyme_only() {
    let core = StudioCore::new(fixtures_dir());
    let list = core.list_complexes();
    let ids: Vec<&str> = list.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, vec!["2HYY", "3HTB", "4DFR"]);
}

#[test]
fn mmcif_metallo_receptor_registers_preps_analyzes_and_docks() {
    let core = StudioCore::new(fixtures_dir());
    let cif_text = read_sample("mini_metallo.cif");

    let resp = core
        .register_receptor(UploadReceptorRequest {
            filename: "mini_metallo.cif".to_string(),
            content: cif_text,
            id: None,
            format: None,
        })
        .expect("mini_metallo.cif should register");

    assert_eq!(resp.format, ReceptorFormat::Mmcif);
    assert!(resp.is_user_uploaded);
    assert_eq!(resp.summary.id, "MINI_METALLO");
    assert_eq!(resp.summary.ligand_res, "LIG");
    assert_eq!(
        resp.summary.title,
        "Synthetic Metalloenzyme with Catalytic Zinc and Sulfonamide Ligand"
    );
    assert_eq!(
        resp.summary.chain_ids,
        vec!["A".to_string(), "B".to_string()]
    );
    assert_eq!(resp.summary.protein_atom_count, 33);
    assert_eq!(resp.summary.ligand_atom_count, 11);

    assert_eq!(resp.prep_report.water_count, 2);
    assert_eq!(
        resp.prep_report.metal_cofactors,
        vec!["ZN A:301".to_string()]
    );
    assert!(resp
        .prep_report
        .warnings
        .iter()
        .any(|w| w.contains("Cofactor preservation required")));

    let complex = core
        .load_complex("mini_metallo")
        .expect("uploaded receptor should load case-insensitively");
    assert_eq!(complex.helices.len(), 1);
    assert_eq!(complex.helices[0].kind, 'H');
    assert_eq!(complex.helices[0].chain, "A");
    assert_eq!((complex.helices[0].start, complex.helices[0].end), (94, 106));

    assert_eq!(complex.sheets.len(), 1);
    assert_eq!(complex.sheets[0].kind, 'E');
    assert_eq!(complex.sheets[0].chain, "B");
    assert_eq!((complex.sheets[0].start, complex.sheets[0].end), (199, 200));

    let grid = core
        .auto_grid_box("MINI_METALLO", 4.0)
        .expect("auto_grid_box should work for uploaded mmCIF");
    for dim in grid.size {
        assert!(dim >= 12.0, "expected >= 12.0 A clamp, got {dim}");
    }

    let interactions = core
        .analyze_interactions("MINI_METALLO", None)
        .expect("interactions should analyze for mmCIF metalloenzyme");
    assert!(interactions
        .iter()
        .any(|r| r.kind == InteractionKind::MetalCoordination && r.res_name == "ZN"));
    assert!(interactions
        .iter()
        .any(|r| r.kind == InteractionKind::HydrogenBond && r.res_name == "THR"));
    assert!(interactions
        .iter()
        .any(|r| r.kind == InteractionKind::SaltBridge && r.res_name == "ASP"));
    assert!(interactions
        .iter()
        .any(|r| r.kind == InteractionKind::Hydrophobic && r.res_name == "VAL"));

    let mock_bin = common::get_or_compile_mock_kite().display().to_string();
    let mut spec = DockingJobSpec::with_defaults("MINI_METALLO", grid);
    spec.profile = KiteProfile::Hop;
    spec.num_modes = 3;
    spec.exhaustiveness = 4;
    spec.execution.kite_bin_path = Some(mock_bin);
    let dock_a = core.run_docking_job(spec.clone()).expect("docking run 1");
    let mut dock_b = core.run_docking_job(spec).expect("docking run 2");
    assert_eq!(
        dock_b.run_id,
        dock_a.run_id + 1,
        "RunStore allocates unique monotonic run_ids"
    );
    dock_b.run_id = dock_a.run_id;
    dock_b.elapsed_ms = dock_a.elapsed_ms;
    assert_eq!(dock_a, dock_b, "uploaded mmCIF docking must be deterministic");
    assert!(!dock_a.poses.is_empty() && dock_a.poses.len() <= 3);
    assert_eq!(dock_a.poses[0].coords_centered.len(), 11 * 3);

    let list_ids: Vec<String> = core.list_complexes().into_iter().map(|c| c.id).collect();
    assert_eq!(list_ids, vec!["2HYY", "3HTB", "4DFR", "MINI_METALLO"]);
}

#[test]
fn apo_cif_receptors_with_and_without_metals_compute_auto_grid_box_cleanly() {
    let core = StudioCore::new(fixtures_dir());

    let apo_metallo_cif = "\
data_APO_METALLO
_struct.title 'Apo Copper-Heme Oxidase'
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.auth_atom_id
_atom_site.label_alt_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM   1  N  N   . HIS A 50 ? 10.0 10.0 10.0
ATOM   2  C  CA  . HIS A 50 ? 11.2 10.5 10.2
ATOM   3  N  NE2 . HIS A 50 ? 12.0 12.0 10.0
HETATM 4  CU CU  . CU  A 301 ? 12.0 14.0 10.0
HETATM 5  FE FE  . HEM A 401 ? 16.0 14.0 10.0
HETATM 6  C  CHA . HEM A 401 ? 17.5 14.0 10.0
HETATM 7  O  O   . HOH A 501 ? 12.5 15.8 10.5
";

    let resp = core
        .register_receptor(UploadReceptorRequest {
            filename: "apo_metallo.mmcif".to_string(),
            content: apo_metallo_cif.to_string(),
            id: None,
            format: None,
        })
        .expect("apo metallo mmcif should register");

    assert_eq!(resp.format, ReceptorFormat::Mmcif);
    assert_eq!(resp.summary.title, "Apo Copper-Heme Oxidase");
    assert_eq!(resp.summary.ligand_atom_count, 0);
    assert!(resp.summary.ligand_res.is_empty());
    assert_eq!(
        resp.prep_report.metal_cofactors,
        vec!["CU A:301".to_string(), "HEM A:401".to_string()]
    );

    let apo_complex = core.load_complex("APO_METALLO").unwrap();
    assert!(apo_complex.ligand_atoms.is_empty());
    assert_eq!(apo_complex.centroid, [0.0, 0.0, 0.0]);

    let metal_box = core
        .auto_grid_box("APO_METALLO", 4.0)
        .expect("apo metallo auto_grid_box should center on metals");
    assert!((metal_box.center[0] - 14.0).abs() < 1e-4);
    assert!((metal_box.center[1] - 14.0).abs() < 1e-4);
    assert!((metal_box.center[2] - 10.0).abs() < 1e-4);

    // Metal-free apo receptor centers on protein atoms
    let apo_plain_cif = "\
data_APO_PLAIN
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM 1 N N ALA A 1 0.0 0.0 0.0
ATOM 2 C CA ALA A 1 4.0 6.0 8.0
";
    core.register_receptor(UploadReceptorRequest {
        filename: "apo_plain.cif".to_string(),
        content: apo_plain_cif.to_string(),
        id: None,
        format: None,
    })
    .expect("plain apo cif should register");
    let plain_box = core
        .auto_grid_box("APO_PLAIN", 4.0)
        .expect("plain apo auto_grid_box should succeed");
    assert!((plain_box.center[0] - 2.0).abs() < 1e-4);
    assert!((plain_box.center[1] - 3.0).abs() < 1e-4);
    assert!((plain_box.center[2] - 4.0).abs() < 1e-4);

    // Uploading a receptor whose desired ID collides with built-in 2HYY allocates 2HYY_2
    let colliding = core
        .register_receptor(UploadReceptorRequest {
            filename: "2HYY.cif".to_string(),
            content: apo_plain_cif.to_string(),
            id: None,
            format: None,
        })
        .expect("colliding id should get unique suffix");
    assert_eq!(colliding.summary.id, "2HYY_2");
}

#[test]
fn sdf_and_mol2_libraries_parse_properties_formulas_collisions_and_lifecycle() {
    let core = StudioCore::new(fixtures_dir());

    let sdf_text = read_sample("mini_library.sdf");
    let sdf_resp = core
        .register_ligands(UploadLigandsRequest {
            filename: "mini_library.sdf".to_string(),
            content: sdf_text,
            format: None,
        })
        .expect("mini_library.sdf should parse valid records");

    assert_eq!(sdf_resp.added.len(), 2);
    assert_eq!(sdf_resp.skipped.len(), 1);
    assert!(
        sdf_resp.skipped[0].contains("Corrupted_Entry"),
        "expected skipped reason to identify Corrupted_Entry, got {:?}",
        sdf_resp.skipped
    );
    assert_eq!(sdf_resp.total_library_count, 2);

    let aspirin = &sdf_resp.added[0];
    assert_eq!(aspirin.ligand_id, "Aspirin_3D");
    assert_eq!(aspirin.format, LigandFormat::Sdf);
    assert_eq!(aspirin.heavy_atom_count, 13);
    assert_eq!(aspirin.total_atom_count, 21);
    assert_eq!(aspirin.formula, "C9H8O4");
    assert!((aspirin.molecular_weight - 180.16).abs() < 0.05);
    assert_eq!(aspirin.rotatable_bonds, 3);
    assert!(aspirin.has_3d_coords);
    assert_eq!(
        aspirin.properties.get("PUBCHEM_CID").map(String::as_str),
        Some("2244")
    );
    assert_eq!(
        aspirin.properties.get("SERIES_TAG").map(String::as_str),
        Some("NSAID")
    );

    let acetaminophen = &sdf_resp.added[1];
    assert_eq!(acetaminophen.ligand_id, "Acetaminophen_3D");
    assert_eq!(acetaminophen.format, LigandFormat::Sdf);
    assert_eq!(acetaminophen.heavy_atom_count, 11);
    assert_eq!(acetaminophen.total_atom_count, 20);
    assert_eq!(acetaminophen.formula, "C8H9NO2");
    assert!((acetaminophen.molecular_weight - 151.17).abs() < 0.05);
    assert_eq!(acetaminophen.rotatable_bonds, 1);
    assert!(acetaminophen.has_3d_coords);
    assert_eq!(
        acetaminophen.properties.get("CHEMBL_ID").map(String::as_str),
        Some("CHEMBL112")
    );

    // Register Tripos MOL2 library
    let mol2_text = read_sample("mini_ligands.mol2");
    let mol2_resp = core
        .register_ligands(UploadLigandsRequest {
            filename: "mini_ligands.mol2".to_string(),
            content: mol2_text.clone(),
            format: None,
        })
        .expect("mini_ligands.mol2 should parse");

    assert_eq!(mol2_resp.added.len(), 2);
    assert!(mol2_resp.skipped.is_empty());
    assert_eq!(mol2_resp.total_library_count, 4);

    let salicylamide = &mol2_resp.added[0];
    assert_eq!(salicylamide.ligand_id, "Salicylamide_3D");
    assert_eq!(salicylamide.format, LigandFormat::Mol2);
    assert_eq!(salicylamide.heavy_atom_count, 10);
    assert_eq!(salicylamide.total_atom_count, 17);
    assert_eq!(salicylamide.formula, "C7H7NO2");
    assert!((salicylamide.molecular_weight - 137.14).abs() < 0.05);
    assert_eq!(salicylamide.rotatable_bonds, 1);
    assert!(salicylamide.has_3d_coords);

    let caffeine = &mol2_resp.added[1];
    assert_eq!(caffeine.ligand_id, "Caffeine_3D");
    assert_eq!(caffeine.format, LigandFormat::Mol2);
    assert_eq!(caffeine.heavy_atom_count, 14);
    assert_eq!(caffeine.total_atom_count, 24);
    assert_eq!(caffeine.formula, "C8H10N4O2");
    assert!((caffeine.molecular_weight - 194.19).abs() < 0.05);
    assert_eq!(caffeine.rotatable_bonds, 0);
    assert!(caffeine.has_3d_coords);

    // Re-uploading the same MOL2 file allocates collision-free IDs
    let dup_resp = core
        .register_ligands(UploadLigandsRequest {
            filename: "mini_ligands.mol2".to_string(),
            content: mol2_text,
            format: None,
        })
        .expect("duplicate names should get _2 suffixes");
    assert_eq!(dup_resp.added[0].ligand_id, "Salicylamide_3D_2");
    assert_eq!(dup_resp.added[1].ligand_id, "Caffeine_3D_2");
    assert_eq!(dup_resp.total_library_count, 6);
    assert_eq!(core.list_ligands().len(), 6);

    // Analyze interactions using an uploaded library ligand on uploaded mmCIF receptor
    core.register_receptor(UploadReceptorRequest {
        filename: "mini_metallo.cif".to_string(),
        content: read_sample("mini_metallo.cif"),
        id: None,
        format: None,
    })
    .unwrap();
    // Place Salicylamide_3D shifted into the receptor pocket via custom coords override
    let shifted_coords: Vec<f32> = (0..10)
        .flat_map(|i| [14.0 + (i as f32) * 0.2, 16.0, 10.0])
        .collect();
    let _rows = core
        .analyze_ligand_interactions("MINI_METALLO", Some("Salicylamide_3D"), Some(&shifted_coords))
        .expect("analyze_ligand_interactions with library ligand should succeed");

    assert!(core.remove_ligand("Salicylamide_3D").unwrap());
    assert!(!core.remove_ligand("Salicylamide_3D").unwrap());
    assert_eq!(core.list_ligands().len(), 5);

    assert_eq!(core.clear_ligands(), 5);
    assert!(core.list_ligands().is_empty());
}

#[test]
fn unsupported_extensions_and_crlf_or_single_mol_edge_cases_work() {
    let core = StudioCore::new(fixtures_dir());

    let bad_rec = core
        .register_receptor(UploadReceptorRequest {
            filename: "trajectory.xyz".to_string(),
            content: "2\nwater\nO 0 0 0\nH 1 0 0\n".to_string(),
            id: None,
            format: None,
        })
        .unwrap_err();
    assert_error_code(bad_rec, KiteErrorCode::UnsupportedFormat);

    let bad_lig = core
        .register_ligands(UploadLigandsRequest {
            filename: "smiles.smi".to_string(),
            content: "CCO ethanol\n".to_string(),
            format: None,
        })
        .unwrap_err();
    assert_error_code(bad_lig, KiteErrorCode::UnsupportedFormat);

    // Single .mol record without trailing $$$$ and CRLF line endings
    let single_mol = "\r\n  KITE\r\n\r\n  2  1  0  0  0  0  0  0  0  0999 V2000\r\n    0.0000    0.0000    0.0000 C   0  0\r\n    1.4200    0.3000    0.4500 O   0  0\r\n  1  2  1  0\r\nM  END\r\n";
    let resp = core
        .register_ligands(UploadLigandsRequest {
            filename: "ethanol_frag.mol".to_string(),
            content: single_mol.to_string(),
            format: None,
        })
        .expect("single CRLF .mol without $$$$ should parse");
    assert_eq!(resp.added.len(), 1);
    assert_eq!(resp.added[0].name, "ethanol_frag_1");
    assert_eq!(resp.added[0].formula, "CO");

    // Empty / all-corrupted SDF returns ParseError
    let all_bad = core
        .register_ligands(UploadLigandsRequest {
            filename: "broken.sdf".to_string(),
            content: "Broken\n\n\nBAD\n$$$$\n".to_string(),
            format: None,
        })
        .unwrap_err();
    assert_error_code(all_bad, KiteErrorCode::ParseError);
}
