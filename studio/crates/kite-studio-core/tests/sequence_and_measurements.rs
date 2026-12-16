use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use kite_proto::{
    AtomSelector, AtomSourceKind, KiteErrorCode, MeasureGeometryRequest, MeasurementKind,
    SecondaryStructureKind, UploadLigandsRequest, UploadReceptorRequest,
};
use kite_studio_core::{analysis::res3_to_code1, CoreError, StudioCore};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn read_sample(name: &str) -> String {
    fs::read_to_string(fixtures_dir().join("samples").join(name))
        .expect("sample fixture should read")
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
fn res3_to_code1_covers_standard_modified_nucleotides_and_fallback() {
    let standard = [
        ("ALA", "A"),
        ("ARG", "R"),
        ("ASN", "N"),
        ("ASP", "D"),
        ("CYS", "C"),
        ("GLN", "Q"),
        ("GLU", "E"),
        ("GLY", "G"),
        ("HIS", "H"),
        ("ILE", "I"),
        ("LEU", "L"),
        ("LYS", "K"),
        ("MET", "M"),
        ("PHE", "F"),
        ("PRO", "P"),
        ("SER", "S"),
        ("THR", "T"),
        ("TRP", "W"),
        ("TYR", "Y"),
        ("VAL", "V"),
    ];
    for (res3, code1) in standard {
        assert_eq!(res3_to_code1(res3), code1);
        assert_eq!(res3_to_code1(&res3.to_ascii_lowercase()), code1);
    }

    for (res3, code1) in [
        ("MSE", "M"),
        ("HID", "H"),
        ("HIE", "H"),
        ("HIP", "H"),
        ("HSD", "H"),
        ("HSE", "H"),
        ("HSP", "H"),
        ("CYX", "C"),
        ("CYM", "C"),
        ("CSO", "C"),
        ("ASH", "D"),
        ("GLH", "E"),
        ("LYN", "K"),
        ("SEP", "S"),
        ("TPO", "T"),
        ("PTR", "Y"),
        ("DA", "A"),
        ("A", "A"),
        ("DT", "T"),
        ("T", "T"),
        ("DU", "U"),
        ("U", "U"),
        ("DG", "G"),
        ("G", "G"),
        ("DC", "C"),
        ("C", "C"),
        ("UNK", "X"),
        ("FOO", "X"),
    ] {
        assert_eq!(res3_to_code1(res3), code1, "mapping failed for {res3}");
    }
}

#[test]
fn extracts_2hyy_4dfr_and_3htb_sequences_secondary_structure_pocket_and_selectable_atoms() {
    let core = StudioCore::new(fixtures_dir());

    // 2HYY: Human ABL1 Kinase (chain A, 263 residues) + Imatinib (STI, 37 atoms)
    let seq_2hyy = core
        .get_complex_sequence("2HYY", None, None)
        .expect("2HYY sequence should extract");
    assert_eq!(seq_2hyy.complex_id, "2HYY");
    assert_eq!(seq_2hyy.chains.len(), 1);
    assert_eq!(seq_2hyy.chains[0].chain_id, "A");
    assert_eq!(seq_2hyy.chains[0].residue_count, 263);
    assert_eq!(seq_2hyy.chains[0].residues.len(), 263);
    assert_eq!(seq_2hyy.total_residues, 263);
    assert!(seq_2hyy.pocket_residue_count > 0);

    let counted_pocket: usize = seq_2hyy
        .chains
        .iter()
        .flat_map(|c| c.residues.iter())
        .filter(|r| r.is_pocket)
        .count();
    assert_eq!(seq_2hyy.pocket_residue_count, counted_pocket);

    // Hinge MET A:318
    let met318 = seq_2hyy.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 318)
        .expect("MET A:318 present");
    assert_eq!(met318.res_name, "MET");
    assert_eq!(met318.code1, "M");
    assert!(met318.is_pocket, "MET A:318 must be within 5 A pocket of STI");
    assert_eq!(met318.atom_count, 8);
    let ca = met318.ca_coords.expect("MET A:318 CA crystal coords");
    assert!((ca[0] - 20.028).abs() < 1e-2);
    assert!((ca[1] - 10.404).abs() < 1e-2);
    assert!((ca[2] - 9.180).abs() < 1e-2);

    // Secondary structure assignments on 2HYY: HELIX A 279..292, SHEET A 312..316, Coil A 235
    let glu286 = seq_2hyy.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 286)
        .unwrap();
    assert_eq!(glu286.ss, SecondaryStructureKind::Helix);
    let thr315 = seq_2hyy.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 315)
        .unwrap();
    assert_eq!(thr315.ss, SecondaryStructureKind::Sheet);
    let trp235 = seq_2hyy.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 235)
        .unwrap();
    assert_eq!(trp235.ss, SecondaryStructureKind::Coil);

    // Selectable atoms: 37 STI ligand atoms first, unique keys, crystal coords preserved
    let lig_atoms: Vec<_> = seq_2hyy
        .selectable_atoms
        .iter()
        .filter(|a| a.source == AtomSourceKind::Ligand)
        .collect();
    assert_eq!(lig_atoms.len(), 37);
    assert_eq!(seq_2hyy.selectable_atoms[0].source, AtomSourceKind::Ligand);
    let sti_n3 = lig_atoms
        .iter()
        .find(|a| a.atom_name == "N3")
        .expect("STI N3 selectable");
    assert_eq!(sti_n3.label, "STI A:600.N3");
    assert!((sti_n3.coords[0] - 20.892).abs() < 1e-2);
    assert!((sti_n3.coords[1] - 10.570).abs() < 1e-2);
    assert!((sti_n3.coords[2] - 12.904).abs() < 1e-2);

    let keys: BTreeSet<&str> = seq_2hyy
        .selectable_atoms
        .iter()
        .map(|a| a.atom_key.as_str())
        .collect();
    assert_eq!(keys.len(), seq_2hyy.selectable_atoms.len());

    // MET A:318 (pocket) contributes all 8 heavy atoms; TRP A:235 (non-pocket) contributes only CA
    assert!(!trp235.is_pocket);
    assert_eq!(
        seq_2hyy
            .selectable_atoms
            .iter()
            .filter(|a| a.source == AtomSourceKind::Receptor && a.chain == "A" && a.res_seq == 318)
            .count(),
        8
    );
    let trp235_selectable: Vec<_> = seq_2hyy
        .selectable_atoms
        .iter()
        .filter(|a| a.source == AtomSourceKind::Receptor && a.chain == "A" && a.res_seq == 235)
        .collect();
    assert_eq!(trp235_selectable.len(), 1);
    assert_eq!(trp235_selectable[0].atom_name, "CA");

    // 4DFR: E. coli DHFR (chain B, 159 residues) + Methotrexate (MTX, 33 atoms)
    let seq_4dfr = core
        .get_complex_sequence("4DFR", None, None)
        .expect("4DFR sequence should extract");
    assert_eq!(seq_4dfr.chains.len(), 1);
    assert_eq!(seq_4dfr.chains[0].chain_id, "B");
    assert_eq!(seq_4dfr.total_residues, 159);
    assert!(seq_4dfr.pocket_residue_count > 0);
    let asp27 = seq_4dfr.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 27)
        .expect("ASP B:27 present");
    assert_eq!(asp27.res_name, "ASP");
    assert_eq!(asp27.code1, "D");
    assert!(asp27.is_pocket);
    assert_eq!(asp27.ss, SecondaryStructureKind::Helix);
    assert_eq!(
        seq_4dfr
            .selectable_atoms
            .iter()
            .filter(|a| a.source == AtomSourceKind::Ligand)
            .count(),
        33
    );

    // 3HTB: T4 Lysozyme L99A/M102Q (1 chain, 163 residues) + JZ4
    let seq_3htb = core
        .get_complex_sequence("3HTB", None, None)
        .expect("3HTB sequence should extract");
    assert_eq!(seq_3htb.chains.len(), 1);
    assert_eq!(seq_3htb.chains[0].chain_id, "A");
    assert_eq!(seq_3htb.total_residues, 163);
    assert!(seq_3htb.pocket_residue_count > 0);
    assert!(seq_3htb
        .chains[0]
        .residues
        .iter()
        .any(|r| r.ss == SecondaryStructureKind::Helix));
    assert!(seq_3htb
        .chains[0]
        .residues
        .iter()
        .any(|r| r.ss == SecondaryStructureKind::Sheet));
    assert_eq!(
        seq_3htb
            .selectable_atoms
            .iter()
            .filter(|a| a.source == AtomSourceKind::Ligand)
            .count(),
        10
    );
}

#[test]
fn extracts_mmcif_metallo_apo_metallo_and_insertion_codes_cleanly() {
    let core = StudioCore::new(fixtures_dir());
    let cif_text = read_sample("mini_metallo.cif");
    core.register_receptor(UploadReceptorRequest {
        filename: "mini_metallo.cif".to_string(),
        content: cif_text,
        id: None,
        format: None,
    })
    .expect("mini_metallo.cif should register");

    let seq = core
        .get_complex_sequence("MINI_METALLO", None, None)
        .expect("mini_metallo sequence should extract");
    assert_eq!(seq.chains.len(), 2);
    assert_eq!(seq.chains[0].chain_id, "A");
    assert_eq!(seq.chains[0].residue_count, 3);
    assert_eq!(seq.chains[1].chain_id, "B");
    assert_eq!(seq.chains[1].residue_count, 2);
    assert_eq!(seq.total_residues, 5);

    for res in &seq.chains[0].residues {
        assert_eq!(res.ss, SecondaryStructureKind::Helix);
    }
    for res in &seq.chains[1].residues {
        assert_eq!(res.ss, SecondaryStructureKind::Sheet);
    }

    // Metal atom present in selectable_atoms at crystal coordinates [12, 14, 10]
    let zn_atoms: Vec<_> = seq
        .selectable_atoms
        .iter()
        .filter(|a| a.source == AtomSourceKind::Metal)
        .collect();
    assert_eq!(zn_atoms.len(), 1);
    assert_eq!(zn_atoms[0].label, "ZN A:301.ZN");
    assert!((zn_atoms[0].coords[0] - 12.0).abs() < 1e-3);
    assert!((zn_atoms[0].coords[1] - 14.0).abs() < 1e-3);
    assert!((zn_atoms[0].coords[2] - 10.0).abs() < 1e-3);

    // HIS A:96 (NE2 at 10,14,10) is within 5 A of LIG N1 (12,16.2,10) -> distance ~2.97 A -> pocket
    let his96 = seq.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 96)
        .unwrap();
    assert!(his96.is_pocket);
    assert_eq!(his96.code1, "H");

    // HIS A:94 NE2 (12,11.9,10) is 4.30 A from LIG N1 (12,16.2,10) -> all 5 pocket residues <= 5 A
    let his94 = seq.chains[0]
        .residues
        .iter()
        .find(|r| r.res_seq == 94)
        .unwrap();
    assert!(his94.is_pocket);
    assert_eq!(seq.pocket_residue_count, 5);

    // Apo metalloprotein uses metals as pocket reference when no ligand is present
    let apo_cif = "\
data_APO_ZN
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
ATOM   1  C  CA  . HIS A 50 ? 12.0 11.5 10.0
ATOM   2  N  NE2 . HIS A 50 ? 12.0 12.1 10.0
ATOM   3  C  CA  . ALA A 51 ? 30.0 30.0 30.0
HETATM 4  ZN ZN  . ZN  A 301 ? 12.0 14.0 10.0
";
    core.register_receptor(UploadReceptorRequest {
        filename: "apo_zn.cif".to_string(),
        content: apo_cif.to_string(),
        id: Some("APO_ZN".to_string()),
        format: None,
    })
    .unwrap();
    let apo_seq = core.get_complex_sequence("APO_ZN", None, None).unwrap();
    assert_eq!(apo_seq.pocket_residue_count, 1);
    assert!(apo_seq.chains[0].residues[0].is_pocket);
    assert!(!apo_seq.chains[0].residues[1].is_pocket);

    // Insertion code + modified residue + non-alphabetical chain appearance order
    let ins_pdb = "\
ATOM      1  CA  MSE B 100     10.000  10.000  10.000  1.00 12.00           C  
ATOM      2  CA  SEP B 100A    13.000  10.000  10.000  1.00 12.00           C  
ATOM      3  CA  UNK A   1     16.000  10.000  10.000  1.00 12.00           C  
END
";
    core.register_receptor(UploadReceptorRequest {
        filename: "ins_test.pdb".to_string(),
        content: ins_pdb.to_string(),
        id: Some("INS_TEST".to_string()),
        format: None,
    })
    .unwrap();
    let ins_seq = core.get_complex_sequence("INS_TEST", None, None).unwrap();
    assert_eq!(ins_seq.chains.len(), 2);
    assert_eq!(ins_seq.chains[0].chain_id, "B");
    assert_eq!(ins_seq.chains[1].chain_id, "A");
    assert_eq!(ins_seq.chains[0].residue_count, 2);
    assert_eq!(ins_seq.chains[0].residues[0].res_seq, 100);
    assert_eq!(ins_seq.chains[0].residues[0].ins_code, "");
    assert_eq!(ins_seq.chains[0].residues[0].code1, "M");
    assert_eq!(ins_seq.chains[0].residues[1].res_seq, 100);
    assert_eq!(ins_seq.chains[0].residues[1].ins_code, "A");
    assert_eq!(ins_seq.chains[0].residues[1].code1, "S");
    assert_eq!(ins_seq.chains[1].residues[0].code1, "X");
    assert_eq!(ins_seq.pocket_residue_count, 0);
}

#[test]
fn measures_distances_and_angles_deterministically_on_real_and_synthetic_coordinates() {
    let core = StudioCore::new(fixtures_dir());

    // 1. Real 2HYY distance: MET A:318.N [19.652, 9.668, 10.399] -> STI A:600.N3 [20.892, 10.570, 12.904]
    let dist_req = MeasureGeometryRequest {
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
                atom_index: None,
                coords_override: None,
            },
        ],
        ligand_id: None,
        centered_ligand_coords: None,
    };
    let d1 = core
        .measure_geometry(dist_req.clone())
        .expect("2HYY distance should compute");
    let d2 = core
        .measure_geometry(dist_req)
        .expect("2HYY distance repeat should be deterministic");
    assert_eq!(d1, d2);
    assert!(d1.measurement_id.starts_with("dist_"));
    assert_eq!(d1.unit, "Å");
    assert!((d1.value - 2.937).abs() < 0.002, "got {}", d1.value);
    assert_eq!(d1.label, "2.94 Å");
    assert_eq!(d1.atoms[0].label, "MET A:318.N");
    assert_eq!(d1.atoms[1].label, "STI A:600.N3");

    // 2. Real receptor backbone angle on 2HYY: MET A:318 N - CA - C
    let ang_real = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Angle,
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
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "CA".to_string(),
                    res_name: Some("MET".to_string()),
                    atom_index: None,
                    coords_override: None,
                },
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "C".to_string(),
                    res_name: Some("MET".to_string()),
                    atom_index: None,
                    coords_override: None,
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .expect("2HYY N-CA-C angle should compute");
    assert!(ang_real.measurement_id.starts_with("ang_"));
    assert_eq!(ang_real.unit, "°");
    assert!(
        (100.0..=120.0).contains(&ang_real.value),
        "unexpected N-CA-C angle: {}",
        ang_real.value
    );

    // 3. Synthetic 3-4-5 right triangle distance = 5.000 A via coords_override
    let dist_345 = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 235,
                    atom_name: "CA".to_string(),
                    res_name: Some("TRP".to_string()),
                    atom_index: None,
                    coords_override: Some([1.0, 2.0, 3.0]),
                },
                AtomSelector {
                    source: AtomSourceKind::Ligand,
                    chain: "A".to_string(),
                    res_seq: 600,
                    atom_name: "C1".to_string(),
                    res_name: Some("STI".to_string()),
                    atom_index: None,
                    coords_override: Some([4.0, 6.0, 3.0]),
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .expect("3-4-5 distance should succeed");
    assert!((dist_345.value - 5.0).abs() < 1e-6);
    assert_eq!(dist_345.label, "5.00 Å");

    // 4. Exact 90.0 deg, 180.0 deg, and 60.0 deg angles via coords_override
    let mk_pt = |name: &str, coords: [f32; 3]| AtomSelector {
        source: AtomSourceKind::Receptor,
        chain: "A".to_string(),
        res_seq: 235,
        atom_name: name.to_string(),
        res_name: Some("TST".to_string()),
        atom_index: None,
        coords_override: Some(coords),
    };

    let ang90 = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Angle,
            atoms: vec![
                mk_pt("P0", [1.0, 0.0, 0.0]),
                mk_pt("P1", [0.0, 0.0, 0.0]),
                mk_pt("P2", [0.0, 1.0, 0.0]),
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap();
    assert!((ang90.value - 90.0).abs() < 1e-4);
    assert_eq!(ang90.label, "90.0°");

    let ang180 = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Angle,
            atoms: vec![
                mk_pt("P0", [-2.0, 0.0, 0.0]),
                mk_pt("P1", [0.0, 0.0, 0.0]),
                mk_pt("P2", [3.0, 0.0, 0.0]),
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap();
    assert!((ang180.value - 180.0).abs() < 1e-4);
    assert_eq!(ang180.label, "180.0°");

    let ang60 = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Angle,
            atoms: vec![
                mk_pt("P0", [0.0, 0.0, 0.0]),
                mk_pt("P1", [2.0, 0.0, 0.0]),
                mk_pt("P2", [1.0, 3.0_f32.sqrt(), 0.0]),
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap();
    assert!((ang60.value - 60.0).abs() < 0.02, "got {}", ang60.value);
    assert_eq!(ang60.label, "60.0°");

    // 5. Metal coordination distance in mini_metallo.cif: ZN A:301.ZN -> LIG A:501.N1 = 2.200 A
    core.register_receptor(UploadReceptorRequest {
        filename: "mini_metallo.cif".to_string(),
        content: read_sample("mini_metallo.cif"),
        id: None,
        format: None,
    })
    .unwrap();
    let metal_dist = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "MINI_METALLO".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Metal,
                    chain: "A".to_string(),
                    res_seq: 301,
                    atom_name: "ZN".to_string(),
                    res_name: Some("ZN".to_string()),
                    atom_index: None,
                    coords_override: None,
                },
                AtomSelector {
                    source: AtomSourceKind::Ligand,
                    chain: "A".to_string(),
                    res_seq: 501,
                    atom_name: "N1".to_string(),
                    res_name: Some("LIG".to_string()),
                    atom_index: None,
                    coords_override: None,
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .expect("metal-ligand distance should compute");
    assert!((metal_dist.value - 2.2).abs() < 1e-3);
    assert_eq!(metal_dist.label, "2.20 Å");
}

#[test]
fn supports_external_library_ligand_with_shifted_centered_coords_and_rejects_invalid_measurements() {
    let core = StudioCore::new(fixtures_dir());
    let uploaded = core
        .register_ligands(UploadLigandsRequest {
            filename: "mini_library.sdf".to_string(),
            content: read_sample("mini_library.sdf"),
            format: None,
        })
        .expect("mini_library.sdf should upload");

    let aspirin = &uploaded.added[0];
    let n_atoms = aspirin.heavy_atom_count;
    assert_eq!(n_atoms, 13);

    // Place centered atom #0 directly at centered position of MET A:318.N + (0, 0, 2.5 A)
    let abl = core.load_complex("2HYY").unwrap();
    let met_n = abl
        .protein_atoms
        .iter()
        .find(|a| a.id.chain == "A" && a.id.res_seq == 318 && a.id.atom_name == "N")
        .unwrap();

    let mut centered_coords = vec![0.0_f32; n_atoms * 3];
    for i in 0..n_atoms {
        centered_coords[i * 3] = met_n.x + (i as f32) * 0.5;
        centered_coords[i * 3 + 1] = met_n.y;
        centered_coords[i * 3 + 2] = met_n.z + 2.5;
    }

    let seq_ext = core
        .get_complex_sequence("2HYY", Some(&aspirin.ligand_id), Some(&centered_coords))
        .expect("sequence with external ligand + centered coords should succeed");
    let ext_lig_atoms: Vec<_> = seq_ext
        .selectable_atoms
        .iter()
        .filter(|a| a.source == AtomSourceKind::Ligand)
        .collect();
    assert_eq!(ext_lig_atoms.len(), n_atoms);

    // Verify crystal coordinate restoration (+ complex.centroid)
    let expected_x0 = (f64::from(centered_coords[0]) + abl.centroid[0]) as f32;
    assert!((ext_lig_atoms[0].coords[0] - expected_x0).abs() < 1e-4);

    // Measure MET A:318.N -> external ligand atom_index 0 -> exact 2.500 A
    let ext_dist = core
        .measure_geometry(MeasureGeometryRequest {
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
                    chain: "L".to_string(),
                    res_seq: 1,
                    atom_name: aspirin.atoms[0].name.clone(),
                    res_name: Some("LIG".to_string()),
                    atom_index: Some(0),
                    coords_override: None,
                },
            ],
            ligand_id: Some(aspirin.ligand_id.clone()),
            centered_ligand_coords: Some(centered_coords),
        })
        .expect("external ligand distance measurement should succeed");
    assert!((ext_dist.value - 2.5).abs() < 1e-3, "got {}", ext_dist.value);
    assert_eq!(ext_dist.label, "2.50 Å");

    // Error cases -> KiteErrorCode::InvalidMeasurement
    // 1. Wrong atom count for Distance
    let err = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![AtomSelector {
                source: AtomSourceKind::Receptor,
                chain: "A".to_string(),
                res_seq: 318,
                atom_name: "N".to_string(),
                res_name: None,
                atom_index: None,
                coords_override: None,
            }],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidMeasurement);

    // 2. Wrong atom count for Angle
    let err = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Angle,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "N".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: None,
                },
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "CA".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: None,
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidMeasurement);

    // 3. Missing receptor atom
    let err = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 9999,
                    atom_name: "CA".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: None,
                },
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "CA".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: None,
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidMeasurement);

    // 4. Degenerate zero-length bond vector in Angle
    let err = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Angle,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 235,
                    atom_name: "A".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: Some([1.0, 1.0, 1.0]),
                },
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 236,
                    atom_name: "B".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: Some([1.0, 1.0, 1.0]),
                },
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 237,
                    atom_name: "C".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: Some([2.0, 1.0, 1.0]),
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidMeasurement);

    // 5. Out-of-bounds ligand atom_index
    let err = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 318,
                    atom_name: "N".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: None,
                },
                AtomSelector {
                    source: AtomSourceKind::Ligand,
                    chain: "A".to_string(),
                    res_seq: 600,
                    atom_name: "".to_string(),
                    res_name: None,
                    atom_index: Some(999),
                    coords_override: None,
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidMeasurement);

    // 6. Non-finite coords_override -> InvalidMeasurement
    let err = core
        .measure_geometry(MeasureGeometryRequest {
            complex_id: "2HYY".to_string(),
            kind: MeasurementKind::Distance,
            atoms: vec![
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 235,
                    atom_name: "CA".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: Some([f32::NAN, 0.0, 0.0]),
                },
                AtomSelector {
                    source: AtomSourceKind::Receptor,
                    chain: "A".to_string(),
                    res_seq: 236,
                    atom_name: "CA".to_string(),
                    res_name: None,
                    atom_index: None,
                    coords_override: Some([1.0, 0.0, 0.0]),
                },
            ],
            ligand_id: None,
            centered_ligand_coords: None,
        })
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidMeasurement);

    // 7. Unknown ligand_id -> LigandNotFound; invalid centered_ligand_coords -> InvalidLigandCoords
    let err = core
        .get_complex_sequence("2HYY", Some("NO_SUCH_LIGAND"), None)
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::LigandNotFound);

    let err = core
        .get_complex_sequence("2HYY", Some(&aspirin.ligand_id), Some(&[0.0, 1.0]))
        .unwrap_err();
    assert_error_code(err, KiteErrorCode::InvalidLigandCoords);
}
