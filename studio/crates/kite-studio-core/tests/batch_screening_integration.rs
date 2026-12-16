mod common;

use std::collections::BTreeMap;
use std::path::PathBuf;

use kite_proto::{
    AffinityConfig, AffinityMode, ApexPipeline, BatchDockingReport, BatchDockingSpec,
    BatchExportFormat, BatchItemStatus, BatchJobStatus, BatchLigandResult, BatchRescoreTopRequest,
    ComputeDevice, DockingPoseRow, GridBox, KiteErrorCode, KiteProfile, LigandFormat,
    ReceptorFormat, ScoreBreakdown, ScoringFunction, UploadLigandsRequest, UploadReceptorRequest,
};
use kite_studio_core::{export, CoreError, StudioCore};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn new_core() -> StudioCore {
    StudioCore::new(fixtures_dir())
}

fn crc32_ieee_ref(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn assert_structured_code(err: CoreError, expected: KiteErrorCode) {
    let se = err.to_structured_error();
    assert_eq!(
        se.code, expected,
        "expected {:?}, got {:?}: {}",
        expected, se.code, se.message
    );
}

const MULTI_SDF_LIBRARY: &str = "\
ligand_alpha
  KITE    3D

  5  4  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4500    0.1200   -0.1500 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.2100    1.2800    0.3400 N   0  0  0  0  0  0  0  0  0  0  0  0
   -0.8200    1.1500   -0.2800 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.6500   -1.2200    0.6100 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
M  END
>  <PUBCHEM_CID>
10001

$$$$
ligand_beta
  KITE    3D

  4  3  0  0  0  0  0  0  0  0999 V2000
   10.0000   10.0000    9.8000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.4200   10.1800   10.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
   12.1500   11.3500    9.6500 O   0  0  0  0  0  0  0  0  0  0  0  0
    9.2500   11.2000   10.4200 N   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  1  4  1  0  0  0  0
M  END
>  <PUBCHEM_CID>
10002

$$$$
";

const MOL2_LIBRARY: &str = "\
@<TRIPOS>MOLECULE
ligand_gamma
 5 4 1 0 0
SMALL
USER_CHARGES

@<TRIPOS>ATOM
      1 C1          1.0000    2.0000    0.3500 C.3       1 LIG         0.0500
      2 C2          2.4500    2.1000   -0.1500 C.3       1 LIG         0.0800
      3 O1          3.1500    3.2500    0.2500 O.3       1 LIG        -0.4200
      4 N1          0.2500    3.1500    0.7200 N.3       1 LIG        -0.3100
      5 C3          0.4200    0.8500   -0.3500 C.3       1 LIG         0.0200
@<TRIPOS>BOND
     1     1     2 1
     2     2     3 1
     3     1     4 1
     4     1     5 1
";

const SYNTH_RECEPTOR_PDB: &str = "\
HEADER    SYNTHETIC APO RECEPTOR
ATOM      1  N   ASP A  25       8.500  21.000   5.000  1.00 12.00           N  
ATOM      2  CA  ASP A  25       9.400  22.100   5.200  1.00 12.00           C  
ATOM      3  C   ASP A  25      10.200  22.000   6.500  1.00 12.00           C  
ATOM      4  O   ASP A  25      10.800  21.000   6.800  1.00 12.00           O  
ATOM      5  CB  ASP A  25       8.600  23.400   5.100  1.00 12.00           C  
ATOM      6  CG  ASP A  25       9.300  24.600   5.700  1.00 12.00           C  
ATOM      7  OD1 ASP A  25      10.500  24.500   5.900  1.00 12.00           O  
ATOM      8  OD2 ASP A  25       8.700  25.600   6.000  1.00 12.00           O  
ATOM      9  N   ILE A  50      14.000  21.000   4.500  1.00 14.00           N  
ATOM     10  CA  ILE A  50      14.800  22.200   4.800  1.00 14.00           C  
ATOM     11  CB  ILE A  50      14.200  23.300   5.700  1.00 14.00           C  
END
";

#[test]
fn export_csv_and_xlsx_validate_rfc4180_crc32_and_ooxml_structure() {
    let report = BatchDockingReport {
        batch_id: "batch_0099_cafe1234".to_string(),
        complex_id: "2HYY".to_string(),
        status: BatchJobStatus::Completed,
        engine_mode: "kite-apex:apex".to_string(),
        pipeline: ApexPipeline::Dock,
        binary_path: "kite.exe".to_string(),
        binary_version: "1.0.0".to_string(),
        profile: KiteProfile::Apex,
        scoring_function: ScoringFunction::ApexConsensus,
        grid_box: GridBox {
            center: [14.878, 16.836, 17.241],
            size: [23.899, 21.566, 16.798],
            padding_angstrom: 4.0,
        },
        ligand_centroid: [14.25, 15.28, 17.63],
        seed: 42,
        total_ligands: 2,
        completed_ligands: 1,
        failed_ligands: 1,
        elapsed_ms: 88,
        results: vec![
            BatchLigandResult {
                rank: 1,
                ligand_id: "LIG_1".to_string(),
                ligand_name: "compound, \"A\"\nline2".to_string(),
                source_file: "screen.sdf".to_string(),
                format: LigandFormat::Sdf,
                status: BatchItemStatus::Completed,
                heavy_atom_count: 15,
                rotatable_bonds: 4,
                molecular_weight: 214.26,
                best_cnn_score: Some(0.9245),
                best_cnn_affinity_pk: Some(6.721),
                best_native_score: Some(-9.125),
                best_affinity_kcal: Some(-9.125),
                best_ligand_efficiency: Some(0.608),
                best_hbond_count: 3,
                best_source_engine: "KITE3".to_string(),
                pose_count: 2,
                elapsed_ms: 41,
                poses: vec![DockingPoseRow {
                    pose_id: 1,
                    affinity_kcal: -9.125,
                    rmsd_lb: 0.0,
                    rmsd_ub: 0.0,
                    ligand_efficiency: 0.608,
                    hbond_count: 3,
                    coords_centered: vec![0.0; 45],
                    source_engine: "KITE3".to_string(),
                    engine_rank: 1,
                    consensus_score: 0.9245,
                    cnn_score: Some(0.9245),
                    cnn_affinity_pk: Some(6.721),
                    native_score: Some(-9.125),
                    breakdown: Some(ScoreBreakdown {
                        vdw_kcal: -4.8,
                        hbond_kcal: -2.1,
                        hydrophobic_kcal: -1.7,
                        electrostatic_kcal: -0.5,
                        metal_kcal: 0.0,
                        chemplp_score: -31.2,
                        grid3d_score: -10.5,
                        torsion_penalty: 0.56,
                    }),
                    ..Default::default()
                }],
                log_tail: None,
                error: None,
                ..Default::default()
            },
            BatchLigandResult {
                rank: 2,
                ligand_id: "LIG_2".to_string(),
                ligand_name: "mol_2 & <test>".to_string(),
                source_file: "screen.mol2".to_string(),
                format: LigandFormat::Mol2,
                status: BatchItemStatus::Failed,
                heavy_atom_count: 0,
                rotatable_bonds: 0,
                molecular_weight: 0.0,
                elapsed_ms: 2,
                error: Some("Bad \"input\", retry".to_string()),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // 1. CSV verification
    let csv_bytes = export::export_batch_csv(&report);
    let csv_text = std::str::from_utf8(&csv_bytes).expect("UTF-8 CSV");
    let header_line = csv_text.split("\r\n").next().expect("CSV header line");
    let cols: Vec<&str> = header_line.split(',').collect();
    assert_eq!(cols.len(), 25);
    assert!(cols.contains(&"best_cnn_score"));
    assert!(cols.contains(&"best_cnn_affinity_pk"));
    assert!(cols.contains(&"best_native_score"));
    assert!(csv_text.contains("0.9245"));
    assert!(csv_text.contains("6.721"));
    assert!(csv_text.contains("\"compound, \"\"A\"\"\nline2\""));
    assert!(csv_text.contains("\"Bad \"\"input\"\", retry\""));

    // 2. XLSX ZIP + CRC-32 + 7 OOXML files verification
    let xlsx_bytes = export::export_batch_xlsx(&report);
    assert!(xlsx_bytes.starts_with(b"PK\x03\x04"));
    let eocd_pos = xlsx_bytes
        .windows(4)
        .rposition(|w| w == b"PK\x05\x06")
        .expect("EOCD signature present");
    assert_eq!(xlsx_bytes.len() - eocd_pos, 22);

    let total_entries =
        u16::from_le_bytes(xlsx_bytes[eocd_pos + 10..eocd_pos + 12].try_into().unwrap()) as usize;
    let cd_size =
        u32::from_le_bytes(xlsx_bytes[eocd_pos + 12..eocd_pos + 16].try_into().unwrap()) as usize;
    let cd_offset =
        u32::from_le_bytes(xlsx_bytes[eocd_pos + 16..eocd_pos + 20].try_into().unwrap()) as usize;
    assert_eq!(total_entries, 7);
    assert_eq!(cd_offset + cd_size, eocd_pos);

    let mut files: BTreeMap<String, String> = BTreeMap::new();
    let mut cursor = cd_offset;
    for _ in 0..total_entries {
        let crc_cd = u32::from_le_bytes(xlsx_bytes[cursor + 16..cursor + 20].try_into().unwrap());
        let uncomp_cd =
            u32::from_le_bytes(xlsx_bytes[cursor + 24..cursor + 28].try_into().unwrap()) as usize;
        let name_len =
            u16::from_le_bytes(xlsx_bytes[cursor + 28..cursor + 30].try_into().unwrap()) as usize;
        let local_off =
            u32::from_le_bytes(xlsx_bytes[cursor + 42..cursor + 46].try_into().unwrap()) as usize;
        let name = std::str::from_utf8(&xlsx_bytes[cursor + 46..cursor + 46 + name_len])
            .expect("UTF-8 zip entry name")
            .to_string();
        cursor += 46 + name_len;
        let name_len_lf =
            u16::from_le_bytes(xlsx_bytes[local_off + 26..local_off + 28].try_into().unwrap())
                as usize;
        let extra_len_lf =
            u16::from_le_bytes(xlsx_bytes[local_off + 28..local_off + 30].try_into().unwrap())
                as usize;
        let payload_start = local_off + 30 + name_len_lf + extra_len_lf;
        let payload = &xlsx_bytes[payload_start..payload_start + uncomp_cd];
        assert_eq!(crc32_ieee_ref(payload), crc_cd);
        files.insert(name, std::str::from_utf8(payload).unwrap().to_string());
    }

    let sheet1 = &files["xl/worksheets/sheet1.xml"];
    assert!(sheet1.contains("mol_2 &amp; &lt;test&gt;"));
    assert!(sheet1.contains("<v>0.9245</v>"));
}

#[test]
fn batch_screening_validates_errors_ranks_by_cnn_recovers_failures_and_cancels() {
    let core = new_core();
    let mock_bin = common::get_or_compile_mock_kite().display().to_string();
    let grid_box = core.auto_grid_box("2HYY", 4.0).expect("2HYY auto grid box");

    // 1. EmptyLigandLibrary
    let empty_err = core
        .run_batch_docking(
            BatchDockingSpec {
                complex_id: "2HYY".to_string(),
                ligand_ids: Vec::new(),
                grid_box: grid_box.clone(),
                ..Default::default()
            },
            |_| {},
        )
        .expect_err("empty ligand list");
    assert_structured_code(empty_err, KiteErrorCode::EmptyLigandLibrary);

    // 2. Register SDF + MOL2 ligands
    core.register_ligands(UploadLigandsRequest {
        filename: "panel_a.sdf".to_string(),
        content: MULTI_SDF_LIBRARY.to_string(),
        format: Some(LigandFormat::Sdf),
    })
    .expect("register SDF ligands");
    core.register_ligands(UploadLigandsRequest {
        filename: "panel_b.mol2".to_string(),
        content: MOL2_LIBRARY.to_string(),
        format: Some(LigandFormat::Mol2),
    })
    .expect("register MOL2 ligand");

    let ligand_ids: Vec<String> = core
        .list_ligands()
        .into_iter()
        .map(|l| l.ligand_id)
        .collect();
    assert_eq!(ligand_ids.len(), 3);

    // 3. Invalid parallel_jobs
    let bad_jobs = core
        .run_batch_docking(
            BatchDockingSpec {
                complex_id: "2HYY".to_string(),
                ligand_ids: ligand_ids.clone(),
                grid_box: grid_box.clone(),
                parallel_jobs: Some(9),
                ..Default::default()
            },
            |_| {},
        )
        .expect_err("parallel_jobs 9 must fail");
    assert_structured_code(bad_jobs, KiteErrorCode::InvalidDockingConfig);

    // 4. Missing binary -> UnavailableKiteBinary
    let mut missing_spec = BatchDockingSpec {
        complex_id: "2HYY".to_string(),
        ligand_ids: ligand_ids.clone(),
        grid_box: grid_box.clone(),
        ..Default::default()
    };
    missing_spec.execution.kite_bin_path = Some("Z:\\missing_batch\\kite.exe".to_string());
    assert_structured_code(
        core.run_batch_docking(missing_spec, |_| {}).expect_err("missing bin"),
        KiteErrorCode::UnavailableKiteBinary,
    );

    // 5. Full deterministic batch run via mock kite batch
    let mut spec = BatchDockingSpec {
        complex_id: "2HYY".to_string(),
        ligand_ids: ligand_ids.clone(),
        grid_box,
        num_modes: 3,
        parallel_jobs: Some(1),
        profile: KiteProfile::Cruise,
        ..Default::default()
    };
    spec.runtime.compute_device = ComputeDevice::Cpu;
    spec.execution.kite_bin_path = Some(mock_bin.clone());

    let mut progress_events = Vec::new();
    let report = core
        .run_batch_docking(spec.clone(), |ev| progress_events.push(ev))
        .expect("batch docking run");
    assert_eq!(report.status, BatchJobStatus::Completed);
    assert_eq!(report.completed_ligands, 3);
    assert_eq!(report.failed_ligands, 0);
    assert!(progress_events.iter().any(|e| e.latest_result.is_some()));

    for (idx, row) in report.results.iter().enumerate() {
        assert_eq!(row.rank, idx + 1);
        assert!(row.best_cnn_score.is_some());
        if idx > 0 {
            let prev_cnn = report.results[idx - 1].best_cnn_score.unwrap();
            assert!(prev_cnn >= row.best_cnn_score.unwrap());
        }
    }

    // Export CSV & XLSX
    let (_, _, csv_bytes) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Csv)
        .expect("CSV export");
    assert!(std::str::from_utf8(&csv_bytes)
        .unwrap()
        .contains("best_cnn_score"));

    // 6. Partial failure recovery + cancellation on SLEEP + FAIL_CASE ligands
    let special_sdf = "\
ligand_ok_sleep\n  KITE\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0\n    1.4000    0.0000    0.0000 C   0  0  0\n    2.1000    1.2000    0.0000 O   0  0  0\n  1  2  1\n  2  3  1\nM  END\n$$$$\n\
FAIL_CASE_mol\n  KITE\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0\n    1.4000    0.0000    0.0000 C   0  0  0\n    2.1000    1.2000    0.0000 N   0  0  0\n  1  2  1\n  2  3  1\nM  END\n$$$$\n\
SLEEP_mol_three\n  KITE\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0\n    1.4000    0.0000    0.0000 C   0  0  0\n    2.1000    1.2000    0.0000 S   0  0  0\n  1  2  1\n  2  3  1\nM  END\n$$$$\n";
    let up_special = core
        .register_ligands(UploadLigandsRequest {
            filename: "special.sdf".to_string(),
            content: special_sdf.to_string(),
            format: Some(LigandFormat::Sdf),
        })
        .expect("upload special SDF");
    let partial_ids = vec![
        ligand_ids[0].clone(),
        up_special.added[1].ligand_id.clone(),
    ];
    let mut partial_spec = spec.clone();
    partial_spec.ligand_ids = partial_ids;
    let partial_report = core
        .run_batch_docking(partial_spec, |_| {})
        .expect("partial batch recovers batch_summary.json despite non-zero exit");
    assert_eq!(partial_report.completed_ligands, 1);
    assert_eq!(partial_report.failed_ligands, 1);
    assert_eq!(partial_report.status, BatchJobStatus::Completed);
    let failed_row = partial_report
        .results
        .iter()
        .find(|r| r.status == BatchItemStatus::Failed)
        .expect("failed row present");
    assert!(failed_row.log_tail.as_deref().unwrap_or("").contains("MMFF94"));

    // Cancellation mid-flight after 1st completed ligand
    let mut cancel_spec = spec;
    cancel_spec.ligand_ids = vec![
        ligand_ids[0].clone(),
        up_special.added[2].ligand_id.clone(),
        ligand_ids[1].clone(),
    ];
    let cancelled = core
        .run_batch_docking(cancel_spec, |ev| {
            if ev.completed_ligands >= 1 && ev.latest_result.is_some() {
                assert!(core.cancel_batch_docking(Some(&ev.batch_id)));
            }
        })
        .expect("cancelled batch returns partial report");
    assert_eq!(cancelled.status, BatchJobStatus::Cancelled);
    assert!(cancelled
        .results
        .iter()
        .any(|r| r.status == BatchItemStatus::Skipped));

    // 7. Uploaded apo PDB receptor + batch docking
    let uploaded = core
        .register_receptor(UploadReceptorRequest {
            filename: "apo_target.pdb".to_string(),
            content: SYNTH_RECEPTOR_PDB.to_string(),
            id: Some("APO_SYNTH".to_string()),
            format: Some(ReceptorFormat::Pdb),
        })
        .expect("upload apo PDB");
    let apo_box = core.whole_receptor_grid_box(&uploaded.summary.id, 4.0).expect("blind box");
    let mut apo_spec = BatchDockingSpec {
        complex_id: uploaded.summary.id,
        ligand_ids: vec![ligand_ids[0].clone()],
        grid_box: apo_box,
        num_modes: 2,
        profile: KiteProfile::Hop,
        ..Default::default()
    };
    apo_spec.execution.kite_bin_path = Some(mock_bin);
    let apo_report = core.run_batch_docking(apo_spec, |_| {}).expect("apo batch");
    assert_eq!(apo_report.status, BatchJobStatus::Completed);
    assert_eq!(apo_report.completed_ligands, 1);
}

#[test]
fn apex_plus_two_stage_batch_funnel_rescore_exports_and_idempotency() {
    let core = new_core();
    let plus_bin = common::get_or_compile_mock_apex_plus_affinity()
        .display()
        .to_string();
    let grid_box = core.auto_grid_box("2HYY", 4.0).expect("2HYY box");

    core.register_ligands(UploadLigandsRequest {
        filename: "panel_a.sdf".to_string(),
        content: MULTI_SDF_LIBRARY.to_string(),
        format: Some(LigandFormat::Sdf),
    })
    .expect("register SDF ligands");
    let ligand_ids: Vec<String> = core
        .list_ligands()
        .into_iter()
        .map(|l| l.ligand_id)
        .collect();
    assert_eq!(ligand_ids.len(), 2);

    // 1. Auto-chained Stage A (Apex+ per-ligand loop) + Stage B (warm GPU rescore-batch) + idempotency
    let mut spec = BatchDockingSpec {
        complex_id: "2HYY".to_string(),
        ligand_ids: ligand_ids.clone(),
        grid_box,
        num_modes: 3,
        profile: KiteProfile::ApexPlus,
        affinity: Some(AffinityConfig {
            enabled: true,
            mode: AffinityMode::Hybrid,
            top_k: Some(2),
            ..AffinityConfig::default()
        }),
        idempotency_key: Some("idem-apex-plus-001".to_string()),
        ..Default::default()
    };
    spec.execution.kite_bin_path = Some(plus_bin.clone());

    let report = core
        .run_batch_docking(spec.clone(), |_| {})
        .expect("Apex+ two-stage batch screening");
    assert_eq!(report.status, BatchJobStatus::Completed);
    assert_eq!(report.completed_ligands, 2);
    assert!(report.boltz2_affinity_enabled);
    assert_eq!(report.boltz2_rescored_count, 2);
    assert_eq!(
        report.boltz2_gpu_device.as_deref(),
        Some("NVIDIA GeForce RTX 4070")
    );

    let beta_row = report
        .results
        .iter()
        .find(|r| r.ligand_name == "ligand_beta")
        .expect("ligand_beta");
    let alpha_row = report
        .results
        .iter()
        .find(|r| r.ligand_name == "ligand_alpha")
        .expect("ligand_alpha");
    assert_eq!(beta_row.boltz2_affinity_rank, Some(1));
    assert_eq!(alpha_row.boltz2_affinity_rank, Some(2));
    assert!(beta_row.boltz2_hybrid_s_rank.unwrap() > alpha_row.boltz2_hybrid_s_rank.unwrap());

    // Idempotent replay returns identical cached batch_id without re-executing
    let replay = core
        .run_batch_docking(spec, |_| {})
        .expect("idempotent replay");
    assert_eq!(replay.batch_id, report.batch_id);

    // Standalone Stage B top-1 rescore works on stored report too
    let top1 = core
        .run_batch_rescore_top(
            BatchRescoreTopRequest {
                batch_id: report.batch_id.clone(),
                top_n_ligands: 1,
                affinity: AffinityConfig {
                    enabled: true,
                    mode: AffinityMode::Standard,
                    top_k: Some(1),
                    ..AffinityConfig::default()
                },
                kite_bin_path: Some(plus_bin),
            },
            |_| {},
        )
        .expect("standalone Stage B top-1 rescore");
    assert!(top1.boltz2_affinity_enabled);
    assert_eq!(top1.boltz2_rescored_count, 1);

    // Exports: 25-col CSV, 33-col Affinity CSV, and 8-entry 3-sheet XLSX
    let (_, _, csv25) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Csv)
        .expect("CSV export");
    let h25: Vec<&str> = std::str::from_utf8(&csv25)
        .unwrap()
        .split("\r\n")
        .next()
        .unwrap()
        .split(',')
        .collect();
    assert_eq!(h25.len(), 25);

    let (_, _, csv33) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::AffinityCsv)
        .expect("Affinity CSV export");
    let h33: Vec<&str> = std::str::from_utf8(&csv33)
        .unwrap()
        .split("\r\n")
        .next()
        .unwrap()
        .split(',')
        .collect();
    assert_eq!(h33.len(), 33);

    let (_, _, xlsx) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Xlsx)
        .expect("3-sheet XLSX export");
    let eocd_pos = xlsx.windows(4).rposition(|w| w == b"PK\x05\x06").unwrap();
    let entries = u16::from_le_bytes([xlsx[eocd_pos + 10], xlsx[eocd_pos + 11]]);
    assert_eq!(entries, 8);
}
