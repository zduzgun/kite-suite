mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use kite_proto::{
    ApexCalibrateRequest, ApexCiteRequest, ApexDoctorRequest, ApexLicensesRequest, ApexPipeline,
    ApexScoreMode, ApexScoreRequest, ApexTypeRawRequest, ApexVerifyScoresRequest,
    CofactorRetention, ComputeDevice, DockingJobSpec, DockingProgressEvent, ExecutionConfig,
    ExecutionProfile, FlexibleSideChainConfig, FlexibleSideChainMode, GridBox, InlineFilePayload,
    KiteErrorCode, KiteProfile, LigandFormat, LigandPrepConfig, MetalRetention, PocketFormat,
    PrepConfig, PreparedInputsConfig, ProtonationMode, ReceptorFormat, RuntimeConfig,
    UploadLigandsRequest, UploadReceptorRequest, WaterRetention,
};
use kite_studio_core::{CoreError, StudioCore};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn new_core() -> StudioCore {
    StudioCore::new(fixtures_dir())
}

fn make_temp_dir(prefix: &str) -> PathBuf {
    let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("kite_apex_int_{prefix}_{pid}_{n}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn assert_structured_code(err: CoreError, expected_code: KiteErrorCode) {
    let se = err.to_structured_error();
    assert_eq!(
        se.code, expected_code,
        "expected {:?}, got {:?}: {}",
        expected_code, se.code, se.message
    );
}

#[test]
fn serde_round_trip_for_new_apex_wire_types() {
    let dev: ComputeDevice = serde_json::from_str("\"gpu\"").expect("gpu alias");
    assert_eq!(dev, ComputeDevice::Cuda);
    assert_eq!(serde_json::to_string(&dev).unwrap(), "\"cuda\"");

    let spec = DockingJobSpec {
        complex_id: "3HTB".to_string(),
        ligand_id: Some("lig_1".to_string()),
        pipeline: ApexPipeline::DockNative,
        export_all_poses: true,
        execution: ExecutionConfig {
            pocket_format: PocketFormat::ConfigTxt,
            timeout_secs: 900,
            ..Default::default()
        },
        ..Default::default()
    };
    let json = serde_json::to_string(&spec).unwrap();
    let back: DockingJobSpec = serde_json::from_str(&json).unwrap();
    assert_eq!(back, spec);
}

#[test]
fn dock_profiles_all_pool_config_txt_and_prepared_inputs_cli_contract() {
    let core = new_core();
    let mock_bin = common::get_or_compile_mock_kite();
    let bin_str = mock_bin.display().to_string();
    let complex_3htb = core.load_complex("3HTB").expect("load 3HTB");
    let box_3htb = core.auto_grid_box("3HTB", 4.0).expect("auto_grid_box 3HTB");

    let profiles = [
        (KiteProfile::Hop, vec!["kite3"]),
        (KiteProfile::Cruise, vec!["qvina2", "kite_ga"]),
        (KiteProfile::Soar, vec!["kite3", "qvina2", "kite_ga"]),
        (KiteProfile::Apex, vec!["kite3", "qvina2", "gnina", "kite_ga"]),
    ];

    for (profile, expected_engines) in profiles {
        let mut spec = DockingJobSpec::with_defaults("3HTB", box_3htb.clone());
        spec.profile = profile;
        spec.num_modes = 3;
        spec.execution = ExecutionConfig {
            profile: ExecutionProfile::ExternalBinary,
            kite_bin_path: Some(bin_str.clone()),
            pocket_format: PocketFormat::BoxJson,
            ..Default::default()
        };

        let res = core.run_docking_job(spec).expect("mock kite dock");
        assert_eq!(res.profile, profile);
        assert_eq!(res.poses.len(), 3);
        let expected: Vec<String> = expected_engines.iter().map(|s| s.to_string()).collect();
        assert_eq!(res.active_engines, expected);
        for pose in &res.poses {
            assert_eq!(pose.coords_centered.len(), complex_3htb.ligand_atoms.len() * 3);
            assert!(pose.cnn_score.is_some());
            assert!(pose.cnn_affinity_pk.is_some());
            assert!(pose.native_score.is_some());
            assert!(pose.model_scores.is_some());
            assert!(pose.model_affinities_pk.is_some());
        }
        let arts = res.artifacts.as_ref().expect("artifacts populated");
        assert!(arts.poses_sdf.is_some());
        assert!(arts.results_csv.is_some());
        assert!(arts.results_txt.is_some());
        assert!(arts.complex_top1_pdb.is_some());
        assert!(arts.citations_txt.is_some());
    }

    // --output-poses all + config.txt pocket + calibration + prepared PDBQT/reference inputs + ORT_DYLIB_PATH
    let tmp = make_temp_dir("cal_prep");
    let cal = core
        .run_apex_calibrate(ApexCalibrateRequest {
            complex_id: Some("3HTB".to_string()),
            profile: Some(KiteProfile::Apex),
            kite_bin_path: Some(bin_str.clone()),
            output_path: Some(tmp.join("cal.json").display().to_string()),
            ..Default::default()
        })
        .expect("run_apex_calibrate");
    assert_eq!(cal.cnn_device, "cpu");
    assert_eq!(cal.recommended_resources, vec![80]);

    let mut full_spec = DockingJobSpec::with_defaults("3HTB", box_3htb.clone());
    full_spec.profile = KiteProfile::Apex;
    full_spec.export_all_poses = true;
    full_spec.runtime = RuntimeConfig {
        resources_pct: 75, // quantized -> 80
        compute_device: ComputeDevice::Cuda,
        use_calibration: true,
        calibration_file: Some(cal.saved_path.clone()),
        ort_dylib_path: Some(bin_str.clone()),
        ..Default::default()
    };
    full_spec.execution = ExecutionConfig {
        profile: ExecutionProfile::ExternalBinary,
        kite_bin_path: Some(bin_str.clone()),
        pocket_format: PocketFormat::ConfigTxt,
        timeout_secs: 60,
        ..Default::default()
    };
    full_spec.prepared_inputs = PreparedInputsConfig {
        vina_receptor_pdbqt: Some(InlineFilePayload {
            filename: "rec.pdbqt".to_string(),
            content: "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00    +0.000 C\n".to_string(),
        }),
        vina_ligand_pdbqt: Some(InlineFilePayload {
            filename: "lig.pdbqt".to_string(),
            content: "ROOT\nATOM      1  C1  LIG     1       0.000   0.000   0.000  1.00  0.00    +0.000 C\nENDROOT\n".to_string(),
        }),
        ga_receptor_pdbqt: Some(InlineFilePayload {
            filename: "ga_rec.pdbqt".to_string(),
            content: "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00    +0.000 C\n".to_string(),
        }),
        gnina_reference_sdf: Some(InlineFilePayload {
            filename: "gnina.sdf".to_string(),
            content: "ref\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0\nM  END\n$$$$\n".to_string(),
        }),
        ga_reference_sdf: Some(InlineFilePayload {
            filename: "ga.sdf".to_string(),
            content: "ref\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0\nM  END\n$$$$\n".to_string(),
        }),
        pass_cnn_receptor_pdb: true,
    };

    let full_res = core.run_docking_job(full_spec).expect("full all-pool dock");
    assert_eq!(full_res.exported_pose_count, 12);
    assert_eq!(full_res.poses.len(), 12);
    assert_eq!(full_res.cnn_device, "cuda");
    let run_json = full_res.artifacts.unwrap().run_json.unwrap();
    assert!(run_json.contains("\"pocket_format_seen\": \"config_txt\""));
    assert!(run_json.contains("\"calibration_used\":true"));
    assert!(run_json.contains("\"has_vina_pdbqt\":true"));
    assert!(run_json.contains("\"has_ga_receptor_pdbqt\":true"));
    assert!(run_json.contains("\"has_reference_ligands\":true"));

    // Incomplete --reference-ligands without PDBQTs must be rejected cleanly
    let mut bad_prep = DockingJobSpec::with_defaults("3HTB", box_3htb);
    bad_prep.execution.kite_bin_path = Some(bin_str);
    bad_prep.prepared_inputs.gnina_reference_sdf = Some(InlineFilePayload {
        filename: "g.sdf".to_string(),
        content: "x".to_string(),
    });
    assert_structured_code(
        core.run_docking_job(bad_prep).expect_err("incomplete prepared_inputs"),
        KiteErrorCode::InvalidDockingConfig,
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn dock_native_gnina_original_and_library_ligand_single_dock() {
    let core = new_core();
    let mock_bin = common::get_or_compile_mock_kite().display().to_string();
    let box_3htb = core.auto_grid_box("3HTB", 4.0).expect("box 3HTB");

    // 1. dock-native
    let mut native_spec = DockingJobSpec::with_defaults("3HTB", box_3htb.clone());
    native_spec.pipeline = ApexPipeline::DockNative;
    native_spec.execution.kite_bin_path = Some(mock_bin.clone());
    let native_res = core.run_docking_job(native_spec).expect("dock-native");
    assert_eq!(native_res.pipeline, ApexPipeline::DockNative);
    assert_eq!(native_res.engine_mode, "kite-apex:dock-native");
    assert!((native_res.poses[0].affinity_kcal - (-8.65)).abs() < 0.01);

    // 2. gnina-original with auto PDBQT generation
    let mut gnina_spec = DockingJobSpec::with_defaults("3HTB", box_3htb);
    gnina_spec.pipeline = ApexPipeline::GninaOriginal;
    gnina_spec.execution.kite_bin_path = Some(mock_bin.clone());
    let gnina_res = core.run_docking_job(gnina_spec).expect("gnina-original");
    assert_eq!(gnina_res.pipeline, ApexPipeline::GninaOriginal);
    assert_eq!(gnina_res.engine_mode, "kite-apex:gnina-original");
    assert!(!gnina_res.poses.is_empty());

    // 3. Uploaded apo receptor + uploaded SDF library ligand in single docking
    let apo_pdb = "\
ATOM      1  N   ASP A  25       8.500  21.000   5.000  1.00 12.00           N  \n\
ATOM      2  CA  ASP A  25       9.400  22.100   5.200  1.00 12.00           C  \n\
ATOM      3  OD1 ASP A  25      10.500  24.500   5.900  1.00 12.00           O  \n\
END\n";
    let up_rec = core
        .register_receptor(UploadReceptorRequest {
            filename: "apo_target.pdb".to_string(),
            content: apo_pdb.to_string(),
            id: Some("APO_TEST".to_string()),
            format: Some(ReceptorFormat::Pdb),
        })
        .expect("upload apo receptor");
    assert_eq!(up_rec.summary.ligand_atom_count, 0);

    let sdf_lig = "\
bench_lig
  KITE

  4  3  0  0  0  0  0  0  0  0999 V2000
    9.0000   22.0000    5.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   10.4000   22.1000    5.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.2000   23.2000    5.4000 N   0  0  0  0  0  0  0  0  0  0  0  0
    8.2000   23.1000    5.5000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
";
    let up_lig = core
        .register_ligands(UploadLigandsRequest {
            filename: "single_lig.sdf".to_string(),
            content: sdf_lig.to_string(),
            format: Some(LigandFormat::Sdf),
        })
        .expect("upload ligand");
    let lid = up_lig.added[0].ligand_id.clone();

    let blind_box = core.whole_receptor_grid_box("APO_TEST", 6.0).expect("blind box");
    let mut apo_spec = DockingJobSpec::with_defaults("APO_TEST", blind_box);
    apo_spec.ligand_id = Some(lid.clone());
    apo_spec.num_modes = 2;
    apo_spec.execution.kite_bin_path = Some(mock_bin);

    let apo_res = core.run_docking_job(apo_spec).expect("dock library ligand on apo receptor");
    assert_eq!(apo_res.ligand_id.as_deref(), Some(lid.as_str()));
    assert_eq!(apo_res.poses.len(), 2);
    assert_eq!(apo_res.poses[0].coords_centered.len(), 4 * 3);
    // Interactions on docked pose coordinates must work without error
    let _interactions = core
        .analyze_ligand_interactions("APO_TEST", Some(&lid), Some(&apo_res.poses[0].coords_centered))
        .expect("analyze interactions on docked library ligand pose");
}

#[test]
fn doctor_score_type_raw_verify_scores_cite_and_licenses() {
    let core = new_core();
    let mock_bin = common::get_or_compile_mock_kite().display().to_string();

    let doc = core
        .run_apex_doctor(ApexDoctorRequest {
            kite_bin_path: Some(mock_bin.clone()),
            compute_device: Some(ComputeDevice::Auto),
            resources_pct: Some(100),
            ..Default::default()
        })
        .expect("doctor");
    assert_eq!(doc.status, "ok");
    assert!(doc.cnn_smoke_passed);
    assert_eq!(doc.default_cpu_resource_percentage, 100);

    let cite = core
        .get_apex_citations(ApexCiteRequest {
            mode: Some(KiteProfile::Soar),
            kite_bin_path: Some(mock_bin.clone()),
        })
        .expect("cite");
    assert!(cite.text.contains("soar"));

    let lic = core
        .get_apex_licenses(ApexLicensesRequest {
            full: true,
            kite_bin_path: Some(mock_bin.clone()),
        })
        .expect("licenses");
    assert!(lic.full && lic.text.contains("Full Third-Party"));

    let score_std = core
        .run_apex_score(ApexScoreRequest {
            complex_id: "3HTB".to_string(),
            mode: ApexScoreMode::Score,
            kite_bin_path: Some(mock_bin.clone()),
            ..Default::default()
        })
        .expect("score");
    assert_eq!(score_std.operation, "score");
    assert_eq!(score_std.receptor_typing, "pdb");
    assert_eq!(score_std.pose_count, 1);
    assert!((score_std.poses[0].cnn_score - 0.89).abs() < 0.02);

    let score_ref = core
        .run_apex_score(ApexScoreRequest {
            complex_id: "3HTB".to_string(),
            mode: ApexScoreMode::ScoreReference,
            receptor_pdbqt: Some(InlineFilePayload {
                filename: "rec.pdbqt".to_string(),
                content: "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00    +0.000 C\n".to_string(),
            }),
            kite_bin_path: Some(mock_bin.clone()),
            ..Default::default()
        })
        .expect("score-reference");
    assert_eq!(score_ref.operation, "score-reference");
    assert_eq!(score_ref.receptor_typing, "pdbqt");

    let tr = core
        .run_apex_type_raw(ApexTypeRawRequest {
            complex_id: "3HTB".to_string(),
            kite_bin_path: Some(mock_bin.clone()),
            ..Default::default()
        })
        .expect("type-raw");
    assert_eq!(tr.pose_count, 1);
    assert!(tr.receptor_atom_count > 0);
    assert_eq!(tr.poses[0].ligand_atom_count, 10);

    let verify_ok = core
        .run_apex_verify_scores(ApexVerifyScoresRequest {
            expected_json: score_std.raw_json.clone(),
            actual_json: score_std.raw_json.clone(),
            max_score_diff: Some(1e-4),
            max_affinity_diff: None,
            kite_bin_path: Some(mock_bin.clone()),
        })
        .expect("verify ok");
    assert!(verify_ok.verified);

    let verify_fail = core
        .run_apex_verify_scores(ApexVerifyScoresRequest {
            expected_json: score_std.raw_json,
            actual_json: "{\"changed\":true}".to_string(),
            max_score_diff: Some(1e-4),
            max_affinity_diff: None,
            kite_bin_path: Some(mock_bin),
        })
        .expect("verify fail returns structured report");
    assert!(!verify_fail.verified);
}

#[test]
fn invalid_configs_and_missing_binary_return_structured_errors() {
    let core = new_core();
    let box_2hyy = core.auto_grid_box("2HYY", 4.0).expect("auto_grid_box 2HYY");

    // 1. BuiltinApex rejected
    let mut builtin_spec = DockingJobSpec::with_defaults("2HYY", box_2hyy.clone());
    builtin_spec.execution.profile = ExecutionProfile::BuiltinApex;
    assert_structured_code(
        core.run_docking_job(builtin_spec).expect_err("BuiltinApex"),
        KiteErrorCode::InvalidDockingConfig,
    );

    // 2. Custom profile rejected
    let mut custom_spec = DockingJobSpec::with_defaults("2HYY", box_2hyy.clone());
    custom_spec.profile = KiteProfile::Custom;
    assert_structured_code(
        core.run_docking_job(custom_spec).expect_err("Custom profile"),
        KiteErrorCode::InvalidDockingConfig,
    );

    // 3. Invalid num_modes
    for bad_modes in [0, 501] {
        let mut s = DockingJobSpec::with_defaults("2HYY", box_2hyy.clone());
        s.num_modes = bad_modes;
        assert_structured_code(
            core.run_docking_job(s).expect_err("bad num_modes"),
            KiteErrorCode::InvalidDockingConfig,
        );
    }

    // 4. Invalid grid_box bounds (> 200 A or 0)
    let bad_box = DockingJobSpec::with_defaults(
        "2HYY",
        GridBox {
            center: [0.0, 0.0, 0.0],
            size: [0.0, 20.0, 20.0],
            padding_angstrom: 4.0,
        },
    );
    assert_structured_code(
        core.run_docking_job(bad_box).expect_err("invalid grid box"),
        KiteErrorCode::InvalidGridBox,
    );

    // 5. Missing explicit binary path -> UnavailableKiteBinary
    let mut missing = DockingJobSpec::with_defaults("2HYY", box_2hyy);
    missing.execution.kite_bin_path = Some("Z:\\nonexistent_kite_dir\\kite.exe".to_string());
    assert_structured_code(
        core.run_docking_job(missing).expect_err("missing bin"),
        KiteErrorCode::UnavailableKiteBinary,
    );
}

#[test]
fn prep_settings_control_waters_cofactors_protonation_and_flexible_residues() {
    let core = new_core();
    let default_prep = core.inspect_receptor_prep("2HYY").expect("default prep 2HYY");
    assert!(default_prep.water_count > 0);
    assert_eq!(default_prep.retained_waters, 0);
    assert!(default_prep.ligand_rotatable_bonds > 0);

    let retain_all_prep = PrepConfig {
        water_retention: WaterRetention::RetainAll,
        cofactor_retention: CofactorRetention::StripAll,
        metal_retention: MetalRetention::RetainPassive,
        protonation_mode: ProtonationMode::AcidicPh55,
        flexible_side_chains: FlexibleSideChainConfig {
            mode: FlexibleSideChainMode::ExplicitResidues,
            residues: vec!["A:318".to_string()],
            max_residues: 4,
        },
        ligand: LigandPrepConfig::default(),
    };
    let report = core
        .inspect_receptor_prep_with_config("2HYY", &retain_all_prep)
        .expect("explicit prep 2HYY");
    assert_eq!(report.retained_waters, report.water_count);
    assert_eq!(report.flexible_residues.len(), 1);
}

#[test]
fn real_kite_apex_cli_smoke_when_present() {
    let Some(real_exe) = common::discover_real_kite_exe() else {
        eprintln!("Skipping real_kite_apex_cli_smoke_when_present: real kite executable not found on host (set KITE_TEST_BIN_PATH or KITE_BIN_PATH to run)");
        return;
    };
    let real_str = real_exe.display().to_string();
    let core = new_core();
    let complex_3htb = core.load_complex("3HTB").expect("load 3HTB");
    let box_3htb = core.auto_grid_box("3HTB", 4.0).expect("box 3HTB");

    let caps = core.docking_capabilities();
    if std::env::var_os("KITE_TEST_BIN_PATH").is_none() {
        assert!(
            !caps.discovered_binaries.is_empty(),
            "expected discover_kite_binaries() to find host kite binary"
        );
    }

    if let Some(parent_dir) = real_exe.parent() {
        let doc_parent = core
            .run_apex_doctor(ApexDoctorRequest {
                kite_bin_path: Some(parent_dir.display().to_string()),
                compute_device: Some(ComputeDevice::Auto),
                ..Default::default()
            })
            .expect("real kite doctor from parent dir");
        assert!(doc_parent.cnn_smoke_passed);
    }

    if let Some(bin_root_path) = real_exe.parent().and_then(|p| p.parent()) {
        let has_nested_bin = bin_root_path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.eq_ignore_ascii_case("bin"));
        if has_nested_bin {
            if let Some(delivery_root) = bin_root_path.parent() {
                let doc_delivery = core
                    .run_apex_doctor(ApexDoctorRequest {
                        kite_bin_path: Some(delivery_root.display().to_string()),
                        compute_device: Some(ComputeDevice::Auto),
                        ..Default::default()
                    })
                    .expect("real kite doctor from delivery root dir");
                assert!(doc_delivery.cnn_smoke_passed);
            }
        }
    }

    let doc = core
        .run_apex_doctor(ApexDoctorRequest {
            kite_bin_path: Some(real_str.clone()),
            compute_device: Some(ComputeDevice::Cpu),
            ..Default::default()
        })
        .expect("real kite doctor");
    assert!(doc.cnn_smoke_passed);
    assert_eq!(doc.cnn_device, "cpu");

    let cite = core
        .get_apex_citations(ApexCiteRequest {
            mode: Some(KiteProfile::Hop),
            kite_bin_path: Some(real_str.clone()),
        })
        .expect("real kite cite");
    assert!(cite.text.contains("KITE"));

    let lic = core
        .get_apex_licenses(ApexLicensesRequest {
            full: false,
            kite_bin_path: Some(real_str.clone()),
        })
        .expect("real kite licenses");
    assert!(!lic.text.is_empty());

    let score = core
        .run_apex_score(ApexScoreRequest {
            complex_id: "3HTB".to_string(),
            mode: ApexScoreMode::Score,
            kite_bin_path: Some(real_str.clone()),
            ..Default::default()
        })
        .expect("real kite score");
    assert_eq!(score.pose_count, 1);
    assert!(score.poses[0].cnn_score > 0.0 && score.poses[0].cnn_score <= 1.0);

    let tr = core
        .run_apex_type_raw(ApexTypeRawRequest {
            complex_id: "3HTB".to_string(),
            kite_bin_path: Some(real_str.clone()),
            ..Default::default()
        })
        .expect("real kite type-raw");
    assert_eq!(tr.pose_count, 1);
    assert!(tr.receptor_atom_count > 0);
    assert!(tr.poses[0].ligand_atom_count >= complex_3htb.ligand_atoms.len());

    let mut dock_spec = DockingJobSpec::with_defaults("3HTB", box_3htb);
    dock_spec.profile = KiteProfile::Hop;
    dock_spec.num_modes = 3;
    dock_spec.runtime.compute_device = ComputeDevice::Auto;
    dock_spec.runtime.resources_pct = 80;
    dock_spec.execution.kite_bin_path = Some(real_str);

    let mut progress_events: Vec<DockingProgressEvent> = Vec::new();
    let dock_res = core
        .run_docking_job_with_progress(dock_spec, |evt| progress_events.push(evt))
        .expect("real kite hop dock on 3HTB");
    assert_eq!(dock_res.poses.len(), 3);
    assert!(progress_events.len() >= 4, "expected streamed kite stderr progress events, got {:?}", progress_events);
    assert_eq!(progress_events.first().map(|e| e.percent), Some(0));
    assert_eq!(progress_events.last().map(|e| e.percent), Some(100));
    for w in progress_events.windows(2) {
        assert!(w[1].percent >= w[0].percent, "progress must be monotonic: {:?}", progress_events);
    }
    assert!(dock_res.top1_cnn_score.unwrap_or(0.0) > 0.5);
    assert!(dock_res.top1_cnn_affinity_pk.unwrap_or(0.0) > 2.0);
    assert_eq!(dock_res.poses[0].coords_centered.len(), complex_3htb.ligand_atoms.len() * 3);
    assert!(dock_res.artifacts.as_ref().and_then(|a| a.results_csv.as_ref()).is_some());
    assert!(dock_res.artifacts.as_ref().and_then(|a| a.complex_top1_pdb.as_ref()).is_some());
}

#[test]
fn sequential_multi_engine_docking_on_halogenated_complex_preserves_sdf_titlecase_and_receptor_pdbqt() {
    let core = new_core();
    let mock_bin = common::get_or_compile_mock_kite();
    let bin_str = mock_bin.display().to_string();

    // Register receptor (PHE + ASP + ZN) + halogenated/seleno bound ligand with CL, BR, SE elements
    let halo_pdb = "\
ATOM      1  N   ASP A  25       8.500  21.000   5.000  1.00 12.00           N  \n\
ATOM      2  CA  ASP A  25       9.400  22.100   5.200  1.00 12.00           C  \n\
ATOM      3  OD1 ASP A  25      10.500  24.500   5.900  1.00 12.00           O  \n\
ATOM      4  CG  PHE A  26      11.000  20.000   6.000  1.00 12.00           C  \n\
HETATM    5 ZN    ZN A 201      14.500  22.000   6.500  1.00 12.00          ZN  \n\
HETATM    6  C1  HLG L   1       9.800  22.400   8.200  1.00 18.00           C  \n\
HETATM    7  C2  HLG L   1      11.100  22.400   8.200  1.00 18.00           C  \n\
HETATM    8  CL1 HLG L   1      12.400  22.400   8.200  1.00 18.00          CL  \n\
HETATM    9  BR1 HLG L   1       8.600  22.400   8.200  1.00 18.00          BR  \n\
HETATM   10  SE1 HLG L   1       9.800  23.900   8.200  1.00 18.00          SE  \n\
END\n";

    let up_rec = core
        .register_receptor(UploadReceptorRequest {
            id: Some("HALO_ULK3".to_string()),
            filename: "halo_ulk3.pdb".to_string(),
            content: halo_pdb.to_string(),
            format: Some(ReceptorFormat::Pdb),
        })
        .expect("register halogenated receptor");

    // Also test a chlorinated/brominated uploaded library SDF ligand across engines
    let sdf_lib = "\
halo_lig
  KITE-Test

  5  4  0  0  0  0  0  0  0  0999 V2000
    9.8000   22.4000    8.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   11.1000   22.4000    8.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
   12.4000   22.4000    8.2000 Cl  0  0  0  0  0  0  0  0  0  0  0  0
    8.6000   22.4000    8.2000 Br  0  0  0  0  0  0  0  0  0  0  0  0
    9.8000   23.9000    8.2000 Se  0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
  1  5  1  0  0  0  0
M  END
$$$$
";
    let lib_res = core
        .register_ligands(UploadLigandsRequest {
            filename: "halo_lib.sdf".to_string(),
            content: sdf_lib.to_string(),
            format: Some(LigandFormat::Sdf),
        })
        .expect("upload halogenated sdf");
    let lig_id = lib_res.added[0].ligand_id.clone();
    let rec_id = up_rec.summary.id.clone();

    let box_halo = core
        .auto_grid_box(&rec_id, 4.0)
        .expect("auto box");

    // Sequential multi-engine runs on the EXACT same complex: DockNative -> GninaOriginal -> Dock
    for target_lig in [None, Some(lig_id.clone())] {
        let mut s1 = DockingJobSpec::with_defaults(&rec_id, box_halo.clone());
        s1.pipeline = ApexPipeline::DockNative;
        s1.ligand_id = target_lig.clone();
        s1.execution.kite_bin_path = Some(bin_str.clone());
        let r1 = core.run_docking_job(s1).expect("Run 1: DockNative");
        assert_eq!(r1.pipeline, ApexPipeline::DockNative);
        assert!(!r1.poses.is_empty());

        let mut s2 = DockingJobSpec::with_defaults(&rec_id, box_halo.clone());
        s2.pipeline = ApexPipeline::GninaOriginal;
        s2.ligand_id = target_lig.clone();
        s2.execution.kite_bin_path = Some(bin_str.clone());
        let r2 = core.run_docking_job(s2).expect("Run 2: GninaOriginal");
        assert_eq!(r2.pipeline, ApexPipeline::GninaOriginal);
        assert!(!r2.poses.is_empty());
        let sdf2 = r2
            .artifacts
            .as_ref()
            .and_then(|a| a.poses_sdf.as_deref())
            .unwrap_or_default();
        assert!(
            sdf2.contains(" Cl ") && sdf2.contains(" Br ") && sdf2.contains(" Se "),
            "SDF must keep TitleCase elements: {sdf2}"
        );
        assert!(
            !sdf2.contains(" CL ") && !sdf2.contains(" BR "),
            "SDF must never emit uppercase CL/BR: {sdf2}"
        );

        let mut s3 = DockingJobSpec::with_defaults(&rec_id, box_halo.clone());
        s3.pipeline = ApexPipeline::Dock;
        s3.profile = KiteProfile::Hop;
        s3.ligand_id = target_lig;
        s3.execution.kite_bin_path = Some(bin_str.clone());
        let r3 = core.run_docking_job(s3).expect("Run 3: Dock");
        assert_eq!(r3.pipeline, ApexPipeline::Dock);
        assert!(!r3.poses.is_empty());
    }

    // Run 4: AutoDock Vina if bundled binary is present
    let bundled_vina = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("apps")
        .join("shell-tauri")
        .join("src-tauri")
        .join("resources")
        .join("bin")
        .join(if cfg!(windows) { "vina.exe" } else { "vina" });
    if bundled_vina.is_file() {
        let mut s4 = DockingJobSpec::with_defaults(&rec_id, box_halo);
        s4.pipeline = ApexPipeline::AutoDockVina;
        s4.ligand_id = Some(lig_id);
        s4.exhaustiveness = 2;
        s4.num_modes = 2;
        s4.execution.vina_bin_path = Some(bundled_vina.display().to_string());
        let r4 = core.run_docking_job(s4).expect("Run 4: AutoDockVina");
        assert_eq!(r4.pipeline, ApexPipeline::AutoDockVina);
        assert!(!r4.poses.is_empty());
    }
}
