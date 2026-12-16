mod common;

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use kite_md::{write_xtc_frame, MdTopology};
use kite_proto::{
    AffinityConfig, AffinityMode, ApexPipeline, BatchDockingSpec, DockingJobSpec, ExecutionConfig,
    KiteErrorCode, KiteProfile, MdAnalyzeRequest, MdOpenRequest, MdTrajectoryPolicy,
    ProjectSaveRequest, ProjectViewBookmark, ProvenanceActor, ReceptorFormat, UploadLigandsRequest,
    UploadReceptorRequest,
};
use kite_studio_core::zip_archive::{read_zip_stored, write_zip_stored_owned};
use kite_studio_core::{CoreError, StudioCore};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const MINI_SDF: &str = "\
lig_proj_test
  KITE    3D

  4  3  0  0  0  0  0  0  0  0999 V2000
   12.0000   22.0000    6.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
   13.4500   22.1000    6.1500 C   0  0  0  0  0  0  0  0  0  0  0  0
   14.2000   23.2500    5.7500 O   0  0  0  0  0  0  0  0  0  0  0  0
   11.2000   23.1000    6.3500 N   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  2  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
";

fn write_test_xtc_from_pdb(pdb_path: &PathBuf, xtc_path: &PathBuf, frames: usize) {
    let text = fs::read_to_string(pdb_path).expect("read pdb");
    let topo = MdTopology::from_text("top.pdb", &text, false, None).expect("parse md topo");
    let mut base_coords = vec![0.0f32; topo.total_atoms * 3];
    for (idx, atom) in topo.solute_atoms.iter().enumerate() {
        let raw_idx = topo.solute_to_raw[idx];
        base_coords[raw_idx * 3..raw_idx * 3 + 3].copy_from_slice(&atom.ref_xyz);
    }
    let mut xtc_bytes = Vec::new();
    let box_angstrom = [60.0_f32, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0];
    for i in 0..frames {
        let mut frame = base_coords.clone();
        for (a_idx, chunk) in frame.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            chunk[0] += (i as f32) * 0.03 * ((a_idx % 3) as f32 - 1.0);
        }
        write_xtc_frame(
            &mut xtc_bytes,
            i as i32,
            (i as f32) * 10.0,
            box_angstrom,
            &frame,
            1000.0,
        )
        .expect("encode xtc frame");
    }
    fs::write(xtc_path, xtc_bytes).expect("write xtc");
}

#[test]
fn kiteproj_full_round_trip_with_run_manifest_batch_and_md_policies() {
    let tmp = TempDirGuard::new("kiteproj_rt");
    let mock_bin = common::get_or_compile_mock_apex_plus_affinity();
    let mock_str = mock_bin.display().to_string();

    let core_a = StudioCore::new(fixtures_dir());
    let rec_pdb = fs::read_to_string(fixtures_dir().join("2HYY.pdb")).expect("2HYY fixture");

    // 1. Uploaded receptor + uploaded ligand + cached GridBox
    let up_rec = core_a
        .register_receptor(UploadReceptorRequest {
            filename: "custom_2hyy.pdb".to_string(),
            content: rec_pdb.clone(),
            id: Some("CUST_2HYY".to_string()),
            format: Some(ReceptorFormat::Pdb),
        })
        .expect("upload receptor");
    assert_eq!(up_rec.summary.id, "CUST_2HYY");

    let up_lig = core_a
        .register_ligands(UploadLigandsRequest {
            filename: "mini_hits.sdf".to_string(),
            content: MINI_SDF.to_string(),
            format: None,
        })
        .expect("upload ligands");
    assert_eq!(up_lig.added.len(), 1);
    let lig_id = up_lig.added[0].ligand_id.clone();

    let gbox = core_a.auto_grid_box("2HYY", 4.0).expect("auto grid box");
    core_a.set_cached_grid_box("2HYY", &gbox);

    // 2. Single docking run + RunManifest capture (Apex+ via mock binary)
    let dock_res = core_a
        .run_docking_job(DockingJobSpec {
            complex_id: "2HYY".to_string(),
            ligand_id: None,
            grid_box: gbox.clone(),
            profile: KiteProfile::ApexPlus,
            pipeline: ApexPipeline::Dock,
            num_modes: 4,
            seed: 42,
            affinity: None,
            execution: ExecutionConfig {
                kite_bin_path: Some(mock_str.clone()),
                ..Default::default()
            },
            ..Default::default()
        })
        .expect("run mock Apex+ docking");

    let stored_run = core_a.get_docking_run(dock_res.run_id).expect("stored run");
    assert_eq!(stored_run.run_manifest.run_id, dock_res.run_id);
    assert!(!stored_run.run_manifest.receptor_sha256.is_empty());
    assert!(!stored_run.run_manifest.output_poses_sha256.is_empty());
    assert!(
        stored_run
            .run_manifest
            .binaries
            .iter()
            .any(|b| b.role == "docking" && b.sha256.is_some()),
        "RunManifest must capture SHA-256 fingerprint of docking executable"
    );

    // 3. Two-stage Apex+ batch screening + Stage B warm-GPU Boltz-2 Affinity report
    let batch_report = core_a
        .run_batch_docking(
            BatchDockingSpec {
                complex_id: "2HYY".to_string(),
                ligand_ids: vec![lig_id.clone()],
                grid_box: gbox.clone(),
                profile: KiteProfile::ApexPlus,
                pipeline: ApexPipeline::Dock,
                num_modes: 3,
                affinity: Some(AffinityConfig {
                    enabled: true,
                    mode: AffinityMode::Hybrid,
                    top_k: Some(2),
                    ..Default::default()
                }),
                execution: ExecutionConfig {
                    kite_bin_path: Some(mock_str.clone()),
                    ..Default::default()
                },
                ..Default::default()
            },
            |_| {},
        )
        .expect("batch docking with Stage B affinity");
    assert!(batch_report.boltz2_affinity_enabled);

    // 4. Two MD sessions: one small embedded, one larger than threshold -> ExternalFileRef
    let top_path = tmp.0.join("md_2hyy.pdb");
    fs::write(&top_path, &rec_pdb).expect("write md top");
    let small_xtc = tmp.0.join("small.xtc");
    let ext_xtc = tmp.0.join("external_large.xtc");
    write_test_xtc_from_pdb(&top_path, &small_xtc, 3);
    write_test_xtc_from_pdb(&top_path, &ext_xtc, 6);

    let small_len = fs::metadata(&small_xtc).unwrap().len();
    let ext_len = fs::metadata(&ext_xtc).unwrap().len();
    assert!(ext_len > small_len, "external xtc must exceed threshold between small and large");
    let threshold = small_len;

    let md_small = core_a
        .open_md_session(MdOpenRequest {
            topology_path: top_path.display().to_string(),
            trajectory_path: Some(small_xtc.display().to_string()),
            strip_solvent: true,
            ligand_res: Some("STI".to_string()),
        })
        .expect("open small MD");
    let md_ext = core_a
        .open_md_session(MdOpenRequest {
            topology_path: top_path.display().to_string(),
            trajectory_path: Some(ext_xtc.display().to_string()),
            strip_solvent: true,
            ligand_res: Some("STI".to_string()),
        })
        .expect("open external MD");
    let ext_report = core_a
        .analyze_md_trajectory(MdAnalyzeRequest {
            session_id: md_ext.session_id.clone(),
            compute_sasa: false,
            ..Default::default()
        })
        .expect("analyze external MD");

    core_a.append_provenance(
        ProvenanceActor::Human,
        "custom_checkpoint",
        serde_json::json!({ "note": "saved before archive" }),
        None,
        None,
        None,
    );

    // Save .kiteproj with threshold right between small.xtc and external_large.xtc
    let (archive_bytes, save_summary) = core_a
        .save_project(ProjectSaveRequest {
            title: Some("2HYY Reproducibility Test".to_string()),
            notes: Some("Includes embedded + external XTC".to_string()),
            md_trajectory_policy: MdTrajectoryPolicy::AutoThreshold,
            auto_embed_max_bytes: Some(threshold),
            bookmark: Some(ProjectViewBookmark {
                active_tab: Some("docking".to_string()),
                active_complex: Some("2HYY".to_string()),
                active_run_id: Some(dock_res.run_id),
                selected_pose_id: Some(1),
                active_batch_id: Some(batch_report.batch_id.clone()),
                active_md_session_id: Some(md_ext.session_id.clone()),
                studio_preset: Some("waxy-sss".to_string()),
                camera: None,
                view_optics: Some(serde_json::json!({
                    "projection": "orthographic",
                    "orthoScale": 34.0,
                    "slabEnabled": true,
                    "slabNearOffset": -8.0,
                    "slabFarOffset": 8.0
                })),
                residue_overrides: Some(serde_json::json!({
                    "hidden": ["A:315"],
                    "sticks": ["A:318"],
                    "hiddenSticks": [],
                    "colors": { "A:318": "#ef4444" }
                })),
                scene_appearance: Some(serde_json::json!({
                    "presetId": "active-scene",
                    "components": {
                        "cartoon": { "visible": false },
                        "surface": { "visible": true, "material": "satin-studio" }
                    }
                })),
                residue_label_config: Some(serde_json::json!({
                    "scope": "interacting",
                    "showInStudio": true
                })),
            }),
            campaign: None,
        })
        .expect("save_project");
    assert!(save_summary.archive_bytes > 0);
    assert_eq!(save_summary.manifest.counts.uploaded_receptors, 1);
    assert_eq!(save_summary.manifest.counts.ligands, 1);
    assert_eq!(save_summary.manifest.counts.docking_runs, 1);
    assert_eq!(save_summary.manifest.counts.batch_reports, 1);
    assert_eq!(save_summary.manifest.counts.md_sessions, 2);

    // 5. Inspect & load into a fresh StudioCore while external_large.xtc is still present
    let core_b = StudioCore::new(fixtures_dir());
    let inspect = core_b
        .inspect_project(&archive_bytes, Some(&tmp.0))
        .expect("inspect_project");
    assert!(inspect.integrity.verified);
    assert!(inspect.integrity.missing_external_trajectories.is_empty());
    let bm = inspect.manifest.bookmark.as_ref().expect("bookmark present");
    assert_eq!(bm.view_optics.as_ref().and_then(|v| v.get("projection")).and_then(|v| v.as_str()), Some("orthographic"));
    assert_eq!(bm.residue_overrides.as_ref().and_then(|v| v.get("hidden")).and_then(|v| v.as_array()).map(|a| a.len()), Some(1));
    assert_eq!(
        bm.scene_appearance.as_ref().and_then(|v| v.get("components")).and_then(|v| v.get("cartoon")).and_then(|v| v.get("visible")).and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        bm.scene_appearance.as_ref().and_then(|v| v.get("components")).and_then(|v| v.get("surface")).and_then(|v| v.get("visible")).and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        bm.residue_label_config.as_ref().and_then(|v| v.get("scope")).and_then(|v| v.as_str()),
        Some("interacting")
    );

    let loaded = core_b
        .load_project(&archive_bytes, Some(&tmp.0))
        .expect("load_project with external xtc present");
    assert!(loaded.integrity.verified);
    let loaded_bm = loaded.manifest.bookmark.as_ref().expect("loaded bookmark present");
    assert_eq!(loaded_bm.scene_appearance, bm.scene_appearance);
    assert_eq!(loaded_bm.residue_label_config, bm.residue_label_config);
    assert_eq!(loaded.restored_ligands_count, 1);
    assert_eq!(loaded.restored_run_ids, vec![dock_res.run_id]);
    assert_eq!(loaded.restored_batch_ids, vec![batch_report.batch_id.clone()]);
    assert_eq!(loaded.restored_md_sessions.len(), 2);
    assert_eq!(
        loaded.active_docking_result.as_ref().map(|r| r.poses.len()),
        Some(dock_res.poses.len())
    );
    assert_eq!(loaded.active_md_report.as_ref(), Some(&ext_report));

    // Embedded session & external session both work interactively
    assert!(core_b
        .read_md_frame(&md_small.session_id, 2, kite_proto::MdAlignMode::Ca, 1)
        .is_ok());
    assert!(core_b
        .read_md_frame(&md_ext.session_id, 5, kite_proto::MdAlignMode::Ca, 2)
        .is_ok());

    // Counter rebasing prevents ID collisions after loading
    let next_run = core_b
        .run_docking_job(DockingJobSpec {
            complex_id: "CUST_2HYY".to_string(),
            ligand_id: Some(lig_id.clone()),
            grid_box: gbox,
            profile: KiteProfile::Hop,
            pipeline: ApexPipeline::Dock,
            num_modes: 2,
            execution: ExecutionConfig {
                kite_bin_path: Some(mock_str),
                ..Default::default()
            },
            ..Default::default()
        })
        .expect("run after load");
    assert!(next_run.run_id > dock_res.run_id);

    // 6. Now delete external_large.xtc and load into core_c:
    // Verify warning is emitted, cached report still loads, and detached session succeeds on frame 0!
    fs::remove_file(&ext_xtc).expect("remove external xtc");
    let core_c = StudioCore::new(fixtures_dir());
    let loaded_detached = core_c
        .load_project(&archive_bytes, Some(&tmp.0))
        .expect("load_project detached fallback");
    assert!(loaded_detached.integrity.verified);
    assert_eq!(loaded_detached.integrity.missing_external_trajectories.len(), 1);
    assert_eq!(loaded_detached.active_md_report.as_ref(), Some(&ext_report));
    assert!(core_c
        .read_md_frame(&md_small.session_id, 2, kite_proto::MdAlignMode::Ca, 3)
        .is_ok());
    assert!(core_c
        .read_md_frame(&md_ext.session_id, 0, kite_proto::MdAlignMode::Ca, 4)
        .is_ok());
    assert!(core_c
        .read_md_frame(&md_ext.session_id, 1, kite_proto::MdAlignMode::Ca, 5)
        .is_err());
}

#[test]
fn tampered_blob_and_malicious_zip_are_rejected_without_mutating_state() {
    let core = StudioCore::new(fixtures_dir());
    let lig_resp = core
        .register_ligands(UploadLigandsRequest {
            filename: "keep.sdf".to_string(),
            content: MINI_SDF.to_string(),
            format: None,
        })
        .expect("seed ligand");
    let orig_lig_id = lig_resp.added[0].ligand_id.clone();

    let (archive_bytes, _) = core
        .save_project(ProjectSaveRequest::default())
        .expect("save archive");

    // Flip 1 byte in a verified blob and re-pack ZIP (valid CRC, invalid SHA-256)
    let mut entries: Vec<(String, Vec<u8>)> = read_zip_stored(&archive_bytes, 4096, 64 * 1024 * 1024)
        .expect("unpack valid zip")
        .into_iter()
        .collect();
    let blob_entry = entries
        .iter_mut()
        .find(|(k, _)| k.starts_with("blobs/"))
        .expect("at least one blob");
    blob_entry.1[0] ^= 0x01;
    let tampered_zip = write_zip_stored_owned(&entries).expect("repack tampered zip");

    let target_core = StudioCore::new(fixtures_dir());
    target_core
        .register_ligands(UploadLigandsRequest {
            filename: "existing.sdf".to_string(),
            content: MINI_SDF.to_string(),
            format: None,
        })
        .expect("pre-existing ligand");

    let err = target_core
        .load_project(&tampered_zip, None)
        .expect_err("tampered blob must be rejected");
    assert_eq!(err.to_structured_error().code, KiteErrorCode::ProjectIntegrityFailed);
    // Live session remains untouched after rejection
    let still_here = target_core.list_ligands();
    assert_eq!(still_here.len(), 1);
    assert_eq!(still_here[0].ligand_id, orig_lig_id);

    // Raw invalid ZIP bytes rejected as InvalidProjectArchive
    let bad_zip = target_core
        .load_project(b"not-a-zip", None)
        .expect_err("non-zip rejected");
    assert!(matches!(bad_zip, CoreError::InvalidProjectArchive(_)));
}
