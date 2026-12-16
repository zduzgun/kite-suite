use std::fmt::Write as _;
use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

use kite_md::{export_md_csv, write_dcd, write_xtc_frame, MdSession, MdTopology};
use kite_proto::{
    decode_trajectory_frame, FrameKind, MdAlignMode, MdAnalyzeRequest, MdExportKind, MdFormat,
};

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "kite_md_test_{name}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn load_2hyy_gro_and_coords() -> (String, MdTopology, Vec<f32>) {
    let pdb_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/2HYY.pdb");
    let pdb_text = std::fs::read_to_string(&pdb_path).expect("2HYY.pdb");
    let full_topo = MdTopology::from_text("2HYY.pdb", &pdb_text, false, Some("STI")).unwrap();
    let raw_coords = full_topo.reference_solute_coords();

    // Format a genuine GROMACS .gro file (coords in nm) preserving protein + STI + waters
    let mut gro = String::new();
    let _ = writeln!(gro, "2HYY Human ABL1 Kinase + STI in water");
    let _ = writeln!(gro, "{}", full_topo.solute_atoms.len());
    for (i, a) in full_topo.solute_atoms.iter().enumerate() {
        let _ = writeln!(
            gro,
            "{:>5}{:<5}{:>5}{:>5}{:>8.3}{:>8.3}{:>8.3}",
            a.res_seq,
            a.res_name,
            a.name,
            (i + 1) % 100_000,
            raw_coords[i * 3] * 0.1,
            raw_coords[i * 3 + 1] * 0.1,
            raw_coords[i * 3 + 2] * 0.1,
        );
    }
    let _ = writeln!(gro, "   8.00000   8.00000   8.00000");

    (gro, full_topo, raw_coords)
}

fn rotate_about_z_and_translate(coords: &[f32], angle_rad: f32, shift: [f32; 3]) -> Vec<f32> {
    let (s, c) = angle_rad.sin_cos();
    let mut out = coords.to_vec();
    for p in out.as_chunks_mut::<3>().0 {
        let x = p[0];
        let y = p[1];
        let z = p[2];
        p[0] = c * x - s * y + shift[0];
        p[1] = s * x + c * y + shift[1];
        p[2] = z + shift[2];
    }
    out
}

#[test]
fn gro_plus_xtc_streaming_pbc_kabsch_rmsd_rmsf_sasa_hbonds_and_proto_packet() {
    let dir = make_temp_dir("gro_xtc");
    let (gro_text, full_topo, ref_raw) = load_2hyy_gro_and_coords();
    let gro_path = dir.join("2hyy.gro");
    std::fs::write(&gro_path, &gro_text).unwrap();

    // Build 5-frame XTC:
    // Frame 0: original coords
    // Frame 1: rotated 45 deg + shifted [14, -9, 6] + ligand shifted by +2.0 A along X
    // Frame 2: ligand wrapped across 80 A periodic box (+80 A) + rotated -30 deg
    // Frame 3: rotated 90 deg, ligand back near 0 with slight pocket perturbation
    // Frame 4: identical to frame 0 + shifted +10 A along Z
    let box_mat = [80.0f32, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0, 80.0];
    let f0 = ref_raw.clone();

    let mut f1 = rotate_about_z_and_translate(&ref_raw, std::f32::consts::FRAC_PI_4, [14.0, -9.0, 6.0]);
    // Compute shift of +2.0 A in original frame and apply rotated shift to STI atoms in f1
    for (i, a) in full_topo.solute_atoms.iter().enumerate() {
        if a.res_name == "STI" {
            let (s, c) = std::f32::consts::FRAC_PI_4.sin_cos();
            f1[i * 3] += c * 2.0;
            f1[i * 3 + 1] += s * 2.0;
        }
    }

    let mut f2 = rotate_about_z_and_translate(&ref_raw, -std::f32::consts::FRAC_PI_6, [-6.0, 11.0, 3.0]);
    for (i, a) in full_topo.solute_atoms.iter().enumerate() {
        if a.res_name == "STI" {
            f2[i * 3] += 80.0; // PBC periodic image wrap!
        }
    }

    let mut f3 = rotate_about_z_and_translate(&ref_raw, std::f32::consts::FRAC_PI_2, [2.0, 2.0, -5.0]);
    for (i, a) in full_topo.solute_atoms.iter().enumerate() {
        if a.res_seq == 318 && a.name == "CA" {
            f3[i * 3 + 2] += 1.5; // local residue fluctuation for RMSF check
        }
    }

    let f4 = rotate_about_z_and_translate(&ref_raw, 0.0, [0.0, 0.0, 10.0]);

    let xtc_path = dir.join("traj.xtc");
    {
        let mut w = BufWriter::new(File::create(&xtc_path).unwrap());
        for (idx, frame) in [&f0, &f1, &f2, &f3, &f4].iter().enumerate() {
            write_xtc_frame(
                &mut w,
                (idx as i32) * 1000,
                (idx as f32) * 10.0,
                box_mat,
                frame,
                1000.0,
            )
            .unwrap();
        }
    }

    let session = MdSession::open_files(
        "md_2hyy_xtc".to_string(),
        &gro_path,
        Some(&xtc_path),
        true,
        Some("STI"),
    )
    .unwrap();
    let summary = session.summary();
    assert_eq!(summary.topology_format, MdFormat::Gro);
    assert_eq!(summary.trajectory_format, MdFormat::Xtc);
    assert_eq!(summary.frame_count, 5);
    assert!(summary.solvent_stripped);
    assert_eq!(summary.ligand_res.as_deref(), Some("STI"));
    assert!(summary.ligand_atoms >= 37);
    assert!(summary.solute_atoms < summary.total_atoms);
    assert_eq!(summary.dt_ps, 10.0);

    // O(1) seek to frame 4 -> Kabsch alignment recovers frame 0 within XTC quantization (0.02 A)
    let packet = session
        .read_frame_packet(4, MdAlignMode::Ca, 707)
        .unwrap();
    let decoded = decode_trajectory_frame(&packet).unwrap();
    assert_eq!(decoded.header.kind, FrameKind::TrajectoryFrame);
    assert_eq!(decoded.header.request_id, 707);
    assert_eq!(decoded.frame_index, 4);
    assert_eq!(decoded.total_frames, 5);
    assert_eq!(decoded.step, 4000);
    assert_eq!(decoded.time_ps, 40.0);
    assert_eq!(decoded.atom_count as usize, summary.solute_atoms);
    assert!(decoded.rmsd_angstrom.unwrap() < 0.03);
    assert!(decoded.rg_angstrom.unwrap() > 14.0);

    // Canonical PDB emission keeps 1:1 solute atom count
    let top_pdb = session.topology_pdb().unwrap();
    let atom_lines = top_pdb
        .lines()
        .filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
        .count();
    assert_eq!(atom_lines, summary.solute_atoms);

    // Run full MD analytics
    let req = MdAnalyzeRequest {
        session_id: "md_2hyy_xtc".to_string(),
        align_mode: MdAlignMode::Ca,
        reference_frame: 0,
        stride: 1,
        start_frame: 0,
        end_frame: None,
        compute_sasa: true,
        sasa_max_samples: 10,
        hbond_cutoff_angstrom: 3.5,
        metal_cutoff_angstrom: 2.8,
    };
    let report = session.analyze(&req).unwrap();
    assert_eq!(report.analyzed_frames, 5);
    // Frame 1 rotated receptor has near-zero backbone RMSD, while ligand RMSD reflects the +2.0 A displacement!
    assert!(report.frames[1].backbone_rmsd_angstrom < 0.04);
    let lig_rmsd_1 = report.frames[1].ligand_rmsd_angstrom.unwrap();
    assert!((lig_rmsd_1 - 2.0).abs() < 0.1, "got {lig_rmsd_1}");

    // Frame 2 wrapped ligand by +80 A box -> PBC unwrapping brings ligand back to pocket (~0 A RMSD)
    assert!(report.frames[2].backbone_rmsd_angstrom < 0.04);
    let lig_rmsd_2 = report.frames[2].ligand_rmsd_angstrom.unwrap();
    assert!(lig_rmsd_2 < 0.1, "PBC unwrap failed, got {lig_rmsd_2}");

    // Frame 3 perturbed residue 318 CA should stand out in RMSF vs zero-motion residues
    let met318 = report
        .rmsf
        .iter()
        .find(|r| r.res_seq == 318)
        .expect("MET 318 RMSF");
    assert!(met318.rmsf_angstrom > 0.3, "expected >0.3 A RMSF at perturbed MET 318, got {}", met318.rmsf_angstrom);
    assert!(met318.is_pocket);

    // SASA & buried SASA populated and positive
    assert!(report.mean_sasa_angstrom2.unwrap() > 4000.0);
    assert!(report.mean_buried_sasa_angstrom2.unwrap() > 200.0);
    // H-bond occupancies populated (MET318 / THR315 / GLU286 / ASP381 with STI)
    assert!(!report.hbonds.is_empty());
    assert!(report.hbonds[0].occupancy_pct >= 60.0);

    // Verify all 3 CSV exports
    for kind in [MdExportKind::TimeSeries, MdExportKind::Rmsf, MdExportKind::Contacts] {
        let (fname, mime, bytes) = export_md_csv(&report, kind);
        assert!(fname.ends_with(".csv"));
        assert_eq!(mime, "text/csv; charset=utf-8");
        assert!(bytes.len() > 64);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dcd_little_and_big_endian_and_multi_model_pdb_with_metal_coordination() {
    let dir = make_temp_dir("dcd_metal");
    // Synthetic metalloprotein: 3 residues (Chain A HIS 10, CYS 11, ASP 12) + 1 ligand LIG + ZN ion
    let model0 = "\
ATOM      1  N   HIS A  10       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  HIS A  10       1.450   0.000   0.000  1.00  0.00           C
ATOM      3  C   HIS A  10       2.050   1.380   0.000  1.00  0.00           C
ATOM      4  O   HIS A  10       1.400   2.400   0.000  1.00  0.00           O
ATOM      5  NE2 HIS A  10       4.200   0.200   0.000  1.00  0.00           N
ATOM      6  N   CYS A  11       3.350   1.420   0.000  1.00  0.00           N
ATOM      7  CA  CYS A  11       4.100   2.660   0.000  1.00  0.00           C
ATOM      8  C   CYS A  11       5.580   3.650   0.000  1.00  0.00           C
ATOM      9  O   CYS A  11       6.050   4.720   0.000  1.00  0.00           O
ATOM     10  SG  CYS A  11       6.200   2.050   0.100  1.00  0.00           S
ATOM     11  N   ASP A  12       6.300   3.550   0.000  1.00  0.00           N
ATOM     12  CA  ASP A  12       7.750   3.500   0.000  1.00  0.00           C
ATOM     13  C   ASP A  12       8.350   4.880   0.000  1.00  0.00           C
ATOM     14  O   ASP A  12       7.700   5.900   0.000  1.00  0.00           O
ATOM     15  OD1 ASP A  12       6.200   0.100   1.900  1.00  0.00           O
HETATM   16 ZN    ZN A 201       6.100   0.200   0.050  1.00  0.00          ZN
HETATM   17  C1  LIG L   1       9.200   0.200   0.100  1.00  0.00           C
HETATM   18  N1  LIG L   1       8.100   0.200   0.100  1.00  0.00           N
HETATM   19  O1  LIG L   1      10.400   0.200   0.100  1.00  0.00           O
HETATM   20  C2  LIG L   1       9.200   1.500   0.100  1.00  0.00           C
";
    let top_path = dir.join("metal.pdb");
    std::fs::write(&top_path, model0).unwrap();

    let topo = MdTopology::from_file(&top_path, true, Some("LIG")).unwrap();
    assert_eq!(topo.metal_indices.len(), 1);
    let base = topo.reference_solute_coords();

    // Frame 1 rotated rigidly + ligand N1 coordinated to ZN in frame 1 (6.1+1.9 = 8.0 -> dist 2.0 A -> coordinated!), moved far in frame 2
    let f0 = base.clone();
    let f1 = rotate_about_z_and_translate(&base, 0.5, [5.0, -3.0, 2.0]);
    let mut f2 = base.clone();
    // Move LIG.N1 away from ZN in frame 2 so LIG.N1 has ~66.7% occupancy while HIS/CYS/ASP stay 100%
    f2[17 * 3] = 12.0;

    for (tag, le) in [("le", true), ("be", false)] {
        let dcd_path = dir.join(format!("traj_{tag}.dcd"));
        {
            let mut w = BufWriter::new(File::create(&dcd_path).unwrap());
            let cell = Some([50.0f32, 90.0, 50.0, 90.0, 90.0, 50.0]);
            write_dcd(
                &mut w,
                le,
                2.0,
                &[&f0, &f1, &f2],
                &[cell, cell, cell],
            )
            .unwrap();
        }
        let session = MdSession::open_files(
            format!("md_dcd_{tag}"),
            &top_path,
            Some(&dcd_path),
            true,
            Some("LIG"),
        )
        .unwrap();
        let report = session
            .analyze(&MdAnalyzeRequest {
                session_id: format!("md_dcd_{tag}"),
                align_mode: MdAlignMode::Backbone,
                compute_sasa: false,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(report.analyzed_frames, 3);
        assert!(report.frames[1].backbone_rmsd_angstrom < 1.0e-3);
        assert_eq!(report.metals.len(), 1);
        let zn = &report.metals[0];
        assert_eq!(zn.coord_numbers, vec![4, 4, 3]);
        assert!(zn.donors.iter().any(|d| d.donor_atom == "NE2" && (d.occupancy_pct - 100.0).abs() < 0.1));
        assert!(zn.donors.iter().any(|d| d.donor_atom == "N1" && (d.occupancy_pct - 66.666).abs() < 1.0));
    }

    // Multi-MODEL PDB trajectory test
    let mut multi_pdb = String::new();
    for (idx, coords) in [&f0, &f1, &f2].iter().enumerate() {
        let _ = writeln!(multi_pdb, "MODEL     {:>4}", idx + 1);
        let body = topo.emit_solute_pdb(coords).unwrap();
        for l in body.lines() {
            if l.starts_with("ATOM  ") || l.starts_with("HETATM") {
                let _ = writeln!(multi_pdb, "{l}");
            }
        }
        multi_pdb.push_str("ENDMDL\n");
    }
    let multi_path = dir.join("multi.pdb");
    std::fs::write(&multi_path, &multi_pdb).unwrap();

    let pdb_session =
        MdSession::open_files("md_multi_pdb".to_string(), &multi_path, None, true, Some("LIG"))
            .unwrap();
    assert_eq!(pdb_session.summary().frame_count, 3);
    assert_eq!(pdb_session.summary().trajectory_format, MdFormat::Pdb);
    let pdb_rep = pdb_session
        .analyze(&MdAnalyzeRequest {
            session_id: "md_multi_pdb".to_string(),
            compute_sasa: false,
            ..Default::default()
        })
        .unwrap();
    assert!(pdb_rep.frames[1].backbone_rmsd_angstrom < 0.02);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn smoothed_frame_reduces_oscillation_jitter_and_preserves_metadata() {
    let dir = make_temp_dir("smooth_xtc");
    let (gro_text, full_topo, ref_raw) = load_2hyy_gro_and_coords();
    let gro_path = dir.join("2hyy.gro");
    std::fs::write(&gro_path, &gro_text).unwrap();

    let lig_idx = full_topo
        .solute_atoms
        .iter()
        .position(|a| a.res_name == "STI")
        .expect("STI ligand atom");

    // 7 frames with rapid +1.0 / -1.0 A ligand X oscillation around reference
    let box_mat = [80.0f32, 0.0, 0.0, 0.0, 80.0, 0.0, 0.0, 0.0, 80.0];
    let deltas = [0.0f32, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let xtc_path = dir.join("smooth_osc.xtc");
    {
        let mut w = BufWriter::new(File::create(&xtc_path).unwrap());
        for (idx, &delta) in deltas.iter().enumerate() {
            let mut coords = ref_raw.clone();
            for (i, a) in full_topo.solute_atoms.iter().enumerate() {
                if a.res_name == "STI" {
                    coords[i * 3] += delta;
                }
            }
            write_xtc_frame(
                &mut w,
                (idx as i32) * 1000,
                (idx as f32) * 10.0,
                box_mat,
                &coords,
                1000.0,
            )
            .unwrap();
        }
    }

    let session = MdSession::open_files(
        "md_smooth_test".to_string(),
        &gro_path,
        Some(&xtc_path),
        true,
        Some("STI"),
    )
    .unwrap();

    // Window 0 matches unsmoothed read_frame_packet
    let p_raw = session.read_frame_packet(3, MdAlignMode::Backbone, 11).unwrap();
    let p_w0 = session
        .read_frame_packet_smoothed(3, MdAlignMode::Backbone, 0, 11)
        .unwrap();
    let d_raw = decode_trajectory_frame(&p_raw).unwrap();
    let d_w0 = decode_trajectory_frame(&p_w0).unwrap();
    assert_eq!(d_w0.coords, d_raw.coords);

    // Window 2 averages frames [1..=5] -> (+1 -1 +1 -1 +1)/5 = +0.20 A amplitude (down from 1.00 A)
    let p_w2 = session
        .read_frame_packet_smoothed(3, MdAlignMode::Backbone, 2, 22)
        .unwrap();
    let d_w2 = decode_trajectory_frame(&p_w2).unwrap();
    assert_eq!(d_w2.header.request_id, 22);
    assert_eq!(d_w2.frame_index, 3);
    assert_eq!(d_w2.total_frames, 7);
    assert_eq!(d_w2.step, 3000);
    assert!((d_w2.time_ps - 30.0).abs() < 1.0e-3);
    assert_eq!(d_w2.atom_count as usize, session.summary().solute_atoms);

    let unsmoothed_dev = (d_w0.coords[lig_idx * 3] - ref_raw[lig_idx * 3]).abs();
    let smoothed_dev = (d_w2.coords[lig_idx * 3] - ref_raw[lig_idx * 3]).abs();
    assert!(
        unsmoothed_dev > 0.85,
        "expected ~1.0 A unsmoothed deviation, got {unsmoothed_dev}"
    );
    assert!(
        smoothed_dev < 0.45,
        "expected smoothed window=2 deviation < 0.45 A, got {smoothed_dev}"
    );

    // Adjacent reads exercise PreparedFrameCache cleanly
    for idx in [2usize, 3, 4] {
        let pkt = session
            .read_frame_packet_smoothed(idx, MdAlignMode::Backbone, 2, 99)
            .unwrap();
        let dec = decode_trajectory_frame(&pkt).unwrap();
        assert_eq!(dec.frame_index as usize, idx);
        assert!(dec.coords.iter().all(|v| v.is_finite()));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn local_md_samples_when_present() {
    let sample_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../md_sample");
    if !sample_root.is_dir() {
        return;
    }

    let mut sample_dirs: Vec<PathBuf> = std::fs::read_dir(&sample_root)
        .expect("read md_sample directory")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|dir| dir.is_dir() && dir.join("md_pbc.gro").is_file() && dir.join("md_pbc.xtc").is_file())
        .collect();
    sample_dirs.sort();
    if sample_dirs.is_empty() {
        return;
    }

    for dir in sample_dirs {
        let name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("sample")
            .to_string();
        let gro = dir.join("md_pbc.gro");
        let xtc = dir.join("md_pbc.xtc");

        let session = MdSession::open_files(name.clone(), &gro, Some(&xtc), true, None)
            .unwrap_or_else(|e| panic!("failed opening {name}: {e}"));
        let summary = session.summary();
        assert!(
            summary.frame_count >= 10,
            "{name} expected >= 10 frames, got {}",
            summary.frame_count
        );
        assert!(
            summary.solute_atoms > 100,
            "{name} expected > 100 solute atoms, got {}",
            summary.solute_atoms
        );
        let duration_ps = summary.end_time_ps - summary.start_time_ps;

        let raw0 = session
            .trajectory
            .read_raw_frame(0)
            .expect("raw frame 0 should decode");
        assert!(raw0.coords_angstrom.iter().all(|v| v.is_finite()));

        let probe_indices = [0usize, summary.frame_count / 2, summary.frame_count - 1];
        for (req_offset, &idx) in probe_indices.iter().enumerate() {
            let bytes = session
                .read_frame_packet(idx, MdAlignMode::Backbone, (req_offset + 1) as u64)
                .unwrap_or_else(|e| panic!("{name} frame {idx} read failed: {e}"));
            let decoded = decode_trajectory_frame(&bytes)
                .unwrap_or_else(|e| panic!("{name} frame {idx} decode failed: {e}"));
            assert_eq!(decoded.header.kind, FrameKind::TrajectoryFrame);
            assert_eq!(decoded.atom_count as usize, summary.solute_atoms);
            assert_eq!(decoded.coords.len(), summary.solute_atoms * 3);
            assert!(
                decoded.coords.iter().all(|v| v.is_finite()),
                "{name} frame {idx} had non-finite coords"
            );
        }

        let report = session
            .analyze(&MdAnalyzeRequest {
                session_id: name.clone(),
                align_mode: MdAlignMode::Backbone,
                reference_frame: 0,
                stride: 10,
                start_frame: 0,
                end_frame: None,
                compute_sasa: true,
                sasa_max_samples: 20,
                hbond_cutoff_angstrom: 3.5,
                metal_cutoff_angstrom: 2.8,
            })
            .unwrap_or_else(|e| panic!("{name} analyze failed: {e}"));

        assert!(
            report.analyzed_frames >= 2,
            "{name} expected >= 2 analyzed frames, got {}",
            report.analyzed_frames
        );
        assert!(
            report.mean_backbone_rmsd_angstrom.is_finite()
                && report.mean_backbone_rmsd_angstrom >= 0.0
        );
        assert!(report.mean_rg_angstrom.is_finite() && report.mean_rg_angstrom > 5.0);
        if let Some(lig_rmsd) = report.mean_ligand_rmsd_angstrom {
            assert!(lig_rmsd.is_finite() && lig_rmsd >= 0.0);
        }
        assert!(!report.rmsf.is_empty());
        let mean_sasa = report
            .mean_sasa_angstrom2
            .unwrap_or_else(|| panic!("{name} expected mean_sasa_angstrom2"));
        assert!(
            mean_sasa.is_finite() && mean_sasa > 500.0,
            "{name} expected > 500 A^2 SASA, got {mean_sasa}"
        );

        let metal_donors: Vec<String> = report
            .metals
            .first()
            .map(|m| {
                m.donors
                    .iter()
                    .map(|d| format!("{}.{}({:.0}%)", d.donor_label, d.donor_atom, d.occupancy_pct))
                    .collect()
            })
            .unwrap_or_default();

        if summary.frame_count >= 25 {
            let smooth_t0 = std::time::Instant::now();
            for idx in 10usize..20usize {
                let pkt = session
                    .read_frame_packet_smoothed(idx, MdAlignMode::Backbone, 5, (idx + 100) as u64)
                    .unwrap_or_else(|e| panic!("{name} smoothed frame {idx} failed: {e}"));
                let dec = decode_trajectory_frame(&pkt)
                    .unwrap_or_else(|e| panic!("{name} smoothed decode {idx} failed: {e}"));
                assert_eq!(dec.frame_index as usize, idx);
                assert_eq!(dec.atom_count as usize, summary.solute_atoms);
                assert!(dec.coords.iter().all(|v| v.is_finite()));
            }
            let smooth_ms = smooth_t0.elapsed().as_secs_f64() * 1000.0;
            println!(
                "[LOCAL MD SMOOTH] {name}: 10 frames @ smooth=5 took {smooth_ms:.1} ms ({:.2} ms/frame)",
                smooth_ms / 10.0
            );
        }

        println!(
            "[LOCAL MD] {name}: frames={} ({:.1} ns), solute_atoms={}, metal={:?}, mean_bb_rmsd={:.2} A, mean_rg={:.2} A, mean_sasa={:.0} A^2, hbonds={}, metal_donors={:?}, analyze={} ms",
            summary.frame_count,
            duration_ps / 1000.0,
            summary.solute_atoms,
            summary.metal_labels,
            report.mean_backbone_rmsd_angstrom,
            report.mean_rg_angstrom,
            mean_sasa,
            report.hbonds.len(),
            metal_donors,
            report.compute_ms
        );
    }
}
