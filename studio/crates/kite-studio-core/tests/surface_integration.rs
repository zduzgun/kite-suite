use std::collections::HashMap;
use std::f32::consts::PI;
use std::path::PathBuf;

use kite_proto::{
    decode_mesh_chunk_frame, FrameKind, MolecularSurfaceRequest, SurfaceCarveMode, SurfaceMode,
    SurfaceScope,
};
use kite_studio_core::{surface::compute_surface_for_spheres_for_test, StudioCore};

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn check_manifold_and_stats(positions: &[f32], normals: &[f32], indices: &[u32]) -> (usize, f64, usize) {
    assert!(!positions.is_empty());
    assert_eq!(positions.len(), normals.len());
    assert!(indices.len() >= 12 && indices.len().is_multiple_of(3));

    let mut directed_edges: HashMap<(u32, u32), usize> = HashMap::new();
    let mut signed_volume6 = 0.0_f64;
    let mut outward_aligned = 0usize;
    let tri_count = indices.len() / 3;

    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert_ne!(a, c);
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            *directed_edges.entry((u, v)).or_insert(0) += 1;
        }
        let pa = &positions[(a as usize) * 3..(a as usize) * 3 + 3];
        let pb = &positions[(b as usize) * 3..(b as usize) * 3 + 3];
        let pc = &positions[(c as usize) * 3..(c as usize) * 3 + 3];
        let ax = f64::from(pa[0]);
        let ay = f64::from(pa[1]);
        let az = f64::from(pa[2]);
        let bx = f64::from(pb[0]);
        let by = f64::from(pb[1]);
        let bz = f64::from(pb[2]);
        let cx = f64::from(pc[0]);
        let cy = f64::from(pc[1]);
        let cz = f64::from(pc[2]);

        let cpx = by * cz - bz * cy;
        let cpy = bz * cx - bx * cz;
        let cpz = bx * cy - by * cx;
        signed_volume6 += ax * cpx + ay * cpy + az * cpz;

        let e1x = bx - ax;
        let e1y = by - ay;
        let e1z = bz - az;
        let e2x = cx - ax;
        let e2y = cy - ay;
        let e2z = cz - az;
        let fnx = e1y * e2z - e1z * e2y;
        let fny = e1z * e2x - e1x * e2z;
        let fnz = e1x * e2y - e1y * e2x;

        let na = &normals[(a as usize) * 3..(a as usize) * 3 + 3];
        if fnx * f64::from(na[0]) + fny * f64::from(na[1]) + fnz * f64::from(na[2]) > 0.0 {
            outward_aligned += 1;
        }
    }

    let mut bad_edges = 0usize;
    for (&(u, v), &count) in &directed_edges {
        if count != 1 || directed_edges.get(&(v, u)).copied() != Some(1) {
            bad_edges += 1;
        }
    }
    assert_eq!(bad_edges, 0, "surface mesh must have 0 boundary/non-manifold edges");
    assert!(
        signed_volume6 > 0.0,
        "closed surface mesh must have positive outward volume (got {})",
        signed_volume6 / 6.0
    );
    let align_ratio = (outward_aligned as f64) / (tri_count as f64);
    assert!(
        align_ratio >= 0.99,
        "at least 99% of faces must align with vertex normals (got {:.2}%, {outward_aligned}/{tri_count})",
        align_ratio * 100.0
    );

    (bad_edges, signed_volume6 / 6.0, tri_count)
}

#[test]
fn single_carbon_atom_ses_and_sasa_match_analytical_sphere() {
    let (pos, norm, idx, metrics) =
        compute_surface_for_spheres_for_test(&[(0.0, 0.0, 0.0, "C")], SurfaceMode::Ses, 1.4, 0.35, 6);

    let (bad_edges, vol, _) = check_manifold_and_stats(&pos, &norm, &idx);
    assert_eq!(bad_edges, 0, "SES sphere must be strictly watertight");
    assert!(
        norm.as_chunks::<3>()
            .0
            .iter()
            .all(|n| (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-4),
        "Smoothed vertex normals must remain unit-length"
    );

    let expected_vol = (4.0_f64 / 3.0) * std::f64::consts::PI * 1.70_f64.powi(3);
    let rel_vol_err = (vol - expected_vol).abs() / expected_vol;
    assert!(
        rel_vol_err < 0.08,
        "SES sphere volume {vol:.2} should match {expected_vol:.2} within 8% (err={rel_vol_err:.3})"
    );

    let expected_sasa = 4.0 * PI * (1.70 + 1.40_f32).powi(2);
    let sasa_err = (metrics.total_sasa_angstrom2 - expected_sasa).abs() / expected_sasa;
    assert!(
        sasa_err < 0.03,
        "Shrake-Rupley SASA {} should match analytical {expected_sasa:.2} within 3%",
        metrics.total_sasa_angstrom2
    );
    assert_eq!(metrics.polar_sasa_angstrom2, 0.0);
    assert!(metrics.apolar_sasa_angstrom2 > 115.0);
}

#[test]
fn real_2hyy_4dfr_and_3htb_ses_vdw_sas_have_zero_ligand_clashes_and_watertight_meshes() {
    let core = StudioCore::new(fixtures_dir());

    for cid in ["2HYY", "4DFR", "3HTB"] {
        let ses_req = MolecularSurfaceRequest {
            complex_id: cid.to_string(),
            mode: SurfaceMode::Ses,
            probe_radius: 1.4,
            resolution: 0.50,
            carve_mode: SurfaceCarveMode::None,
            ..Default::default()
        };
        let (frame, ses_metrics) = core
            .compute_molecular_surface(&ses_req, 11)
            .expect("SES surface should compute");
        let decoded = decode_mesh_chunk_frame(&frame).expect("MeshChunk decode");
        assert_eq!(decoded.header.kind, FrameKind::MeshChunk);
        assert_eq!(decoded.metrics, ses_metrics);
        assert_eq!(decoded.vertex_sasa.len(), decoded.positions.len() / 3);
        assert!(decoded.vertex_sasa.iter().all(|v| (0.0..=1.0).contains(v)));

        let (bad_edges, vol, _) =
            check_manifold_and_stats(&decoded.positions, &decoded.normals, &decoded.indices);
        assert_eq!(bad_edges, 0, "{cid} SES mesh must be watertight");
        assert!(vol > 1000.0, "{cid} SES volume must be positive ({vol})");

        assert_eq!(
            ses_metrics.clashing_ligand_atoms, 0,
            "{cid} SES must have zero ligand atom clashes"
        );
        let clearance = ses_metrics
            .min_ligand_clearance_angstrom
            .expect("fixture has crystal ligand");
        assert!(
            clearance > 0.5,
            "{cid} SES min ligand clearance {clearance:.3} Å must be > 0.5 Å"
        );
        assert!(
            ses_metrics.total_sasa_angstrom2 > 4000.0,
            "{cid} total SASA {} should exceed 4000 Å^2",
            ses_metrics.total_sasa_angstrom2
        );
        assert!(
            ses_metrics.buried_sasa_angstrom2 > 80.0,
            "{cid} buried ligand ΔSASA {} should exceed 80 Å^2",
            ses_metrics.buried_sasa_angstrom2
        );

        // vdW surface
        let vdw_req = MolecularSurfaceRequest {
            complex_id: cid.to_string(),
            mode: SurfaceMode::Vdw,
            resolution: 0.55,
            ..Default::default()
        };
        let (_, vdw_metrics) = core
            .compute_molecular_surface(&vdw_req, 12)
            .expect("vdW surface should compute");
        assert_eq!(vdw_metrics.clashing_ligand_atoms, 0);
        assert!(
            vdw_metrics.min_ligand_clearance_angstrom.unwrap() > 0.8,
            "{cid} vdW min clearance must exceed 0.8 Å"
        );

        // SAS surface area vs Shrake-Rupley SASA
        let sas_req = MolecularSurfaceRequest {
            complex_id: cid.to_string(),
            mode: SurfaceMode::Sas,
            probe_radius: 1.4,
            resolution: 0.55,
            ..Default::default()
        };
        let (_, sas_metrics) = core
            .compute_molecular_surface(&sas_req, 13)
            .expect("SAS surface should compute");
        let area_diff = (sas_metrics.mesh_area_angstrom2 - sas_metrics.total_sasa_angstrom2).abs()
            / sas_metrics.total_sasa_angstrom2;
        assert!(
            area_diff < 0.12,
            "{cid} SAS mesh area ({}) should agree closely with Shrake-Rupley SASA ({})",
            sas_metrics.mesh_area_angstrom2,
            sas_metrics.total_sasa_angstrom2
        );

        // Preset cutaway carve remains strictly watertight
        let carve_req = MolecularSurfaceRequest {
            complex_id: cid.to_string(),
            mode: SurfaceMode::Ses,
            carve_mode: SurfaceCarveMode::Preset,
            resolution: 0.55,
            ..Default::default()
        };
        let (carve_frame, carve_metrics) = core
            .compute_molecular_surface(&carve_req, 14)
            .expect("carved SES surface should compute");
        let carve_decoded = decode_mesh_chunk_frame(&carve_frame).expect("carve MeshChunk decode");
        let (carve_bad, _, _) = check_manifold_and_stats(
            &carve_decoded.positions,
            &carve_decoded.normals,
            &carve_decoded.indices,
        );
        assert_eq!(carve_bad, 0, "{cid} carved SES mesh must remain watertight");
        if cid == "3HTB" {
            assert_eq!(
                carve_metrics.clashing_ligand_atoms, 0,
                "3HTB Preset pocket amphitheater must leave ligand atoms free of steric wax clashes"
            );
            let carve_clearance = carve_metrics
                .min_ligand_clearance_angstrom
                .expect("3HTB has crystal ligand");
            assert!(
                carve_clearance > 1.5,
                "3HTB Preset ligand clearance ({carve_clearance:.3} Å) must be > 1.5 Å"
            );
        }
    }
}

#[test]
fn high_smoothness_and_publication_resolution_stay_watertight_and_finite() {
    let core = StudioCore::new(fixtures_dir());
    let req = MolecularSurfaceRequest {
        complex_id: "2HYY".to_string(),
        mode: SurfaceMode::Ses,
        probe_radius: 1.4,
        resolution: 0.35,
        smooth_passes: 10,
        carve_mode: SurfaceCarveMode::None,
        ..Default::default()
    };
    let (frame, metrics) = core
        .compute_molecular_surface(&req, 21)
        .expect("Smoothness 10 2HYY SES surface should compute");
    let decoded = decode_mesh_chunk_frame(&frame).expect("MeshChunk decode");
    assert!(decoded.positions.iter().all(|v| v.is_finite()));
    assert!(decoded.normals.iter().all(|n| n.is_finite()));
    assert!(
        decoded
            .normals
            .as_chunks::<3>()
            .0
            .iter()
            .all(|n| (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-4),
        "Smoothness 10 vertex normals must remain unit-length"
    );
    let (bad_edges, vol, _) =
        check_manifold_and_stats(&decoded.positions, &decoded.normals, &decoded.indices);
    assert_eq!(bad_edges, 0);
    assert!(vol > 1000.0);
    assert_eq!(metrics.clashing_ligand_atoms, 0);
    let clearance = metrics
        .min_ligand_clearance_angstrom
        .expect("2HYY has crystal ligand");
    assert!(
        clearance > 0.5,
        "2HYY SES clearance at Smoothness 10 ({clearance:.3} Å) must be > 0.5 Å"
    );

    let (c_pos, c_norm, c_idx, _) =
        compute_surface_for_spheres_for_test(&[(0.0, 0.0, 0.0, "C")], SurfaceMode::Ses, 1.4, 0.22, 10);
    assert!(c_pos.iter().all(|v| v.is_finite()));
    assert!(
        c_norm
            .as_chunks::<3>()
            .0
            .iter()
            .all(|n| n.iter().all(|x| x.is_finite()) && (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] - 1.0).abs() < 1e-4),
        "0.22 Å / Smoothness 10 sphere normals must remain finite and unit-length"
    );
    let (c_bad, c_vol, _) = check_manifold_and_stats(&c_pos, &c_norm, &c_idx);
    assert_eq!(c_bad, 0);
    let expected_vol = (4.0_f64 / 3.0) * std::f64::consts::PI * 1.70_f64.powi(3);
    let rel_vol_err = (c_vol - expected_vol).abs() / expected_vol;
    assert!(
        rel_vol_err < 0.08,
        "0.22 Å Smoothness 10 SES sphere volume {c_vol:.2} should match {expected_vol:.2} within 8% (err={rel_vol_err:.3})"
    );
}

#[test]
fn ligand_scope_ses_and_vdw_produce_watertight_mesh_and_smooth_polarity() {
    let core = StudioCore::new(fixtures_dir());

    for cid in ["2HYY", "4DFR", "3HTB"] {
        for mode in [SurfaceMode::Ses, SurfaceMode::Vdw] {
            let req = MolecularSurfaceRequest {
                complex_id: cid.to_string(),
                scope: SurfaceScope::Ligand,
                mode,
                probe_radius: if mode == SurfaceMode::Vdw { 0.0 } else { 1.4 },
                resolution: 0.22,
                smooth_passes: 6,
                carve_mode: SurfaceCarveMode::None,
                ..Default::default()
            };
            let (frame, metrics) = core
                .compute_molecular_surface(&req, 31)
                .expect("Ligand scope surface should compute");
            let decoded = decode_mesh_chunk_frame(&frame).expect("Ligand MeshChunk decode");
            assert_eq!(decoded.header.kind, FrameKind::MeshChunk);
            assert_eq!(decoded.metrics, metrics);
            assert_eq!(decoded.vertex_sasa.len(), decoded.positions.len() / 3);
            assert!(decoded.vertex_sasa.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(
                decoded.vertex_sasa.iter().any(|&v| v < 0.20),
                "{cid} {mode:?} ligand polarity should include acceptor oxygen (< 0.20)"
            );
            assert!(
                decoded.vertex_sasa.iter().any(|&v| (0.40..=0.60).contains(&v)),
                "{cid} {mode:?} ligand polarity should include carbon neutral band (0.40..0.60)"
            );
            if cid == "4DFR" {
                let max_pol = decoded.vertex_sasa.iter().copied().fold(0.0_f32, f32::max);
                assert!(
                    max_pol > 0.80,
                    "4DFR {mode:?} MTX polarity should include terminal donor nitrogen (> 0.80), got max {max_pol:.3}"
                );
            } else if cid == "2HYY" {
                let max_pol = decoded.vertex_sasa.iter().copied().fold(0.0_f32, f32::max);
                assert!(
                    max_pol > 0.72,
                    "2HYY {mode:?} STI polarity should include nitrogen donor/ring-N band (> 0.72), got max {max_pol:.3}"
                );
            }

            let (bad_edges, vol, _) =
                check_manifold_and_stats(&decoded.positions, &decoded.normals, &decoded.indices);
            assert_eq!(bad_edges, 0, "{cid} {mode:?} ligand mesh must be watertight");
            assert!(vol > 100.0, "{cid} {mode:?} ligand volume must be positive ({vol})");
        }
    }

    let complex = core.load_complex("2HYY").expect("2HYY complex");
    let shifted_coords: Vec<[f32; 3]> = complex
        .ligand_atoms
        .iter()
        .map(|a| [a.x + 5.0, a.y - 3.0, a.z + 2.0])
        .collect();
    let shifted_req = MolecularSurfaceRequest {
        complex_id: "2HYY".to_string(),
        scope: SurfaceScope::Ligand,
        mode: SurfaceMode::Ses,
        probe_radius: 1.4,
        resolution: 0.22,
        smooth_passes: 6,
        centered_ligand_coords: Some(shifted_coords),
        ..Default::default()
    };
    let (shifted_frame, _) = core
        .compute_molecular_surface(&shifted_req, 32)
        .expect("Shifted ligand surface");
    let shifted_decoded = decode_mesh_chunk_frame(&shifted_frame).expect("Shifted decode");
    let n_verts = (shifted_decoded.positions.len() / 3) as f32;
    let sum = shifted_decoded
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .fold([0.0_f32; 3], |acc, p| [acc[0] + p[0], acc[1] + p[1], acc[2] + p[2]]);
    let mean = [sum[0] / n_verts, sum[1] / n_verts, sum[2] / n_verts];
    assert!(
        (mean[0] - 5.0).abs() < 1.5 && (mean[1] + 3.0).abs() < 1.5 && (mean[2] - 2.0).abs() < 1.5,
        "Shifted ligand surface centroid {mean:?} should follow centered_ligand_coords offset (+5, -3, +2)"
    );
}

#[test]
fn csg_surface_slicing_plane_slab_and_sphere_remain_watertight() {
    let core = StudioCore::new(fixtures_dir());

    for (slice_mode, offset, thickness, invert) in [
        ("plane", 0.0_f32, 14.0_f32, false),
        ("slab", 0.0, 12.0, false),
        ("sphere", 0.0, 9.0, false),
        ("plane", 1.5, 14.0, true),
    ] {
        let req = MolecularSurfaceRequest {
            complex_id: "2HYY".to_string(),
            scope: SurfaceScope::Receptor,
            mode: SurfaceMode::Ses,
            probe_radius: 1.4,
            resolution: 0.45,
            carve_mode: SurfaceCarveMode::None,
            smooth_passes: 2,
            slice_mode: Some(slice_mode.to_string()),
            slice_normal: Some([0.0, 0.0, 1.0]),
            slice_center: Some([0.0, 0.0, 0.0]),
            slice_offset: offset,
            slice_thickness: thickness,
            slice_invert: invert,
            ..Default::default()
        };
        let (frame, metrics) = core
            .compute_molecular_surface(&req, 40)
            .unwrap_or_else(|e| panic!("{slice_mode} sliced surface failed: {e}"));
        let decoded = decode_mesh_chunk_frame(&frame).expect("MeshChunk decode");
        assert!(!decoded.positions.is_empty(), "{slice_mode} sliced surface must emit triangles");
        let (bad_edges, vol, _) =
            check_manifold_and_stats(&decoded.positions, &decoded.normals, &decoded.indices);
        assert_eq!(
            bad_edges, 0,
            "{slice_mode} (invert={invert}) sliced CSG surface must be 100% watertight (capped)"
        );
        assert!(vol > 100.0 && metrics.triangle_count > 100);
        if slice_mode == "plane" && !invert && offset == 0.0 {
            let max_z = decoded
                .positions
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| p[2])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(
                max_z < 0.75,
                "plane slice normal=[0,0,1] offset=0 should carve z > 0 half-space (max_z={max_z:.2})"
            );
        }
    }
}

#[test]
fn exclude_residues_reduces_receptor_surface_atoms_and_stays_watertight() {
    let core = StudioCore::new(fixtures_dir());
    let base_req = MolecularSurfaceRequest {
        complex_id: "2HYY".to_string(),
        scope: SurfaceScope::Receptor,
        mode: SurfaceMode::Ses,
        probe_radius: 1.4,
        resolution: 0.65,
        carve_mode: SurfaceCarveMode::None,
        smooth_passes: 2,
        ..Default::default()
    };
    let (base_frame, base_metrics) = core
        .compute_molecular_surface(&base_req, 41)
        .expect("base 2HYY SES");
    let base_decoded = decode_mesh_chunk_frame(&base_frame).expect("decode base MeshChunk");
    let (_, base_vol, _) =
        check_manifold_and_stats(&base_decoded.positions, &base_decoded.normals, &base_decoded.indices);

    let filtered_req = MolecularSurfaceRequest {
        exclude_residues: vec![
            "A:286".to_string(),
            "A:315".to_string(),
            "A:316".to_string(),
            "A:317".to_string(),
            "A:318".to_string(),
            "A:319".to_string(),
            "A:381".to_string(),
            "A:382".to_string(),
            "A:383".to_string(),
        ],
        ..base_req
    };
    let (filtered_frame, filtered_metrics) = core
        .compute_molecular_surface(&filtered_req, 42)
        .expect("filtered 2HYY SES");
    let decoded = decode_mesh_chunk_frame(&filtered_frame).expect("decode MeshChunk");
    let (bad_edges, vol, _) =
        check_manifold_and_stats(&decoded.positions, &decoded.normals, &decoded.indices);
    assert_eq!(bad_edges, 0, "Filtered SES mesh must remain watertight");
    assert!(
        vol < base_vol - 50.0,
        "exclude_residues must shrink molecular volume (filtered={vol:.1} vs base={base_vol:.1})"
    );
    assert!(
        (filtered_metrics.total_sasa_angstrom2 - base_metrics.total_sasa_angstrom2).abs() > 1.0,
        "exclude_residues must alter total SASA"
    );
}
