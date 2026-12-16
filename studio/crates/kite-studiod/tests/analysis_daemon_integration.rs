use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;

use kite_proto::{
    decode_mesh_chunk_frame, AtomSelector, AtomSourceKind, ComplexSequenceReport, FrameKind,
    KiteErrorCode, MeasureGeometryRequest, MeasurementKind, MeasurementResult,
    MolecularSurfaceRequest, StructuredError, SuperposeMode, SuperposeRequest, SuperposeResult,
    SurfaceMode, UploadLigandsRequest, UploadLigandsResponse,
};
use kite_studio_core::StudioCore;
use kite_studiod::bind_and_serve;
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

#[derive(Debug, Deserialize)]
struct ErrorEnvelope {
    error: StructuredError,
}

async fn raw_http_request(
    addr: SocketAddr,
    method: &str,
    path_and_query: &str,
    origin: Option<&str>,
    body: Option<&str>,
) -> (u16, String, Vec<u8>) {
    let mut stream = TcpStream::connect(addr).await.expect("connect to daemon");
    let origin_line = origin
        .map(|o| format!("Origin: {o}\r\n"))
        .unwrap_or_default();
    let body_bytes = body.unwrap_or("").as_bytes();
    let content_headers = if body.is_some() {
        format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body_bytes.len()
        )
    } else {
        String::new()
    };
    let req = format!(
        "{method} {path_and_query} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         {origin_line}\
         {content_headers}\
         Connection: close\r\n\r\n"
    );

    stream
        .write_all(req.as_bytes())
        .await
        .expect("write HTTP headers");
    if !body_bytes.is_empty() {
        stream
            .write_all(body_bytes)
            .await
            .expect("write HTTP body");
    }
    stream.flush().await.expect("flush HTTP request");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read response");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("valid HTTP response");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let resp_body = raw[split + 4..].to_vec();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .expect("HTTP status code");
    (status, head, resp_body)
}

#[tokio::test]
async fn sequence_and_measurement_endpoints_enforce_auth_and_round_trip() {
    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0)
        .await
        .expect("daemon should bind ephemeral port");
    let addr = daemon.addr;
    let token = daemon.token.clone();
    let origin = Some("http://localhost:5173");

    // 1. Unauthorized requests -> 401
    let (status, _, _) = raw_http_request(addr, "GET", "/api/sequence/2HYY", origin, None).await;
    assert_eq!(status, 401);

    let (status, _, _) = raw_http_request(
        addr,
        "POST",
        "/api/sequence",
        origin,
        Some(r#"{"id":"2HYY"}"#),
    )
    .await;
    assert_eq!(status, 401);

    let (status, _, _) = raw_http_request(
        addr,
        "POST",
        "/api/measure",
        origin,
        Some(r#"{"complex_id":"2HYY","kind":"distance","atoms":[]}"#),
    )
    .await;
    assert_eq!(status, 401);

    // 2. Disallowed origin -> 403
    let (status, _, _) = raw_http_request(
        addr,
        "GET",
        &format!("/api/sequence/2HYY?token={token}"),
        Some("https://evil.example"),
        None,
    )
    .await;
    assert_eq!(status, 403);

    // 3. GET /api/sequence/2HYY
    let (status, _, body) = raw_http_request(
        addr,
        "GET",
        &format!("/api/sequence/2HYY?token={token}"),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let seq_get: ComplexSequenceReport =
        serde_json::from_slice(&body).expect("GET /api/sequence/2HYY JSON");
    assert_eq!(seq_get.complex_id, "2HYY");
    assert_eq!(seq_get.chains.len(), 1);
    assert_eq!(seq_get.total_residues, 263);
    assert!(seq_get.pocket_residue_count > 0);
    assert!(seq_get.chains[0]
        .residues
        .iter()
        .any(|r| r.res_seq == 318 && r.code1 == "M" && r.is_pocket));

    // 4. Upload SDF library and POST /api/sequence with ligand_id + centered_ligand_coords
    let sdf_text =
        fs::read_to_string(fixtures_dir().join("samples").join("mini_library.sdf")).unwrap();
    let upload_body = serde_json::to_string(&UploadLigandsRequest {
        filename: "mini_library.sdf".to_string(),
        content: sdf_text,
        format: None,
    })
    .unwrap();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/ligands/upload?token={token}"),
        origin,
        Some(&upload_body),
    )
    .await;
    assert_eq!(status, 200);
    let uploaded: UploadLigandsResponse = serde_json::from_slice(&body).unwrap();
    let aspirin = &uploaded.added[0];
    let centered_coords = vec![0.0_f32; aspirin.heavy_atom_count * 3];

    let post_seq_body = serde_json::json!({
        "id": "2HYY",
        "ligand_id": aspirin.ligand_id,
        "centered_ligand_coords": centered_coords,
    })
    .to_string();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/sequence?token={token}"),
        origin,
        Some(&post_seq_body),
    )
    .await;
    assert_eq!(status, 200);
    let seq_post: ComplexSequenceReport =
        serde_json::from_slice(&body).expect("POST /api/sequence JSON");
    assert_eq!(
        seq_post
            .selectable_atoms
            .iter()
            .filter(|a| a.source == AtomSourceKind::Ligand)
            .count(),
        aspirin.heavy_atom_count
    );

    // 5. POST /api/measure Distance (MET A:318.N -> STI A:600.N3)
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
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/measure?token={token}"),
        origin,
        Some(&serde_json::to_string(&dist_req).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let dist_res: MeasurementResult =
        serde_json::from_slice(&body).expect("POST /api/measure distance JSON");
    assert!(dist_res.measurement_id.starts_with("dist_"));
    assert_eq!(dist_res.unit, "Å");
    assert!((dist_res.value - 2.937).abs() < 0.002);

    // 6. POST /api/measure Angle (exact 90.0 deg via coords_override)
    let ang_req = MeasureGeometryRequest {
        complex_id: "2HYY".to_string(),
        kind: MeasurementKind::Angle,
        atoms: vec![
            AtomSelector {
                source: AtomSourceKind::Receptor,
                chain: "A".to_string(),
                res_seq: 235,
                atom_name: "P0".to_string(),
                res_name: None,
                atom_index: None,
                coords_override: Some([1.0, 0.0, 0.0]),
            },
            AtomSelector {
                source: AtomSourceKind::Receptor,
                chain: "A".to_string(),
                res_seq: 235,
                atom_name: "P1".to_string(),
                res_name: None,
                atom_index: None,
                coords_override: Some([0.0, 0.0, 0.0]),
            },
            AtomSelector {
                source: AtomSourceKind::Receptor,
                chain: "A".to_string(),
                res_seq: 235,
                atom_name: "P2".to_string(),
                res_name: None,
                atom_index: None,
                coords_override: Some([0.0, 1.0, 0.0]),
            },
        ],
        ligand_id: None,
        centered_ligand_coords: None,
    };
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/measure?token={token}"),
        origin,
        Some(&serde_json::to_string(&ang_req).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let ang_res: MeasurementResult =
        serde_json::from_slice(&body).expect("POST /api/measure angle JSON");
    assert!(ang_res.measurement_id.starts_with("ang_"));
    assert_eq!(ang_res.unit, "°");
    assert!((ang_res.value - 90.0).abs() < 1e-4);
    assert_eq!(ang_res.label, "90.0°");

    // 7. POST /api/measure invalid -> 400 InvalidMeasurement
    let bad_req = MeasureGeometryRequest {
        complex_id: "2HYY".to_string(),
        kind: MeasurementKind::Distance,
        atoms: vec![],
        ligand_id: None,
        centered_ligand_coords: None,
    };
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/measure?token={token}"),
        origin,
        Some(&serde_json::to_string(&bad_req).unwrap()),
    )
    .await;
    assert_eq!(status, 400);
    let err_env: ErrorEnvelope = serde_json::from_slice(&body).expect("error envelope JSON");
    assert_eq!(err_env.error.code, KiteErrorCode::InvalidMeasurement);

    // 8. POST /api/analyze/superpose valid & 400 InvalidSuperpose
    let sup_req = SuperposeRequest {
        reference_id: "3HTB".to_string(),
        mobile_id: "3HTB".to_string(),
        mode: SuperposeMode::Pocket5A,
        iterative_prune: true,
        prune_cutoff_angstrom: 2.0,
        ..Default::default()
    };
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/analyze/superpose?token={token}"),
        origin,
        Some(&serde_json::to_string(&sup_req).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let sup_res: SuperposeResult =
        serde_json::from_slice(&body).expect("POST /api/analyze/superpose JSON");
    assert_eq!(sup_res.mode, SuperposeMode::Pocket5A);
    assert!(sup_res.rmsd_angstrom < 1e-3);
    assert!(sup_res.aligned_residues >= 5 && sup_res.aligned_residues < sup_res.ref_chain_length);
    let expected_pocket_tm = sup_res.aligned_residues as f32 / sup_res.ref_chain_length as f32;
    assert!((sup_res.tm_score - expected_pocket_tm).abs() < 1e-3);
    assert!(!sup_res.aligned_pdb_text.is_empty());

    let bad_sup = SuperposeRequest {
        reference_id: "3HTB".to_string(),
        mobile_id: "2HYY".to_string(),
        reference_chain: Some("Z".to_string()),
        ..Default::default()
    };
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/analyze/superpose?token={token}"),
        origin,
        Some(&serde_json::to_string(&bad_sup).unwrap()),
    )
    .await;
    assert_eq!(status, 400);
    let err_env: ErrorEnvelope = serde_json::from_slice(&body).expect("superpose error JSON");
    assert_eq!(err_env.error.code, KiteErrorCode::InvalidSuperpose);

    // 9. POST /api/surface/mesh unauthorized -> 401, authorized -> binary MeshChunk
    let surf_req = MolecularSurfaceRequest {
        complex_id: "2HYY".to_string(),
        mode: SurfaceMode::Ses,
        probe_radius: 1.4,
        resolution: 0.55,
        ..Default::default()
    };
    let surf_json = serde_json::to_string(&surf_req).unwrap();
    let (status, _, _) = raw_http_request(addr, "POST", "/api/surface/mesh", origin, Some(&surf_json)).await;
    assert_eq!(status, 401);

    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/surface/mesh?token={token}"),
        origin,
        Some(&surf_json),
    )
    .await;
    assert_eq!(status, 200);
    let chunk = decode_mesh_chunk_frame(&body).expect("MeshChunk binary frame decode");
    assert_eq!(chunk.header.kind, FrameKind::MeshChunk);
    assert_eq!(chunk.metrics.clashing_ligand_atoms, 0);
    assert!(chunk.metrics.min_ligand_clearance_angstrom.unwrap() > 0.5);
    assert!(chunk.metrics.total_sasa_angstrom2 > 4000.0);
    assert!(chunk.metrics.vertex_count > 1000);

    daemon.shutdown().await.expect("clean shutdown");
}
