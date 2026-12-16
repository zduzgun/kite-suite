use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::BufWriter;
use std::net::SocketAddr;
use std::path::PathBuf;

use kite_md::{write_xtc_frame, MdTopology};
use kite_proto::{
    decode_trajectory_frame, ComplexSummary, FrameKind, MdAnalysisReport, MdSessionSummary,
};
use kite_studio_core::StudioCore;
use kite_studiod::bind_and_serve;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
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

    stream.write_all(req.as_bytes()).await.unwrap();
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).await.unwrap();
    }
    stream.flush().await.unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let resp_body = raw[split + 4..].to_vec();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap();
    (status, head, resp_body)
}

#[tokio::test]
async fn md_daemon_endpoints_enforce_auth_and_round_trip_xtc_frames_analysis_csv_and_snapshot() {
    let temp_dir = std::env::temp_dir().join(format!("kite_studiod_md_{}", std::process::id()));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).unwrap();

    let pdb_text = fs::read_to_string(fixtures_dir().join("2HYY.pdb")).unwrap();
    let full_topo = MdTopology::from_text("2HYY.pdb", &pdb_text, false, Some("STI")).unwrap();
    let coords0 = full_topo.reference_solute_coords();
    let mut coords1 = coords0.clone();
    for c in coords1.as_chunks_mut::<3>().0 {
        c[0] += 3.0;
    }

    let mut gro = String::new();
    let _ = writeln!(gro, "2HYY test GRO");
    let _ = writeln!(gro, "{}", full_topo.solute_atoms.len());
    for (i, a) in full_topo.solute_atoms.iter().enumerate() {
        let _ = writeln!(
            gro,
            "{:>5}{:<5}{:>5}{:>5}{:>8.3}{:>8.3}{:>8.3}",
            a.res_seq,
            a.res_name,
            a.name,
            (i + 1) % 100_000,
            coords0[i * 3] * 0.1,
            coords0[i * 3 + 1] * 0.1,
            coords0[i * 3 + 2] * 0.1,
        );
    }
    let _ = writeln!(gro, "   6.00000   6.00000   6.00000");
    let gro_path = temp_dir.join("2hyy.gro");
    fs::write(&gro_path, gro).unwrap();

    let xtc_path = temp_dir.join("2hyy.xtc");
    {
        let mut w = BufWriter::new(File::create(&xtc_path).unwrap());
        let box_mat = [60.0f32, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0];
        write_xtc_frame(&mut w, 0, 0.0, box_mat, &coords0, 1000.0).unwrap();
        write_xtc_frame(&mut w, 500, 5.0, box_mat, &coords1, 1000.0).unwrap();
    }

    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0).await.unwrap();
    let addr = daemon.addr;
    let tok = daemon.token.clone();

    // Unauthenticated rejected
    let (st, _, _) = raw_http_request(addr, "GET", "/api/md/sessions", None, None).await;
    assert_eq!(st, 401);

    // Open disk-backed MD session
    let open_body = serde_json::json!({
        "topology_path": gro_path.display().to_string(),
        "trajectory_path": xtc_path.display().to_string(),
        "strip_solvent": true,
        "ligand_res": "STI",
    })
    .to_string();
    let (st, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/md/open?token={tok}"),
        Some("tauri://localhost"),
        Some(&open_body),
    )
    .await;
    assert_eq!(st, 200, "body={}", String::from_utf8_lossy(&body));
    let summary: MdSessionSummary = serde_json::from_slice(&body).unwrap();
    assert_eq!(summary.frame_count, 2);
    assert!(summary.solvent_stripped);

    // Binary TrajectoryFrame decode
    let (st, _, frame_bytes) = raw_http_request(
        addr,
        "GET",
        &format!(
            "/api/md/sessions/{}/frame/1?align=ca&token={tok}",
            summary.session_id
        ),
        Some("tauri://localhost"),
        None,
    )
    .await;
    assert_eq!(st, 200);
    let decoded = decode_trajectory_frame(&frame_bytes).unwrap();
    assert_eq!(decoded.header.kind, FrameKind::TrajectoryFrame);
    assert_eq!(decoded.frame_index, 1);
    assert!(decoded.rmsd_angstrom.unwrap() < 0.03);

    // Binary TrajectoryFrame decode with VMD smooth query parameter
    let (st, _, smooth_bytes) = raw_http_request(
        addr,
        "GET",
        &format!(
            "/api/md/sessions/{}/frame/1?align=backbone&smooth=2&token={tok}",
            summary.session_id
        ),
        Some("tauri://localhost"),
        None,
    )
    .await;
    assert_eq!(st, 200);
    let decoded_smooth = decode_trajectory_frame(&smooth_bytes).unwrap();
    assert_eq!(decoded_smooth.frame_index, 1);
    assert!(decoded_smooth.atom_count > 1000);
    assert!(decoded_smooth.coords.iter().all(|v| v.is_finite()));

    // Topology PDB text
    let (st, _, top_bytes) = raw_http_request(
        addr,
        "GET",
        &format!("/api/md/sessions/{}/topology?token={tok}", summary.session_id),
        Some("tauri://localhost"),
        None,
    )
    .await;
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&top_bytes).contains("ATOM  "));

    // Analyze trajectory
    let analyze_body = serde_json::json!({
        "session_id": summary.session_id,
        "align_mode": "ca",
        "compute_sasa": false,
    })
    .to_string();
    let (st, _, an_bytes) = raw_http_request(
        addr,
        "POST",
        &format!("/api/md/analyze?token={tok}"),
        Some("tauri://localhost"),
        Some(&analyze_body),
    )
    .await;
    assert_eq!(st, 200);
    let report: MdAnalysisReport = serde_json::from_slice(&an_bytes).unwrap();
    assert_eq!(report.analyzed_frames, 2);

    // Export CSV
    let (st, _, csv_bytes) = raw_http_request(
        addr,
        "GET",
        &format!(
            "/api/md/sessions/{}/export/timeseries?token={tok}",
            summary.session_id
        ),
        Some("tauri://localhost"),
        None,
    )
    .await;
    assert_eq!(st, 200);
    let csv_text = String::from_utf8_lossy(&csv_bytes);
    assert!(csv_text.contains("backbone_rmsd_angstrom"));

    // Snapshot to complex
    let (st, _, snap_bytes) = raw_http_request(
        addr,
        "POST",
        &format!(
            "/api/md/sessions/{}/snapshot/1?align=ca&token={tok}",
            summary.session_id
        ),
        Some("tauri://localhost"),
        None,
    )
    .await;
    assert_eq!(st, 200);
    let complex: ComplexSummary = serde_json::from_slice(&snap_bytes).unwrap();
    assert!(complex.protein_atom_count > 1000);

    // Close session
    let (st, _, _) = raw_http_request(
        addr,
        "DELETE",
        &format!("/api/md/sessions/{}?token={tok}", summary.session_id),
        Some("tauri://localhost"),
        None,
    )
    .await;
    assert_eq!(st, 200);

    let _ = daemon.shutdown().await;
    let _ = fs::remove_dir_all(&temp_dir);
}
