#[path = "../../kite-studio-core/tests/common/mod.rs"]
mod common;

use std::net::SocketAddr;
use std::path::PathBuf;

use kite_proto::{
    BatchDockingReport, BatchDockingSpec, BatchJobStatus, ComplexSummary, ExecutionConfig,
    ExecutionProfile, ExternalBinaryProtocol, InteractionRow, KiteErrorCode, KiteProfile,
    LigandFormat, LigandLibraryItem, PocketFormat, ReceptorFormat, StructuredError,
    UploadLigandsRequest, UploadLigandsResponse, UploadReceptorRequest, UploadedReceptorResponse,
};
use kite_studio_core::StudioCore;
use kite_studiod::bind_and_serve;
use serde::Deserialize;
use serde_json::Value;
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

#[derive(Debug, Deserialize)]
struct RemoveResponse {
    removed: bool,
}

#[derive(Debug, Deserialize)]
struct ClearResponse {
    cleared: usize,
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

async fn send_ws_text(stream: &mut TcpStream, text: &str) {
    let payload = text.as_bytes();
    let mask = [0x21u8, 0x43, 0x65, 0x87];
    let mut frame = Vec::new();
    frame.push(0x81);
    if payload.len() < 126 {
        frame.push(0x80 | (payload.len() as u8));
    } else if payload.len() <= u16::MAX as usize {
        frame.push(0x80 | 126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    } else {
        frame.push(0x80 | 127);
        frame.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    }
    frame.extend_from_slice(&mask);
    for (i, &b) in payload.iter().enumerate() {
        frame.push(b ^ mask[i % 4]);
    }
    stream.write_all(&frame).await.expect("write ws text");
}

async fn read_ws_frame(stream: &mut TcpStream, buf: &mut Vec<u8>) -> (u8, Vec<u8>) {
    async fn ensure_bytes(stream: &mut TcpStream, buf: &mut Vec<u8>, need: usize) {
        while buf.len() < need {
            let mut tmp = [0u8; 8192];
            let n = stream.read(&mut tmp).await.expect("read ws bytes");
            assert!(n > 0, "unexpected WS EOF");
            buf.extend_from_slice(&tmp[..n]);
        }
    }

    ensure_bytes(stream, buf, 2).await;
    let opcode = buf[0] & 0x0F;
    let len7 = buf[1] & 0x7F;
    let mut offset = 2usize;
    let payload_len = if len7 < 126 {
        len7 as usize
    } else if len7 == 126 {
        ensure_bytes(stream, buf, 4).await;
        offset = 4;
        u16::from_be_bytes([buf[2], buf[3]]) as usize
    } else {
        ensure_bytes(stream, buf, 10).await;
        offset = 10;
        u64::from_be_bytes(buf[2..10].try_into().unwrap()) as usize
    };

    ensure_bytes(stream, buf, offset + payload_len).await;
    let payload = buf[offset..offset + payload_len].to_vec();
    buf.drain(..offset + payload_len);
    (opcode, payload)
}

const TEST_SDF_BATCH: &str = "\
hit_one
  KITE    3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.2500 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4500    0.1500   -0.2000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1800    1.3000    0.3100 N   0  0  0  0  0  0  0  0  0  0  0  0
   -0.8000    1.1500   -0.2200 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
hit_two
  KITE    3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    5.0000    5.0000    5.3000 C   0  0  0  0  0  0  0  0  0  0  0  0
    6.4200    5.1200    4.8500 C   0  0  0  0  0  0  0  0  0  0  0  0
    7.1500    6.2800    5.4000 O   0  0  0  0  0  0  0  0  0  0  0  0
    4.3000    6.1800    4.9200 C   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
";

const TEST_UPLOAD_PDB: &str = "\
TITLE     SYNTHETIC UPLOADED KINASE POCKET
ATOM      1  N   ASP A  25       8.500  21.000   5.000  1.00 12.00           N  
ATOM      2  CA  ASP A  25       9.400  22.100   5.200  1.00 12.00           C  
ATOM      3  OD1 ASP A  25      10.500  24.500   5.900  1.00 12.00           O  
END
";

#[tokio::test]
async fn daemon_upload_list_batch_run_export_ws_and_auth_round_trip() {
    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0).await.expect("bind_and_serve");
    let addr = daemon.addr;
    let token = daemon.token.clone();
    let origin = Some("http://localhost:5173");

    // 1. Auth & Origin enforcement on batch & upload endpoints
    let (status, _, _) = raw_http_request(addr, "GET", "/api/ligands", origin, None).await;
    assert_eq!(status, 401);

    let (status, _, _) = raw_http_request(
        addr,
        "GET",
        &format!("/api/ligands?token={token}"),
        Some("https://evil.example"),
        None,
    )
    .await;
    assert_eq!(status, 403);

    let (status, _, _) = raw_http_request(
        addr,
        "POST",
        "/api/dock/batch/run",
        origin,
        Some("{}"),
    )
    .await;
    assert_eq!(status, 401);

    // 2. Upload custom PDB receptor
    let rec_req = serde_json::to_string(&UploadReceptorRequest {
        filename: "custom_prot.pdb".to_string(),
        content: TEST_UPLOAD_PDB.to_string(),
        id: Some("USER_PROT".to_string()),
        format: Some(ReceptorFormat::Pdb),
    })
    .unwrap();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/receptors/upload?token={token}"),
        origin,
        Some(&rec_req),
    )
    .await;
    assert_eq!(status, 200);
    let rec_resp: UploadedReceptorResponse =
        serde_json::from_slice(&body).expect("UploadedReceptorResponse JSON");
    assert_eq!(rec_resp.summary.id, "USER_PROT");
    assert!(rec_resp.is_user_uploaded);

    let (status, _, body) = raw_http_request(
        addr,
        "GET",
        &format!("/api/complexes?token={token}"),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let complexes: Vec<ComplexSummary> = serde_json::from_slice(&body).expect("complexes");
    assert!(complexes.iter().any(|c| c.id == "USER_PROT"));

    // 3. Upload ligands, list, remove one
    let lig_req = serde_json::to_string(&UploadLigandsRequest {
        filename: "hits.sdf".to_string(),
        content: TEST_SDF_BATCH.to_string(),
        format: Some(LigandFormat::Sdf),
    })
    .unwrap();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/ligands/upload?token={token}"),
        origin,
        Some(&lig_req),
    )
    .await;
    assert_eq!(status, 200);
    let lig_resp: UploadLigandsResponse =
        serde_json::from_slice(&body).expect("UploadLigandsResponse");
    assert_eq!(lig_resp.added.len(), 2);
    assert_eq!(lig_resp.total_library_count, 2);

    let (status, _, body) = raw_http_request(
        addr,
        "GET",
        &format!("/api/ligands?token={token}"),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let listed: Vec<LigandLibraryItem> = serde_json::from_slice(&body).expect("list ligands");
    assert_eq!(listed.len(), 2);

    let remove_id = listed[1].ligand_id.clone();
    let rem_body = serde_json::json!({ "ligand_id": remove_id }).to_string();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/ligands/remove?token={token}"),
        origin,
        Some(&rem_body),
    )
    .await;
    assert_eq!(status, 200);
    let rem_resp: RemoveResponse = serde_json::from_slice(&body).expect("RemoveResponse");
    assert!(rem_resp.removed);

    let (status, _, body) = raw_http_request(
        addr,
        "GET",
        &format!("/api/ligands?token={token}"),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let listed_after: Vec<LigandLibraryItem> = serde_json::from_slice(&body).expect("list after");
    assert_eq!(listed_after.len(), 1);
    let active_lig_id = listed_after[0].ligand_id.clone();

    // 4. Auto grid box on 2HYY + POST /api/dock/batch/run
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/grid-box/auto?token={token}"),
        origin,
        Some(r#"{"id":"2HYY","padding_angstrom":4.0}"#),
    )
    .await;
    assert_eq!(status, 200);
    let grid_box = serde_json::from_slice(&body).expect("GridBox");

    let mock_bin = common::get_or_compile_mock_kite();
    let batch_spec = BatchDockingSpec {
        complex_id: "2HYY".to_string(),
        ligand_ids: vec![active_lig_id.clone()],
        grid_box,
        num_modes: 2,
        exhaustiveness: 2,
        seed: 42,
        profile: KiteProfile::Hop,
        execution: ExecutionConfig {
            profile: ExecutionProfile::ExternalBinary,
            kite_bin_path: Some(mock_bin.display().to_string()),
            vina_bin_path: None,
            protocol: ExternalBinaryProtocol::KiteCli,
            timeout_secs: 60,
            pocket_format: PocketFormat::BoxJson,
        },
        ..Default::default()
    };
    let batch_req = serde_json::to_string(&batch_spec).unwrap();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/dock/batch/run?token={token}"),
        origin,
        Some(&batch_req),
    )
    .await;
    assert_eq!(status, 200);
    let report: BatchDockingReport =
        serde_json::from_slice(&body).expect("BatchDockingReport JSON");
    assert_eq!(report.status, BatchJobStatus::Completed);
    assert_eq!(report.completed_ligands, 1);
    assert_eq!(report.results.len(), 1);

    // 5. GET /api/dock/batch/{batch_id}
    let (status, _, body) = raw_http_request(
        addr,
        "GET",
        &format!("/api/dock/batch/{}?token={token}", report.batch_id),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let fetched_report: BatchDockingReport =
        serde_json::from_slice(&body).expect("fetched report");
    assert_eq!(fetched_report.batch_id, report.batch_id);

    // 6. POST /api/interactions with ligand_id + centered_ligand_coords
    let inter_req = serde_json::json!({
        "id": "2HYY",
        "ligand_id": active_lig_id,
        "centered_ligand_coords": report.results[0].poses[0].coords_centered,
    })
    .to_string();
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/interactions?token={token}"),
        origin,
        Some(&inter_req),
    )
    .await;
    assert_eq!(status, 200);
    let _rows: Vec<InteractionRow> = serde_json::from_slice(&body).expect("InteractionRow list");

    // 7. Export CSV & XLSX + unsupported format rejection
    let (status, head, csv_body) = raw_http_request(
        addr,
        "GET",
        &format!("/api/dock/batch/{}/export/csv?token={token}", report.batch_id),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let head_lower = head.to_ascii_lowercase();
    assert!(head_lower.contains("text/csv"));
    assert!(head_lower.contains("content-disposition: attachment; filename="));
    let csv_str = std::str::from_utf8(&csv_body).expect("UTF-8 CSV");
    assert!(csv_str.starts_with("rank,ligand_id,ligand_name,"));
    let csv_header = csv_str.lines().next().unwrap_or("");
    assert!(csv_header.contains("best_cnn_score"));
    assert!(csv_header.contains("best_cnn_affinity_pk"));
    assert!(csv_header.contains("best_native_score"));
    assert!(csv_str.contains(&active_lig_id));

    let (status, head, xlsx_body) = raw_http_request(
        addr,
        "GET",
        &format!(
            "/api/dock/batch/{}/export/xlsx?token={token}",
            report.batch_id
        ),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert!(head.to_ascii_lowercase().contains("spreadsheetml.sheet"));
    assert!(xlsx_body.starts_with(b"PK\x03\x04"));
    assert!(xlsx_body.windows(4).any(|w| w == b"PK\x05\x06"));

    let (status, _, body) = raw_http_request(
        addr,
        "GET",
        &format!(
            "/api/dock/batch/{}/export/parquet?token={token}",
            report.batch_id
        ),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 400);
    let err_env: ErrorEnvelope = serde_json::from_slice(&body).expect("ErrorEnvelope");
    assert_eq!(err_env.error.code, KiteErrorCode::UnsupportedFormat);

    // 8. WebSocket batch_dock progress + completion
    let mut ws = TcpStream::connect(addr).await.expect("connect WS");
    let upgrade_req = format!(
        "GET /ws?token={token} HTTP/1.1\r\n\
         Host: {addr}\r\n\
         Origin: http://localhost:5173\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
         Sec-WebSocket-Version: 13\r\n\r\n"
    );
    ws.write_all(upgrade_req.as_bytes())
        .await
        .expect("send upgrade");
    let mut resp_buf = Vec::new();
    let mut tmp = [0u8; 1024];
    let header_end = loop {
        let n = ws.read(&mut tmp).await.expect("read WS 101");
        assert!(n > 0);
        resp_buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = resp_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let mut leftover = resp_buf[header_end..].to_vec();
    let ws_cmd = serde_json::json!({
        "cmd": "batch_dock",
        "spec": batch_spec,
    })
    .to_string();
    send_ws_text(&mut ws, &ws_cmd).await;

    let mut progress_count = 0usize;
    loop {
        let (op, payload) = read_ws_frame(&mut ws, &mut leftover).await;
        assert_eq!(op, 1, "expected text WS frame");
        let msg: Value = serde_json::from_slice(&payload).expect("WS JSON message");
        match msg.get("type").and_then(|v| v.as_str()) {
            Some("batch_progress") => {
                progress_count += 1;
            }
            Some("batch_complete") => {
                let ws_report: BatchDockingReport =
                    serde_json::from_value(msg["report"].clone()).expect("WS report");
                assert_eq!(ws_report.status, BatchJobStatus::Completed);
                assert_eq!(ws_report.completed_ligands, 1);
                break;
            }
            other => panic!("unexpected WS message type: {other:?} ({msg})"),
        }
    }
    assert!(progress_count >= 1);
    drop(ws);

    // 9. Clear ligands
    let (status, _, body) = raw_http_request(
        addr,
        "POST",
        &format!("/api/ligands/clear?token={token}"),
        origin,
        Some("{}"),
    )
    .await;
    assert_eq!(status, 200);
    let cleared: ClearResponse = serde_json::from_slice(&body).expect("ClearResponse");
    assert_eq!(cleared.cleared, 1);

    daemon.shutdown().await.expect("clean shutdown");
}
