#[path = "../../kite-studio-core/tests/common/mod.rs"]
mod common;

use std::net::SocketAddr;
use std::path::PathBuf;

use kite_proto::{
    ApexCalibrateRequest, ApexCalibrationReport, ApexCiteRequest, ApexCiteResponse,
    ApexDoctorReport, ApexDoctorRequest, ApexLicensesRequest, ApexLicensesResponse,
    ApexPipeline, ApexScoreMode, ApexScoreReport, ApexScoreRequest, ApexTypeRawReport,
    ApexTypeRawRequest, ApexVerifyScoresReport, ApexVerifyScoresRequest, ComputeDevice,
    DockingCapabilities, DockingJobResult, DockingJobSpec, ExecutionConfig, ExecutionProfile,
    ExternalBinaryProtocol, GridBox, InlineFilePayload, KiteErrorCode, KiteProfile, LigandFormat,
    MetalRetention, PocketFormat, PrepConfig, PreparedInputsConfig, ProtonationMode,
    ReceptorPrepReport, StructuredError, UploadLigandsRequest, UploadLigandsResponse,
    WaterRetention, WholeReceptorBoxRequest,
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

async fn http_json_request(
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
        "{method} {path_and_query} HTTP/1.1\r\nHost: {addr}\r\n{origin_line}{content_headers}Connection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await.expect("write header");
    if body.is_some() {
        stream.write_all(body_bytes).await.expect("write body");
    }

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.expect("read response");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("valid HTTP response headers");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let resp_body = raw[split + 4..].to_vec();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .expect("HTTP status code");
    (status, head, resp_body)
}

#[tokio::test]
async fn daemon_capabilities_blind_box_dock_and_all_apex_subcommands_work() {
    let mock_bin = common::get_or_compile_mock_kite();
    let mock_bin_str = mock_bin.display().to_string();

    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0).await.expect("bind_and_serve");
    let addr = daemon.addr;
    let token = daemon.token.clone();
    let origin = Some("http://localhost:5173");

    // 1. GET /api/dock/capabilities
    let (status, _, body) = http_json_request(
        addr,
        "GET",
        &format!("/api/dock/capabilities?token={token}"),
        origin,
        None,
    )
    .await;
    assert_eq!(status, 200);
    let caps: DockingCapabilities = serde_json::from_slice(&body).expect("DockingCapabilities");
    assert!(caps.execution_profiles.contains(&ExecutionProfile::ExternalBinary));
    assert!(!caps.execution_profiles.contains(&ExecutionProfile::BuiltinApex));
    assert!(!caps.builtin_apex);
    assert!(caps.profiles.contains(&KiteProfile::Hop));
    assert!(caps.profiles.contains(&KiteProfile::Apex));
    assert!(!caps.profiles.contains(&KiteProfile::Custom));
    assert!(caps.compute_devices.contains(&ComputeDevice::Cuda));
    assert!(caps.profiles_detail.iter().any(|p| p.id == "apex"));

    // 2. POST /api/prep/inspect
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/prep/inspect?token={token}"),
        origin,
        Some(r#"{"id":"2HYY"}"#),
    )
    .await;
    assert_eq!(status, 200);
    let prep_report: ReceptorPrepReport = serde_json::from_slice(&body).expect("ReceptorPrepReport");
    assert!(prep_report.protein_atoms > 100);

    // 3. POST /api/grid-box/auto & POST /api/grid-box/blind
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/grid-box/auto?token={token}"),
        origin,
        Some(r#"{"id":"2HYY","padding_angstrom":4.0}"#),
    )
    .await;
    assert_eq!(status, 200);
    let auto_box: GridBox = serde_json::from_slice(&body).expect("auto GridBox");

    let blind_req = serde_json::to_string(&WholeReceptorBoxRequest {
        id: "2HYY".to_string(),
        padding_angstrom: Some(4.0),
    })
    .unwrap();
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/grid-box/blind?token={token}"),
        origin,
        Some(&blind_req),
    )
    .await;
    assert_eq!(status, 200);
    let blind_box: GridBox = serde_json::from_slice(&body).expect("blind GridBox");
    assert!(blind_box.size[0] >= auto_box.size[0]);

    // 4. Upload library ligand & run POST /api/dock/run (Apex, ConfigTxt, Library ligand)
    let upload_lig_req = serde_json::to_string(&UploadLigandsRequest {
        filename: "mini_lib.sdf".to_string(),
        content: "\
mini_cmp
  KITE    3D

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.4500    0.1200   -0.1800 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.1800    1.2800    0.3100 N   0  0  0  0  0  0  0  0  0  0  0  0
   -0.8000    1.1500   -0.2200 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  2  3  1  0  0  0  0
  1  4  1  0  0  0  0
M  END
$$$$
"
        .to_string(),
        format: Some(LigandFormat::Sdf),
    })
    .unwrap();
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/ligands/upload?token={token}"),
        origin,
        Some(&upload_lig_req),
    )
    .await;
    assert_eq!(status, 200);
    let uploaded: UploadLigandsResponse = serde_json::from_slice(&body).unwrap();
    let lib_lig_id = uploaded.added[0].ligand_id.clone();

    let mut dock_spec = DockingJobSpec::with_defaults("2HYY", auto_box.clone());
    dock_spec.pipeline = ApexPipeline::Dock;
    dock_spec.profile = KiteProfile::Apex;
    dock_spec.ligand_id = Some(lib_lig_id.clone());
    dock_spec.num_modes = 3;
    dock_spec.prep = PrepConfig {
        water_retention: WaterRetention::RetainBridging,
        metal_retention: MetalRetention::RetainAndCoordinate,
        protonation_mode: ProtonationMode::PhysiologicalPh74,
        ..Default::default()
    };
    dock_spec.runtime.compute_device = ComputeDevice::Cuda;
    dock_spec.runtime.resources_pct = 80;
    dock_spec.execution = ExecutionConfig {
        profile: ExecutionProfile::ExternalBinary,
        kite_bin_path: Some(mock_bin_str.clone()),
        vina_bin_path: None,
        protocol: ExternalBinaryProtocol::KiteCli,
        timeout_secs: 120,
        pocket_format: PocketFormat::ConfigTxt,
    };

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&dock_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 200, "unexpected status {status}: {}", String::from_utf8_lossy(&body));
    let dock_res: DockingJobResult = serde_json::from_slice(&body).expect("DockingJobResult");
    assert_eq!(dock_res.profile, KiteProfile::Apex);
    assert_eq!(dock_res.pipeline, ApexPipeline::Dock);
    assert_eq!(dock_res.ligand_id.as_deref(), Some(lib_lig_id.as_str()));
    assert_eq!(dock_res.poses.len(), 3);
    assert!(dock_res.top1_cnn_score.is_some());
    assert!(dock_res.artifacts.as_ref().and_then(|a| a.poses_sdf.as_ref()).is_some());

    // 5. Run dock (export_all_poses), dock-native, and gnina-original
    let mut all_pool_spec = DockingJobSpec::with_defaults("2HYY", auto_box.clone());
    all_pool_spec.pipeline = ApexPipeline::Dock;
    all_pool_spec.profile = KiteProfile::Soar;
    all_pool_spec.export_all_poses = true;
    all_pool_spec.execution.kite_bin_path = Some(mock_bin_str.clone());
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&all_pool_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let all_pool_res: DockingJobResult = serde_json::from_slice(&body).unwrap();
    assert!(all_pool_res.poses.len() >= 3);

    let mut native_spec = DockingJobSpec::with_defaults("2HYY", auto_box.clone());
    native_spec.pipeline = ApexPipeline::DockNative;
    native_spec.profile = KiteProfile::Soar;
    native_spec.execution.kite_bin_path = Some(mock_bin_str.clone());
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&native_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let native_res: DockingJobResult = serde_json::from_slice(&body).unwrap();
    assert_eq!(native_res.pipeline, ApexPipeline::DockNative);
    assert!(!native_res.poses.is_empty());

    let mut gnina_spec = DockingJobSpec::with_defaults("2HYY", auto_box);
    gnina_spec.pipeline = ApexPipeline::GninaOriginal;
    gnina_spec.prepared_inputs = PreparedInputsConfig {
        vina_receptor_pdbqt: Some(InlineFilePayload {
            filename: "rec.pdbqt".to_string(),
            content: "ATOM      1  CA  ASP A  25      10.000  20.000   5.000  0.00  0.00     0.000 C \nEND\n".to_string(),
        }),
        ..Default::default()
    };
    gnina_spec.execution.kite_bin_path = Some(mock_bin_str.clone());
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&gnina_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let gnina_res: DockingJobResult = serde_json::from_slice(&body).unwrap();
    assert_eq!(gnina_res.pipeline, ApexPipeline::GninaOriginal);

    // 6. All 7 /api/apex/* utility endpoints
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/doctor?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexDoctorRequest {
            kite_bin_path: Some(mock_bin_str.clone()),
            compute_device: Some(ComputeDevice::Cpu),
            ..Default::default()
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let doc: ApexDoctorReport = serde_json::from_slice(&body).unwrap();
    assert!(doc.cnn_smoke_passed);

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/calibrate?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexCalibrateRequest {
            complex_id: Some("2HYY".to_string()),
            profile: Some(KiteProfile::Hop),
            kite_bin_path: Some(mock_bin_str.clone()),
            ..Default::default()
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let cal: ApexCalibrationReport = serde_json::from_slice(&body).unwrap();
    assert!(!cal.saved_path.is_empty());

    let poses_sdf = dock_res
        .artifacts
        .as_ref()
        .and_then(|a| a.poses_sdf.clone())
        .expect("poses.sdf");
    let poses_payload = InlineFilePayload {
        filename: "poses.sdf".to_string(),
        content: poses_sdf,
    };
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/score?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexScoreRequest {
            complex_id: "2HYY".to_string(),
            poses_sdf: Some(poses_payload.clone()),
            mode: ApexScoreMode::Score,
            kite_bin_path: Some(mock_bin_str.clone()),
            ..Default::default()
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let scored: ApexScoreReport = serde_json::from_slice(&body).unwrap();
    assert!(scored.pose_count >= 1);

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/type-raw?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexTypeRawRequest {
            complex_id: "2HYY".to_string(),
            poses_sdf: Some(poses_payload),
            kite_bin_path: Some(mock_bin_str.clone()),
            ..Default::default()
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let typed: ApexTypeRawReport = serde_json::from_slice(&body).unwrap();
    assert!(typed.pose_count >= 1);

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/verify-scores?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexVerifyScoresRequest {
            expected_json: scored.raw_json.clone(),
            actual_json: scored.raw_json.clone(),
            max_score_diff: Some(1e-4),
            max_affinity_diff: Some(1e-4),
            kite_bin_path: Some(mock_bin_str.clone()),
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let verified: ApexVerifyScoresReport = serde_json::from_slice(&body).unwrap();
    assert!(verified.verified);

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/cite?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexCiteRequest {
            mode: Some(KiteProfile::Apex),
            kite_bin_path: Some(mock_bin_str.clone()),
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let cite: ApexCiteResponse = serde_json::from_slice(&body).unwrap();
    assert!(!cite.text.is_empty());

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/apex/licenses?token={token}"),
        origin,
        Some(&serde_json::to_string(&ApexLicensesRequest {
            full: true,
            kite_bin_path: Some(mock_bin_str),
        }).unwrap()),
    )
    .await;
    assert_eq!(status, 200);
    let lic: ApexLicensesResponse = serde_json::from_slice(&body).unwrap();
    assert!(!lic.text.is_empty());

    daemon.shutdown().await.expect("clean shutdown");
}

#[tokio::test]
async fn daemon_returns_structured_http_error_json_with_exact_status_codes() {
    let core = StudioCore::new(fixtures_dir());
    let daemon = bind_and_serve(core, 0).await.expect("bind_and_serve");
    let addr = daemon.addr;
    let token = daemon.token.clone();
    let origin = Some("http://localhost:5173");

    // 1. 404 COMPLEX_NOT_FOUND
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/prep/inspect?token={token}"),
        origin,
        Some(r#"{"id":"9ZZZ"}"#),
    )
    .await;
    assert_eq!(status, 404);
    let env: ErrorEnvelope = serde_json::from_slice(&body).expect("ErrorEnvelope");
    assert_eq!(env.error.code, KiteErrorCode::ComplexNotFound);

    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/grid-box/auto?token={token}"),
        origin,
        Some(r#"{"id":"2HYY","padding_angstrom":4.0}"#),
    )
    .await;
    assert_eq!(status, 200);
    let base_box: GridBox = serde_json::from_slice(&body).unwrap();

    // 2. 400 INVALID_DOCKING_CONFIG for BuiltinApex
    let mut builtin_spec = DockingJobSpec::with_defaults("2HYY", base_box.clone());
    builtin_spec.execution.profile = ExecutionProfile::BuiltinApex;
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&builtin_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 400);
    let env: ErrorEnvelope = serde_json::from_slice(&body).expect("ErrorEnvelope");
    assert_eq!(env.error.code, KiteErrorCode::InvalidDockingConfig);

    // 3. 400 INVALID_DOCKING_CONFIG for removed Custom profile
    let mut custom_spec = DockingJobSpec::with_defaults("2HYY", base_box.clone());
    custom_spec.profile = KiteProfile::Custom;
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&custom_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 400);
    let env: ErrorEnvelope = serde_json::from_slice(&body).expect("ErrorEnvelope");
    assert_eq!(env.error.code, KiteErrorCode::InvalidDockingConfig);

    // 4. 400 INVALID_GRID_BOX for out-of-range size
    let mut bad_box = base_box.clone();
    bad_box.size = [0.0, 22.0, 22.0];
    let bad_grid_spec = DockingJobSpec::with_defaults("2HYY", bad_box);
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&bad_grid_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 400);
    let env: ErrorEnvelope = serde_json::from_slice(&body).expect("ErrorEnvelope");
    assert_eq!(env.error.code, KiteErrorCode::InvalidGridBox);

    // 5. 503 UNAVAILABLE_KITE_BINARY for non-existent external binary path
    let mut missing_bin_spec = DockingJobSpec::with_defaults("2HYY", base_box);
    missing_bin_spec.execution.kite_bin_path =
        Some("Z:/nonexistent/kite/bin/kite-missing-binary.exe".to_string());
    let (status, _, body) = http_json_request(
        addr,
        "POST",
        &format!("/api/dock/run?token={token}"),
        origin,
        Some(&serde_json::to_string(&missing_bin_spec).unwrap()),
    )
    .await;
    assert_eq!(status, 503);
    let env: ErrorEnvelope = serde_json::from_slice(&body).expect("ErrorEnvelope");
    assert_eq!(env.error.code, KiteErrorCode::UnavailableKiteBinary);

    daemon.shutdown().await.expect("clean shutdown");
}
