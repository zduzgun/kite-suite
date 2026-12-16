use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use kite_proto::{
    ApexPipeline, BatchDockingSpec, BatchExportFormat, BatchItemStatus, BatchJobStatus,
    DockingJobSpec, DockingProgressEvent, ExecutionConfig, KiteProfile, LigandFormat,
    ScoringConfig, ScoringFunction, UploadLigandsRequest,
};
use kite_studio_core::StudioCore;

static MOCK_VINA_BIN: OnceLock<PathBuf> = OnceLock::new();

const MOCK_VINA_SOURCE: &str = r##"
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version") {
        println!("AutoDock Vina v1.2.7-mock");
        return;
    }

    let mut lig_path: Option<PathBuf> = None;
    let mut cfg_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut verbosity = 1i32;

    let mut i = 1usize;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "--ligand" => {
                lig_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--config" => {
                cfg_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--out" => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--verbosity" => {
                verbosity = args[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            "--receptor" => {
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let lig_text = fs::read_to_string(lig_path.expect("--ligand")).expect("read ligand pdbqt");
    let cfg_text = fs::read_to_string(cfg_path.expect("--config")).expect("read config.txt");
    let out_file = out_path.expect("--out");

    let mut scoring = String::from("vina");
    let mut num_modes = 3usize;
    for line in cfg_text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            match k.trim() {
                "scoring" => scoring = v.trim().to_string(),
                "num_modes" => num_modes = v.trim().parse().unwrap_or(3),
                _ => {}
            }
        }
    }

    let base_aff = if scoring == "vinardo" { -9.850_f64 } else { -9.450_f64 };
    let emit_models = num_modes.clamp(1, 2);
    let mut out_pdbqt = String::new();

    for m in 0..emit_models {
        let aff = base_aff + (m as f64) * 1.150;
        let rmsd_lb = if m == 0 { 0.0 } else { 1.425 };
        let rmsd_ub = if m == 0 { 0.0 } else { 2.310 };
        let shift_x = (m as f64) * 0.125;
        out_pdbqt.push_str(&format!("MODEL {}\n", m + 1));
        out_pdbqt.push_str(&format!(
            "REMARK VINA RESULT:   {:>7.3}     {:>6.3}     {:>6.3}\n",
            aff, rmsd_lb, rmsd_ub
        ));
        for line in lig_text.lines() {
            if line.starts_with("REMARK") {
                continue;
            }
            if (line.starts_with("ATOM") || line.starts_with("HETATM")) && line.len() >= 54 {
                if let Ok(x) = line[30..38].trim().parse::<f64>() {
                    out_pdbqt.push_str(&format!("{}{:8.3}{}\n", &line[..30], x + shift_x, &line[38..]));
                    continue;
                }
            }
            out_pdbqt.push_str(line);
            out_pdbqt.push('\n');
        }
        out_pdbqt.push_str("ENDMDL\n");
    }

    fs::write(&out_file, out_pdbqt).expect("write out pdbqt");
    if verbosity > 0 {
        println!("0%   10   20   30   40   50   60   70   80   90   100%");
        println!("|----|----|----|----|----|----|----|----|----|----|");
        println!("***************************************************");
    }
}
"##;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("fixtures")
}

fn bundled_resources_bin_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("apps")
        .join("shell-tauri")
        .join("src-tauri")
        .join("resources")
        .join("bin")
}

fn find_real_bundled_vina() -> Option<(PathBuf, PathBuf)> {
    let dir = bundled_resources_bin_dir();
    if !dir.is_dir() {
        return None;
    }
    let names: &[&str] = if cfg!(windows) {
        &["vina.exe", "vina"]
    } else {
        &["vina"]
    };
    for name in names {
        let p = dir.join(name);
        if p.is_file() {
            return Some((dir, p));
        }
    }
    None
}

fn get_or_compile_mock_vina() -> PathBuf {
    MOCK_VINA_BIN
        .get_or_init(|| {
            let dir =
                std::env::temp_dir().join(format!("kite_studio_mock_vina_{}", std::process::id()));
            let _ = fs::create_dir_all(&dir);
            let src = dir.join("mock_vina.rs");
            let exe = if cfg!(windows) {
                dir.join("vina.exe")
            } else {
                dir.join("vina")
            };
            fs::write(&src, MOCK_VINA_SOURCE).expect("write mock vina source");
            let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
            let out = Command::new(rustc)
                .arg("--edition=2021")
                .arg(&src)
                .arg("-o")
                .arg(&exe)
                .output()
                .expect("compile mock vina");
            assert!(
                out.status.success(),
                "rustc failed compiling mock vina: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            exe
        })
        .clone()
}

fn load_mini_library_with_core(core: &StudioCore) -> Vec<String> {
    let sdf_path = fixtures_dir().join("samples").join("mini_library.sdf");
    let sdf_text = fs::read_to_string(&sdf_path).expect("read mini_library.sdf");
    let up = core
        .register_ligands(UploadLigandsRequest {
            filename: "mini_library.sdf".to_string(),
            content: sdf_text,
            format: Some(LigandFormat::Sdf),
        })
        .expect("register mini_library.sdf");
    assert!(!up.added.is_empty(), "expected valid ligands from mini_library.sdf");
    assert_eq!(
        up.skipped.len(),
        1,
        "expected only intentional Corrupted_Entry skipped: {:?}",
        up.skipped
    );
    up.added.into_iter().map(|it| it.ligand_id).collect()
}

fn assert_finite_coords(coords: &[f32], expected_atoms: usize) {
    assert_eq!(coords.len(), expected_atoms * 3, "pose heavy coordinate count mismatch");
    assert!(coords.iter().all(|v| v.is_finite()), "pose coordinates contain NaN/Inf");
}

#[test]
fn mock_vina_single_docking_and_progress_contract() {
    let core = StudioCore::new(fixtures_dir());
    let complex = core.load_complex("2HYY").expect("load 2HYY");
    let gbox = core.auto_grid_box("2HYY", 4.0).expect("auto_grid_box 2HYY");
    let mock_bin = get_or_compile_mock_vina();

    let mut spec = DockingJobSpec::with_defaults("2HYY", gbox);
    spec.pipeline = ApexPipeline::AutoDockVina;
    spec.num_modes = 3;
    spec.exhaustiveness = 4;
    spec.seed = 42;
    spec.scoring = ScoringConfig {
        scoring_function: ScoringFunction::VinaEmpirical,
        ..Default::default()
    };
    spec.execution = ExecutionConfig {
        vina_bin_path: Some(mock_bin.display().to_string()),
        ..Default::default()
    };

    let mut progress: Vec<DockingProgressEvent> = Vec::new();
    let res = core
        .run_docking_job_with_progress(spec, |evt| progress.push(evt))
        .expect("mock Vina single docking succeeds");

    assert_eq!(res.pipeline, ApexPipeline::AutoDockVina);
    assert_eq!(res.engine_mode, "vina:vina");
    assert!(res.binary_version.contains("AutoDock Vina"));
    assert_eq!(res.poses.len(), 2);
    assert!((res.poses[0].affinity_kcal - (-9.450)).abs() < 1e-3);
    assert_eq!(res.poses[0].source_engine, "vina");
    assert_finite_coords(&res.poses[0].coords_centered, complex.ligand_atoms.len());

    assert!(
        progress.len() >= 3 && progress.last().map(|p| p.percent) == Some(100),
        "expected monotonic Vina progress ending at 100%, got {progress:?}"
    );
    for w in progress.windows(2) {
        assert!(w[0].percent <= w[1].percent, "progress decreased: {:?}", w);
    }

    let arts = res.artifacts.as_ref().expect("Vina artifacts");
    assert!(arts.poses_pdbqt.as_deref().unwrap_or("").contains("REMARK VINA RESULT:"));
    assert!(arts.poses_sdf.as_deref().unwrap_or("").contains("<VINA_SCORE>"));
    assert!(arts.complex_top1_pdb.as_deref().unwrap_or("").contains("END"));
    assert!(arts.citations_txt.as_deref().unwrap_or("").contains("Eberhardt"));
}

#[test]
fn mock_vina_batch_screening_and_csv_xlsx_export() {
    let core = StudioCore::new(fixtures_dir());
    let lig_ids = load_mini_library_with_core(&core);
    let gbox = core.auto_grid_box("2HYY", 4.0).expect("auto_grid_box 2HYY");
    let mock_bin = get_or_compile_mock_vina();

    let mut spec = BatchDockingSpec {
        complex_id: "2HYY".to_string(),
        ligand_ids: lig_ids.clone(),
        grid_box: gbox,
        pipeline: ApexPipeline::AutoDockVina,
        num_modes: 2,
        exhaustiveness: 2,
        parallel_jobs: Some(2),
        profile: KiteProfile::Cruise,
        ..Default::default()
    };
    spec.scoring.scoring_function = ScoringFunction::Vinardo;
    spec.execution.vina_bin_path = Some(mock_bin.display().to_string());

    let mut batch_events = Vec::new();
    let report = core
        .run_batch_docking(spec, |ev| batch_events.push(ev))
        .expect("mock Vina batch succeeds");

    assert_eq!(report.status, BatchJobStatus::Completed);
    assert_eq!(report.pipeline, ApexPipeline::AutoDockVina);
    assert_eq!(report.engine_mode, "vina:vinardo");
    assert_eq!(report.total_ligands, lig_ids.len());
    assert_eq!(report.completed_ligands, lig_ids.len());
    assert_eq!(report.failed_ligands, 0);
    assert!(!batch_events.is_empty());

    for (idx, row) in report.results.iter().enumerate() {
        assert_eq!(row.rank, idx + 1);
        assert_eq!(row.status, BatchItemStatus::Completed);
        assert_eq!(row.best_source_engine, "vinardo");
        assert!(row.best_affinity_kcal.unwrap_or(0.0) < -5.0);
    }

    let (_, _, csv_bytes) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Csv)
        .expect("CSV export");
    let csv_str = std::str::from_utf8(&csv_bytes).expect("UTF-8 CSV");
    assert!(csv_str.contains("vinardo"));
    assert!(csv_str.contains("best_affinity_kcal"));

    let (_, _, xlsx_bytes) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Xlsx)
        .expect("XLSX export");
    assert!(xlsx_bytes.starts_with(b"PK\x03\x04"));
}

#[test]
fn live_vina_v127_dock_2hyy_vina_scoring() {
    let Some((bin_dir, bin_path)) = find_real_bundled_vina() else {
        eprintln!(
            "[SKIP] bundled Vina binary not present at {:?} (run npm run fetch:vina)",
            bundled_resources_bin_dir()
        );
        return;
    };

    let core = StudioCore::new(fixtures_dir()).with_bundled_bin_dir(bin_dir);
    let caps = core.docking_capabilities();
    assert!(
        caps.resolved_vina_bin_path.is_some(),
        "StudioCore should discover bundled Vina at {}",
        bin_path.display()
    );
    assert!(
        caps.vina_binary_version
            .as_deref()
            .unwrap_or("")
            .contains("1.2.7"),
        "expected AutoDock Vina v1.2.7 version string, got {:?}",
        caps.vina_binary_version
    );

    let complex = core.load_complex("2HYY").expect("load 2HYY");
    let gbox = core.auto_grid_box("2HYY", 4.0).expect("auto_grid_box 2HYY");

    let mut spec = DockingJobSpec::with_defaults("2HYY", gbox);
    spec.pipeline = ApexPipeline::AutoDockVina;
    spec.num_modes = 5;
    spec.exhaustiveness = 4;
    spec.seed = 42;
    spec.scoring = ScoringConfig {
        scoring_function: ScoringFunction::VinaEmpirical,
        ..Default::default()
    };

    let res = core
        .run_docking_job(spec)
        .expect("live AutoDock Vina v1.2.7 docking on 2HYY");
    assert!(!res.poses.is_empty(), "expected >= 1 pose on 2HYY");
    println!(
        "[LIVE VINA 2HYY vina] version={:?} modes={} top1={:.3} kcal/mol elapsed_ms={}",
        res.binary_version,
        res.poses.len(),
        res.poses[0].affinity_kcal,
        res.elapsed_ms
    );

    assert!(res.binary_version.contains("AutoDock Vina v1.2.7"));
    assert_eq!(res.pipeline, ApexPipeline::AutoDockVina);
    assert!(
        res.poses[0].affinity_kcal < -5.0,
        "expected strong negative affinity (< -5.0 kcal/mol) on 2HYY imatinib, got {}",
        res.poses[0].affinity_kcal
    );
    for pose in &res.poses {
        assert_eq!(pose.source_engine, "vina");
        assert_finite_coords(&pose.coords_centered, complex.ligand_atoms.len());
    }
    let arts = res.artifacts.as_ref().expect("artifacts");
    assert!(arts.poses_pdbqt.as_deref().unwrap_or("").contains("REMARK VINA RESULT:"));
    assert!(!arts.poses_sdf.as_deref().unwrap_or("").is_empty());
}

#[test]
fn live_vina_v127_dock_3htb_vinardo_scoring() {
    let Some((bin_dir, _)) = find_real_bundled_vina() else {
        eprintln!("[SKIP] bundled Vina binary not present");
        return;
    };

    let core = StudioCore::new(fixtures_dir()).with_bundled_bin_dir(bin_dir);
    let complex = core.load_complex("3HTB").expect("load 3HTB");
    let gbox = core.auto_grid_box("3HTB", 4.0).expect("auto_grid_box 3HTB");

    let mut spec = DockingJobSpec::with_defaults("3HTB", gbox);
    spec.pipeline = ApexPipeline::AutoDockVina;
    spec.num_modes = 5;
    spec.exhaustiveness = 4;
    spec.seed = 42;
    spec.scoring = ScoringConfig {
        scoring_function: ScoringFunction::Vinardo,
        ..Default::default()
    };

    let res = core
        .run_docking_job(spec)
        .expect("live AutoDock Vina v1.2.7 (vinardo) on 3HTB");
    assert!(!res.poses.is_empty(), "expected >= 1 pose on 3HTB");
    println!(
        "[LIVE VINA 3HTB vinardo] modes={} top1={:.3} kcal/mol elapsed_ms={}",
        res.poses.len(),
        res.poses[0].affinity_kcal,
        res.elapsed_ms
    );

    assert_eq!(res.engine_mode, "vina:vinardo");
    assert!(
        res.poses[0].affinity_kcal < -3.0,
        "expected < -3.0 kcal/mol on 3HTB Vinardo, got {}",
        res.poses[0].affinity_kcal
    );
    for pose in &res.poses {
        assert_eq!(pose.source_engine, "vinardo");
        assert_finite_coords(&pose.coords_centered, complex.ligand_atoms.len());
    }
    assert!(res.citations.iter().any(|c| c.component.contains("Vinardo")));
}

#[test]
fn live_vina_v127_batch_mini_library_and_exports() {
    let Some((bin_dir, _)) = find_real_bundled_vina() else {
        eprintln!("[SKIP] bundled Vina binary not present");
        return;
    };

    let core = StudioCore::new(fixtures_dir()).with_bundled_bin_dir(bin_dir);
    let lig_ids = load_mini_library_with_core(&core);
    let gbox = core.auto_grid_box("2HYY", 4.0).expect("auto_grid_box 2HYY");

    let mut spec = BatchDockingSpec {
        complex_id: "2HYY".to_string(),
        ligand_ids: lig_ids.clone(),
        grid_box: gbox,
        pipeline: ApexPipeline::AutoDockVina,
        num_modes: 3,
        exhaustiveness: 2,
        parallel_jobs: Some(2),
        seed: 42,
        ..Default::default()
    };
    spec.scoring.scoring_function = ScoringFunction::VinaEmpirical;

    let report = core
        .run_batch_docking(spec, |_| {})
        .expect("live AutoDock Vina v1.2.7 batch screening");

    println!(
        "[LIVE VINA BATCH] total={} completed={} failed={} top1={} ({:?} kcal/mol) elapsed_ms={}",
        report.total_ligands,
        report.completed_ligands,
        report.failed_ligands,
        report.results.first().map(|r| r.ligand_name.as_str()).unwrap_or("-"),
        report.results.first().and_then(|r| r.best_affinity_kcal),
        report.elapsed_ms
    );

    assert_eq!(report.status, BatchJobStatus::Completed);
    assert_eq!(report.completed_ligands, lig_ids.len());
    assert_eq!(report.failed_ligands, 0);
    for row in &report.results {
        assert_eq!(row.status, BatchItemStatus::Completed);
        assert!(
            row.best_affinity_kcal.unwrap_or(0.0) < -1.0,
            "expected negative Vina batch affinity for {}, got {:?}",
            row.ligand_name,
            row.best_affinity_kcal
        );
    }

    let (_, _, csv_bytes) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Csv)
        .expect("live CSV export");
    let csv_str = std::str::from_utf8(&csv_bytes).expect("UTF-8 CSV");
    assert!(csv_str.contains(",vina,"));

    let (_, _, xlsx_bytes) = core
        .export_batch_results(&report.batch_id, BatchExportFormat::Xlsx)
        .expect("live XLSX export");
    assert!(xlsx_bytes.starts_with(b"PK\x03\x04"));
    let _ = Path::new("ok");
}
