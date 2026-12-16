use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

#[allow(dead_code)]
static MOCK_KITE_BIN: OnceLock<PathBuf> = OnceLock::new();

#[allow(dead_code)]
const MOCK_KITE_SOURCE: &str = r##"
use std::fs;
use std::path::{Path, PathBuf};

fn extract_json_str(obj: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let pos = obj.find(&needle)?;
    let rest = &obj[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let inner = after.strip_prefix('"')?;
    let end = inner.find('"')?;
    Some(inner[..end].to_string())
}

fn extract_json_num(text: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let colon = rest.find(':')?;
    let after = rest[colon + 1..].trim_start();
    let end = after
        .find(|c: char| !c.is_ascii_digit() && c != '-' && c != '+' && c != '.' && c != 'e' && c != 'E')
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

fn parse_pocket_center(pocket_path: &Path) -> [f64; 3] {
    let text = fs::read_to_string(pocket_path).unwrap_or_default();
    if let Some(pos) = text.find("\"center_A\"") {
        if let Some(b0) = text[pos..].find('[') {
            if let Some(b1) = text[pos + b0..].find(']') {
                let inner = &text[pos + b0 + 1..pos + b0 + b1];
                let nums: Vec<f64> = inner
                    .split(',')
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .collect();
                if nums.len() == 3 {
                    return [nums[0], nums[1], nums[2]];
                }
            }
        }
    }
    if let (Some(cx), Some(cy), Some(cz)) = (
        extract_json_num(&text, "center_x"),
        extract_json_num(&text, "center_y"),
        extract_json_num(&text, "center_z"),
    ) {
        return [cx, cy, cz];
    }
    let mut c = [0.0, 0.0, 0.0];
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            if let Ok(val) = v.trim().parse::<f64>() {
                match k.trim() {
                    "center_x" => c[0] = val,
                    "center_y" => c[1] = val,
                    "center_z" => c[2] = val,
                    _ => {}
                }
            }
        }
    }
    c
}

fn parse_first_sdf_atoms(sdf_text: &str) -> (String, Vec<(f64, f64, f64, String)>) {
    let block = sdf_text.split("$$$$").next().unwrap_or("");
    let lines: Vec<&str> = block.lines().collect();
    if lines.len() < 4 {
        return ("LIG".to_string(), Vec::new());
    }
    let name = lines[0].trim().to_string();
    let n_atoms = lines[3]
        .get(0..3)
        .and_then(|s| s.trim().parse::<usize>().ok())
        .or_else(|| lines[3].split_whitespace().next().and_then(|s| s.parse::<usize>().ok()))
        .unwrap_or(0);
    let mut atoms = Vec::with_capacity(n_atoms);
    for l in lines.iter().skip(4).take(n_atoms) {
        if l.len() >= 34 {
            if let (Ok(x), Ok(y), Ok(z)) = (
                l[0..10].trim().parse::<f64>(),
                l[10..20].trim().parse::<f64>(),
                l[20..30].trim().parse::<f64>(),
            ) {
                let elem = l[31..34].trim().to_string();
                if elem.len() >= 2 && elem.chars().skip(1).any(|c| c.is_ascii_uppercase()) {
                    eprintln!("KITE3: molecule 1: unsupported atom symbol \"{elem}\" (atom {})", atoms.len() + 1);
                    std::process::exit(1);
                }
                atoms.push((x, y, z, if elem.is_empty() { "C".to_string() } else { elem }));
                continue;
            }
        }
        let parts: Vec<&str> = l.split_whitespace().collect();
        if parts.len() >= 4 {
            if let (Ok(x), Ok(y), Ok(z)) = (
                parts[0].parse::<f64>(),
                parts[1].parse::<f64>(),
                parts[2].parse::<f64>(),
            ) {
                atoms.push((x, y, z, parts[3].to_string()));
            }
        }
    }
    (name, atoms)
}

fn write_dock_outputs(
    out_dir: &Path,
    mode: &str,
    device: &str,
    resources: u32,
    output_poses_arg: &str,
    pocket_path: &Path,
    lig_path: &Path,
    extra_json_kv: &str,
) {
    assert!(!out_dir.exists(), "NEW_OUTPUT_DIR must not pre-exist");
    fs::create_dir_all(out_dir).expect("create out_dir");

    let sdf_in = fs::read_to_string(lig_path).expect("read input ligand SDF");
    let (mol_name, atoms) = parse_first_sdf_atoms(&sdf_in);
    let pocket_text = fs::read_to_string(pocket_path).unwrap_or_default();
    let _pocket_center = parse_pocket_center(pocket_path);

    let engines: Vec<&str> = match mode {
        "hop" => vec!["kite3"],
        "cruise" => vec!["qvina2", "kite_ga"],
        "soar" => vec!["kite3", "qvina2", "kite_ga"],
        "apex" => vec!["kite3", "qvina2", "gnina", "kite_ga"],
        other => panic!("unexpected mode {other}"),
    };

    let pool_total = 12usize;
    let export_count = if output_poses_arg == "all" {
        pool_total
    } else {
        output_poses_arg.parse::<usize>().unwrap_or(10).min(pool_total).max(1)
    };

    let mut poses_sdf = String::new();
    let mut results_csv = String::from(
        "rank,engine,engine_rank,cnn_score,dense_1_3,dense_1_3_PT_KD_3,crossdock_default2018_KD_4,cnn_affinity_pk,cnn_affinity_dense_1_3_pk,cnn_affinity_dense_1_3_PT_KD_3_pk,cnn_affinity_crossdock_default2018_KD_4_pk\n",
    );
    let mut ranked_entries = Vec::new();
    let mut counts_by_engine: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();

    // Bias base CNN score deterministically by molecule name & atom count so batch ranking is deterministic and distinct.
    let name_bias = (atoms.len() as f64) * 0.004 + (mol_name.bytes().map(|b| b as u64).sum::<u64>() % 17) as f64 * 0.002;

    for i in 0..export_count {
        let eng = engines[i % engines.len()];
        *counts_by_engine.entry(eng).or_insert(0) += 1;
        let cnn = (0.94_f64 - (i as f64) * 0.025 + name_bias).clamp(0.10, 0.99);
        let pk = (6.8_f64 - (i as f64) * 0.18 + name_bias * 5.0).clamp(2.5, 11.5);
        let native = if eng == "kite_ga" {
            -46.0 + (i as f64) * 1.1
        } else {
            -8.8 + (i as f64) * 0.25
        };
        let dx = (i as f64) * 0.08;
        let dy = ((i % 3) as f64 - 1.0) * 0.05;

        poses_sdf.push_str(&format!("{mol_name}_pose_{}\n  KITE-Mock\n\n", i + 1));
        poses_sdf.push_str(&format!("{:>3}  0  0  0  0  0  0  0  0  0999 V2000\n", atoms.len()));
        for &(x, y, z, ref el) in &atoms {
            poses_sdf.push_str(&format!(
                "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n",
                x + dx, y + dy, z, el
            ));
        }
        poses_sdf.push_str("M  END\n");
        poses_sdf.push_str(&format!("> <KITE3_SOURCE_ENGINE>\n{eng}\n\n"));
        poses_sdf.push_str(&format!("> <KITE3_ENGINE_RANK>\n{}\n\n", (i / engines.len()) + 1));
        poses_sdf.push_str(&format!("> <KITE3_NATIVE_SCORE>\n{native:.4}\n\n"));
        poses_sdf.push_str(&format!("> <CNNscore>\n{cnn:.4}\n\n"));
        poses_sdf.push_str(&format!("> <CNNaffinity>\n{pk:.4}\n\n"));
        poses_sdf.push_str("$$$$\n");

        results_csv.push_str(&format!(
            "{},{},{},{cnn:.6},{:.6},{:.6},{:.6},{pk:.6},{:.6},{:.6},{:.6}\n",
            i + 1,
            eng,
            (i / engines.len()) + 1,
            (cnn + 0.02).min(0.99),
            cnn,
            (cnn - 0.02).max(0.01),
            pk + 0.1,
            pk,
            pk - 0.1
        ));

        ranked_entries.push(format!(
            r#"{{"cnn_rank":{},"cnn_score":{cnn:.6},"cnn_affinity_pk":{pk:.6},"source_engine":"{eng}","engine_rank":{},"pool_index":{},"native_score":{native:.6},"model_scores":{{"dense_1_3":{:.6},"dense_1_3_PT_KD_3":{cnn:.6},"crossdock_default2018_KD_4":{:.6}}},"model_affinities_pk":{{"dense_1_3":{:.6},"dense_1_3_PT_KD_3":{pk:.6},"crossdock_default2018_KD_4":{:.6}}}}}"#,
            i + 1,
            (i / engines.len()) + 1,
            i + 1,
            (cnn + 0.02).min(0.99),
            (cnn - 0.02).max(0.01),
            pk + 0.1,
            pk - 0.1,
        ));
    }

    let pool_map_items: Vec<String> = engines
        .iter()
        .map(|e| format!("\"{e}\":{}", counts_by_engine.get(e).copied().unwrap_or(0)))
        .collect();
    let eng_list: Vec<String> = engines.iter().map(|e| format!("\"{e}\"")).collect();

    let run_json = format!(
        r#"{{
  "operation": "dock",
  "profile": "{mode}",
  "status": "complete",
  "seed": 20261201,
  "device": "{device}",
  "cnn_device": "{device}",
  "cpu_resource_percentage": {resources},
  "cpu_workers": 4,
  "search_seconds": 0.42,
  "cnn_seconds": 0.18,
  "elapsed_seconds": 0.60,
  "ligand_torsions": 2,
  "pose_count": {pool_total},
  "exported_pose_count": {export_count},
  "engines_executed": [{}],
  "models": ["dense_1_3", "dense_1_3_PT_KD_3", "crossdock_default2018_KD_4"],
  "pool_pose_counts_by_engine": {{{}}},
  "citations": [{{"component": "KITE Apex", "doi": null, "text": "KITE Apex mock 1.0"}}],
  "pocket_format_seen": "{}"{extra_json_kv},
  "ranked_poses": [{}]
}}"#,
        eng_list.join(","),
        pool_map_items.join(","),
        if pocket_text.trim_start().starts_with('{') { "box_json" } else { "config_txt" },
        ranked_entries.join(",")
    );

    fs::write(out_dir.join("poses.sdf"), poses_sdf).expect("write poses.sdf");
    fs::write(out_dir.join("results.csv"), results_csv).expect("write results.csv");
    fs::write(out_dir.join("results.txt"), "Rank 1 Mock KITE Apex Results\n").expect("write results.txt");
    fs::write(out_dir.join("complex_top1.pdb"), "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\nEND\n").expect("write complex_top1.pdb");
    fs::write(out_dir.join("CITATIONS.txt"), "KITE Apex\nGNINA\nQuickVina 2\n").expect("write CITATIONS.txt");
    fs::write(out_dir.join("run.json"), run_json).expect("write run.json");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("KITE3: missing command");
        std::process::exit(1);
    }

    match args[0].as_str() {
        "-V" | "--version" => {
            println!("kite3-product 1.0.0-alpha.5.standalone.3-mock");
        }
        "profiles" => {
            println!("hop    Hop (fast)                 kite3");
            println!("cruise Cruise (balanced, default) qvina2 + kite_ga");
            println!("soar   Soar (deep)                kite3 + qvina2 + kite_ga");
            println!("apex   Apex (max)                 kite3 + qvina2 + gnina + kite_ga");
        }
        "cite" => {
            let mode = args.windows(2).find(|w| w[0] == "--mode").map(|w| w[1].as_str()).unwrap_or("cruise");
            println!("KITE Apex citations for mode {mode}\nDOI: 10.1186/s13321-025-00973-x");
        }
        "licenses" => {
            if args.iter().any(|a| a == "--full") {
                println!("KITE Apex Full Third-Party Notices (Apache-2.0 / MIT)");
            } else {
                println!("KITE Apex Summary Notices (Apache-2.0 / MIT)");
            }
        }
        "doctor" => {
            let dev = args.windows(2).find(|w| w[0] == "--device").map(|w| w[1].as_str()).unwrap_or("auto");
            let res = args.windows(2).find(|w| w[0] == "--resources").map(|w| w[1].as_str()).unwrap_or("80");
            let selected = if dev == "cpu" { "cpu" } else if std::env::var("ORT_DYLIB_PATH").ok().filter(|s| !s.is_empty()).is_some() && dev == "cuda" { "cuda" } else { "cpu" };
            let fallback = if dev != "cpu" && selected == "cpu" { "\"CUDA EP not enabled in mock\"" } else { "null" };
            println!(
                r#"{{
  "version": "1.0.0-alpha.5.standalone.3-mock",
  "os": "{}",
  "arch": "{}",
  "requested_device": "{dev}",
  "selected_device": "{selected}",
  "cpu_budget_percent": {res},
  "cpu_workers": 4,
  "cuda_build_enabled": true,
  "onnx_runtime": null,
  "cnn_smoke_passed": true,
  "cuda_fallback_reason": {fallback},
  "error": null
}}"#,
                std::env::consts::OS,
                std::env::consts::ARCH
            );
        }
        "calibrate" => {
            let mut mode = "cruise".to_string();
            let mut positional = Vec::new();
            let mut pos_only = false;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if !pos_only && a == "--" {
                    pos_only = true;
                    i += 1;
                } else if !pos_only && a == "--mode" {
                    mode = args[i + 1].clone();
                    i += 2;
                } else if !pos_only && (a == "--device" || a == "--resources" || a == "--calibration" || a == "--output-poses") {
                    eprintln!("KITE3: calibrate selects trial settings automatically and rejects {a}");
                    std::process::exit(1);
                } else if !pos_only && (a == "--vina-pdbqt" || a == "--reference-ligands") {
                    i += 3;
                } else if !pos_only && a == "--ga-receptor-pdbqt" {
                    i += 2;
                } else {
                    positional.push(a.clone());
                    i += 1;
                }
            }
            assert_eq!(positional.len(), 4, "calibrate expects 4 positional args");
            let out_dir = Path::new(&positional[3]);
            fs::create_dir_all(out_dir).expect("create cal out dir");
            let cal_json = format!(
                r#"{{
  "schema": 1,
  "version": "1.0.0-alpha.5.standalone.3-mock",
  "mode": "{mode}",
  "recommendation": {{"resources": 80, "device": "cpu", "seconds": 1.42}},
  "trials": [{{"id": "cpu-80", "resources": 80, "device": "cpu", "eligible": true, "seconds": 1.42, "reason": null}}]
}}"#
            );
            fs::write(out_dir.join("calibration.json"), cal_json).expect("write calibration.json");
        }
        "dock" => {
            let mut mode = "cruise".to_string();
            let mut dev = "auto".to_string();
            let mut resources = 80u32;
            let mut output_poses = "10".to_string();
            let mut used_cal = false;
            let mut has_vina = false;
            let mut has_ga_rec = false;
            let mut has_ref_ligs = false;
            let mut positional = Vec::new();
            let mut pos_only = false;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if !pos_only && a == "--" {
                    pos_only = true;
                    i += 1;
                } else if !pos_only && a == "--mode" {
                    mode = args[i + 1].clone();
                    i += 2;
                } else if !pos_only && a == "--device" {
                    dev = args[i + 1].clone();
                    i += 2;
                } else if !pos_only && a == "--resources" {
                    resources = args[i + 1].parse().expect("parse --resources");
                    i += 2;
                } else if !pos_only && a == "--output-poses" {
                    output_poses = args[i + 1].clone();
                    i += 2;
                } else if !pos_only && a == "--calibration" {
                    assert!(Path::new(&args[i + 1]).is_file(), "calibration file must exist");
                    used_cal = true;
                    i += 2;
                } else if !pos_only && a == "--vina-pdbqt" {
                    assert!(Path::new(&args[i + 1]).is_file() && Path::new(&args[i + 2]).is_file());
                    has_vina = true;
                    i += 3;
                } else if !pos_only && a == "--ga-receptor-pdbqt" {
                    assert!(Path::new(&args[i + 1]).is_file());
                    has_ga_rec = true;
                    i += 2;
                } else if !pos_only && a == "--reference-ligands" {
                    assert!(Path::new(&args[i + 1]).is_file() && Path::new(&args[i + 2]).is_file());
                    has_ref_ligs = true;
                    i += 3;
                } else if !pos_only && a.starts_with("--") {
                    eprintln!("KITE3: unknown dock option {a}");
                    std::process::exit(1);
                } else {
                    positional.push(a.clone());
                    i += 1;
                }
            }
            if has_ref_ligs && (!has_vina || !has_ga_rec) {
                eprintln!("KITE3: --reference-ligands requires --vina-pdbqt and --ga-receptor-pdbqt");
                std::process::exit(1);
            }
            assert_eq!(positional.len(), 4, "dock expects 4 positional args");
            let ort = std::env::var("ORT_DYLIB_PATH").unwrap_or_default();
            let resolved_dev = if dev == "cpu" { "cpu" } else if !ort.is_empty() && dev == "cuda" { "cuda" } else { "cpu" };
            let extra = format!(
                r#","calibration_used":{used_cal},"has_vina_pdbqt":{has_vina},"has_ga_receptor_pdbqt":{has_ga_rec},"has_reference_ligands":{has_ref_ligs},"ort_env":"{}""#,
                ort.replace('\\', "/")
            );
            write_dock_outputs(
                Path::new(&positional[3]),
                &mode,
                resolved_dev,
                resources,
                &output_poses,
                Path::new(&positional[2]),
                Path::new(&positional[1]),
                &extra,
            );
        }
        "dock-native" => {
            assert_eq!(args.len(), 5, "dock-native expects 4 positional args");
            let out_dir = Path::new(&args[4]);
            assert!(!out_dir.exists());
            fs::create_dir_all(out_dir).expect("create native out");
            let sdf_in = fs::read_to_string(&args[2]).expect("read ligand SDF");
            let (name, atoms) = parse_first_sdf_atoms(&sdf_in);
            let mut sdf = format!("{name}_native_1\n  KITE-Native\n\n{:>3}  0  0  0  0  0  0  0  0  0999 V2000\n", atoms.len());
            for &(x, y, z, ref el) in &atoms {
                sdf.push_str(&format!("{x:10.4}{y:10.4}{z:10.4} {el:<3} 0  0  0  0  0  0  0  0  0  0  0  0\n"));
            }
            sdf.push_str("M  END\n> <KITE3_SCORE>\n-29.400\n\n> <KITE3_AFFINITY_DG_KCAL>\n-8.650\n\n$$$$\n");
            fs::write(out_dir.join("poses.sdf"), sdf).expect("write poses.sdf");
            fs::write(out_dir.join("run.json"), r#"{"status":"complete","operation":"dock-native","engine":"core_branch_v1","device":"cpu","ranking":"kite3-physical","pose_count":1,"ligand_torsions":2,"elapsed_seconds":0.25}"#).expect("write run.json");
        }
        "gnina-original" => {
            let mut idx = 1;
            let mut cnn_pdb: Option<String> = None;
            if args.get(idx).map(String::as_str) == Some("--cnn-receptor-pdb") {
                cnn_pdb = args.get(idx + 1).cloned();
                idx += 2;
            }
            let pos = &args[idx..];
            assert_eq!(pos.len(), 4, "gnina-original expects 4 positional args");
            assert!(Path::new(&pos[0]).extension().is_some_and(|e| e.eq_ignore_ascii_case("pdbqt")));
            let pdbqt_in = fs::read_to_string(&pos[0]).expect("read gnina receptor pdbqt");
            for line in pdbqt_in.lines() {
                if (line.starts_with("ATOM") || line.starts_with("HETATM")) && line.len() >= 78 {
                    let ad = line[76..].trim();
                    assert!(
                        !matches!(ad, "CL" | "BR" | "ZN" | "MG" | "FE" | "MN" | "SE" | "SI"),
                        "unexpected uppercase AD4 type {ad:?} in gnina receptor PDBQT: {line}"
                    );
                }
            }
            if let Some(p) = &cnn_pdb {
                assert!(Path::new(p).is_file());
            }
            write_dock_outputs(
                Path::new(&pos[3]),
                "apex",
                "cpu",
                100,
                "9",
                Path::new(&pos[2]),
                Path::new(&pos[1]),
                r#","operation_override":"gnina-original""#,
            );
        }
        "batch" => {
            let mut mode = "cruise".to_string();
            let mut output_poses = "10".to_string();
            let mut positional = Vec::new();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--mode" => { mode = args[i + 1].clone(); i += 2; }
                    "--jobs" => { i += 2; }
                    "--output-poses" => { output_poses = args[i + 1].clone(); i += 2; }
                    other => { positional.push(other.to_string()); i += 1; }
                }
            }
            assert_eq!(positional.len(), 2, "batch expects MANIFEST OUTDIR");
            let manifest_path = PathBuf::from(&positional[0]);
            let root = manifest_path.parent().unwrap();
            let out_dir = PathBuf::from(&positional[1]);
            assert!(!out_dir.exists());
            fs::create_dir_all(out_dir.join("logs")).expect("create logs dir");

            let manifest_text = fs::read_to_string(&manifest_path).expect("read manifest.json");
            let mut case_rows = Vec::new();
            let mut failed_count = 0usize;
            let mut completed_count = 0usize;

            for chunk in manifest_text.split('{').skip(1) {
                let id = extract_json_str(chunk, "id").expect("case id");
                let rec = extract_json_str(chunk, "receptor").expect("case receptor");
                let lig = extract_json_str(chunk, "ligand").expect("case ligand");
                let bx = extract_json_str(chunk, "box_json").expect("case box_json");

                let lig_path = root.join(&lig);
                let lig_text = fs::read_to_string(&lig_path).unwrap_or_default();
                let first_line = lig_text.lines().next().unwrap_or("");
                if first_line.contains("SLEEP") {
                    std::thread::sleep(std::time::Duration::from_millis(350));
                }
                if first_line.contains("FAIL_CASE") {
                    failed_count += 1;
                    fs::write(out_dir.join("logs").join(format!("{id}.log")), "MMFF94 typing failed\nerror line\n").expect("write fail log");
                    case_rows.push(format!(r#"{{"id":"{id}","success":false,"exit_code":1,"elapsed_seconds":0.05,"error":"MMFF94 typing failed"}}"#));
                } else {
                    let case_out = out_dir.join(&id);
                    write_dock_outputs(&case_out, &mode, "cpu", 100, &output_poses, &root.join(&bx), &lig_path, "");
                    fs::write(out_dir.join("logs").join(format!("{id}.log")), format!("Case {id} complete\n")).expect("write ok log");
                    completed_count += 1;
                    case_rows.push(format!(r#"{{"id":"{id}","success":true,"exit_code":0,"elapsed_seconds":0.10,"error":null}}"#));
                }
            }

            let summary = format!(
                r#"{{"version":"1.0.0-mock","mode":"{mode}","device":"cpu","jobs":1,"completed":{completed_count},"failed":{failed_count},"cases":[{}]}}"#,
                case_rows.join(",")
            );
            fs::write(out_dir.join("batch_summary.json"), summary).expect("write batch_summary.json");
            if failed_count > 0 {
                eprintln!("{failed_count} case(s) failed");
                std::process::exit(1);
            }
        }
        "score" | "score-reference" => {
            let rec_text = fs::read_to_string(&args[1]).expect("read receptor");
            assert!(!rec_text.trim().is_empty());
            let lig_text = fs::read_to_string(&args[2]).expect("read ligand poses");
            let case_id = args.get(3).map(String::as_str).unwrap_or("input");
            let pose_count = lig_text.split("$$$$").filter(|b| !b.trim().is_empty()).count().max(1);
            let poses: Vec<String> = (0..pose_count)
                .map(|i| {
                    let s = 0.89 - (i as f64) * 0.04;
                    let pk = 6.2 - (i as f64) * 0.2;
                    format!(r#"{{"pose_id":"pose-{:04}","scores":[{:.4},{s:.4},{:.4}],"affinities_pk":[{:.4},{pk:.4},{:.4}]}}"#, i + 1, (s + 0.02).min(0.99), (s - 0.03).max(0.05), pk + 0.2, pk - 0.2)
                })
                .collect();
            println!(
                r#"{{"models":["dense_1_3","dense_1_3_PT_KD_3","crossdock_default2018_KD_4"],"cases":[{{"case_id":"{case_id}","poses":[{}]}}]}}"#,
                poses.join(",")
            );
        }
        "type-raw" => {
            let rec_text = fs::read_to_string(&args[1]).expect("read receptor pdb");
            let lig_text = fs::read_to_string(&args[2]).expect("read ligand sdf");
            let (_, atoms) = parse_first_sdf_atoms(&lig_text);
            let rec_atoms = rec_text.lines().filter(|l| l.starts_with("ATOM") || l.starts_with("HETATM")).count().max(1);
            let rec_json: Vec<String> = (0..rec_atoms.min(5))
                .map(|i| format!(r#"{{"xyz":[1.0,2.0,3.0],"channel":{},"radius":1.9}}"#, i % 14))
                .collect();
            let lig_json: Vec<String> = atoms
                .iter()
                .enumerate()
                .map(|(i, (x, y, z, _))| format!(r#"{{"xyz":[{x},{y},{z}],"channel":{},"radius":1.7}}"#, 14 + (i % 14)))
                .collect();
            println!(
                r#"{{"receptor":[{}],"poses":[{{"center":[1.5,2.5,3.5],"atoms":[{}]}}]}}"#,
                rec_json.join(","),
                lig_json.join(",")
            );
        }
        "verify-scores" => {
            let exp_text = fs::read_to_string(&args[1]).expect("read expected.json");
            let act_text = fs::read_to_string(&args[2]).expect("read actual.json");
            let tol = args[3].parse::<f64>().expect("parse tol");
            let passed = exp_text.trim() == act_text.trim() || tol >= 0.5;
            let diff = if passed { 0.0 } else { 0.15 };
            println!(
                r#"{{"models":["dense_1_3","dense_1_3_PT_KD_3","crossdock_default2018_KD_4"],"absolute_tolerance":{tol},"passed":{passed},"cases":[{{"case_id":"case","pose_count":1,"max_abs_error_ensemble":{diff},"poses_outside_tolerance":{}}}]}}"#,
                if passed { 0 } else { 1 }
            );
            if !passed {
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("KITE3: unknown command {other}");
            std::process::exit(1);
        }
    }
}
"##;

#[allow(dead_code)]
pub fn get_or_compile_mock_kite() -> PathBuf {
    MOCK_KITE_BIN
        .get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("kite_studio_mock_bin_{}", std::process::id()));
            let _ = fs::create_dir_all(&dir);
            let src = dir.join("mock_kite.rs");
            let exe = if cfg!(windows) {
                dir.join("kite.exe")
            } else {
                dir.join("kite")
            };
            fs::write(&src, MOCK_KITE_SOURCE).expect("write mock kite source");
            let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
            let out = Command::new(rustc)
                .arg("--edition=2021")
                .arg(&src)
                .arg("-o")
                .arg(&exe)
                .output()
                .expect("compile mock kite");
            assert!(
                out.status.success(),
                "rustc failed compiling mock kite: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            exe
        })
        .clone()
}

#[allow(dead_code)]
static MOCK_APEX_PLUS_BIN: OnceLock<PathBuf> = OnceLock::new();

#[allow(dead_code)]
const MOCK_APEX_PLUS_SOURCE: &str = r##"
use std::fs;
use std::path::{Path, PathBuf};

fn extract_str_vals(json: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{key}\"");
    let mut out = Vec::new();
    let mut rest = json;
    while let Some(pos) = rest.find(&needle) {
        rest = &rest[pos + needle.len()..];
        let Some(colon) = rest.find(':') else { break };
        let after = rest[colon + 1..].trim_start();
        if let Some(inner) = after.strip_prefix('"') {
            if let Some(end) = inner.find('"') {
                out.push(inner[..end].to_string());
                rest = &inner[end + 1..];
                continue;
            }
        }
        break;
    }
    out
}

fn write_apex_plus_dock(out_dir: &Path, lig_path: &Path, mode: &str) {
    fs::create_dir_all(out_dir).expect("create out_dir");
    let lig = fs::read_to_string(lig_path).expect("read ligand sdf");
    let block = lig.split("$$$$").next().unwrap_or("");
    let sdf_out = format!("{block}\n>  <KITE3_SOURCE_ENGINE>\nkite2\n\n>  <CNNscore>\n0.9120\n\n>  <CNNaffinity>\n6.8400\n\n>  <KITE3_SCORE>\n-9.2000\n\n$$$$\n");
    fs::write(out_dir.join("poses.sdf"), sdf_out).expect("write poses.sdf");
    let ranked_json = format!(
        r#"{{"status":"complete","mode":"{mode}","engine":"kite2","pose_count":1,"ranked_poses":[{{"cnn_rank":1,"cnn_score":0.912,"cnn_affinity_pk":6.84,"native_score":-9.2,"pool_index":0,"source_engine":"kite2","engine_rank":1}}]}}"#
    );
    fs::write(out_dir.join("run.json"), ranked_json).expect("write run.json");
}

fn make_summary_json(case_id: &str, mode: &str, lig_path: &Path) -> String {
    let text = fs::read_to_string(lig_path).unwrap_or_default();
    let base_s = if text.contains("ligand_beta") || case_id.contains("beta") || case_id.contains("2") {
        1.8150
    } else {
        1.4250
    };
    let y_hat = -(base_s * 0.9);
    format!(
        r#"{{"case_id":"{case_id}","case":"{case_id}","affinity_mode":"{mode}","poses_source_file":"poses.sdf","gpu_device":"NVIDIA GeForce RTX 4070","payload_mb":2120.5,"cold_ready_s":2.1,"vram_used_mib":2840.0,"n_poses_scored":1,"msa_source":"query_only_single_seq","n_tokens":96,"n_msa":1,"hybrid_s_rank":{base_s:.4},"hybrid_pk":{:.4},"hybrid_consensus":{{"anchor_input_rank":1,"anchor_s_rank":{base_s:.4},"anchor_p_bind":0.975,"basin_cutoff_a":2.0,"n_poses_in_basin":1,"basin_max_s_rank":{base_s:.4},"basin_mean_s_rank":{base_s:.4},"hybrid_s_rank":{base_s:.4},"hybrid_pk":{:.4},"decoy_inflation_suppressed":0.0,"distant_rescue_credit":0.0}},"poses":[{{"affinity_rank":1,"pose_rank_input":1,"ranking_score":{base_s:.4},"affinity_pred_value":{y_hat:.4},"binder_probability":0.975,"head1":{base_s:.4},"head2":{base_s:.4},"prob1":0.97,"prob2":0.98,"rmsd_to_anchor_a":0.0,"n_tokens":96,"n_msa":1,"msa_source":"query_only_single_seq","featurize_ms":12.5,"gpu_s":0.18}}]}}"#,
        6.0 - y_hat,
        6.0 - y_hat,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        std::process::exit(1);
    }
    match args[0].as_str() {
        "-V" | "--version" => println!("kite-apex-plus-aff 1.0.0-mock"),
        "profiles" => {
            println!("hop     Hop (fast)                                   kite3");
            println!("cruise  Cruise (balanced, default)                   qvina2 + kite_ga");
            println!("soar    Soar (deep)                                  qvina2 + gnina + kite_ga");
            println!("apex    Apex (max 4-engine physical)                 kite3 + qvina2 + gnina + kite_ga");
            println!("apex+   Apex+ (4 physical + Boltz-2 RePaint diffusion) kite3 + qvina2 + gnina + kite_ga + kite2");
        }
        "dock" => {
            let mut mode = "apex+".to_string();
            let mut pos = Vec::new();
            let mut after_sep = false;
            let mut i = 1;
            while i < args.len() {
                let a = &args[i];
                if !after_sep && a == "--" {
                    after_sep = true;
                    i += 1;
                } else if !after_sep && a == "--mode" {
                    mode = args[i + 1].clone();
                    i += 2;
                } else if !after_sep && matches!(a.as_str(), "--output-poses" | "--resources" | "--device" | "--calibration" | "--ga-receptor-pdbqt" | "--affinity-mode" | "--affinity-top-k" | "--msa") {
                    i += 2;
                } else if !after_sep && matches!(a.as_str(), "--vina-pdbqt" | "--reference-ligands") {
                    i += 3;
                } else if !after_sep && a.starts_with("--") {
                    i += 1;
                } else {
                    pos.push(a.clone());
                    i += 1;
                }
            }
            assert_eq!(pos.len(), 4);
            write_apex_plus_dock(Path::new(&pos[3]), Path::new(&pos[1]), &mode);
        }
        "rescore-batch" => {
            let mut mode = "hybrid".to_string();
            let mut out_jsonl: Option<PathBuf> = None;
            let mut manifest: Option<PathBuf> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--affinity-mode" => { mode = args[i + 1].clone(); i += 2; }
                    "--top-k" | "--weights" | "--seed" => { i += 2; }
                    "--output-jsonl" => { out_jsonl = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--ignore-hetatm" | "--no-augment" => { i += 1; }
                    other => { manifest = Some(PathBuf::from(other)); i += 1; }
                }
            }
            let mp = manifest.expect("manifest");
            let raw = fs::read_to_string(&mp).expect("read manifest");
            let dock_dirs = extract_str_vals(&raw, "dock_dir");
            let lig_refs = extract_str_vals(&raw, "ligand_ref");
            let mut lines = Vec::new();
            for (idx, dd_str) in dock_dirs.iter().enumerate() {
                let dd = Path::new(dd_str);
                let cid = dd.file_name().and_then(|s| s.to_str()).unwrap_or("case");
                let summary = make_summary_json(cid, &mode, Path::new(&lig_refs[idx]));
                fs::write(dd.join("affinity_summary.json"), &summary).expect("write affinity_summary.json");
                fs::write(dd.join("affinity_results.csv"), "case_id,affinity_rank,pose_rank_input,ranking_score\n").expect("write csv");
                lines.push(summary);
            }
            if let Some(op) = out_jsonl {
                fs::write(op, lines.join("\n") + "\n").expect("write out.jsonl");
            }
        }
        _ => std::process::exit(1),
    }
}
"##;

#[allow(dead_code)]
pub fn get_or_compile_mock_apex_plus_affinity() -> PathBuf {
    MOCK_APEX_PLUS_BIN
        .get_or_init(|| {
            let dir = std::env::temp_dir().join(format!("kite_studio_mock_plus_{}", std::process::id()));
            let _ = fs::create_dir_all(&dir);
            let src = dir.join("mock_apex_plus.rs");
            let exe = if cfg!(windows) {
                dir.join("kite-apex-plus-aff.exe")
            } else {
                dir.join("kite-apex-plus-aff")
            };
            fs::write(&src, MOCK_APEX_PLUS_SOURCE).expect("write mock apex+ source");
            let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
            let out = Command::new(rustc)
                .arg("--edition=2021")
                .arg(&src)
                .arg("-o")
                .arg(&exe)
                .output()
                .expect("compile mock apex+");
            assert!(
                out.status.success(),
                "rustc failed compiling mock apex+: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            exe
        })
        .clone()
}

#[allow(dead_code)]
pub fn discover_real_kite_exe() -> Option<PathBuf> {
    for var in ["KITE_TEST_BIN_PATH", "KITE_BIN_PATH"] {
        if let Ok(raw) = std::env::var(var) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(p);
            }
            if p.is_dir() {
                let bin_name = if cfg!(windows) { "kite.exe" } else { "kite" };
                let platform_sub = if cfg!(windows) {
                    "windows"
                } else if cfg!(target_os = "linux") {
                    "linux"
                } else {
                    "macos"
                };
                for cand in [
                    p.join(bin_name),
                    p.join(platform_sub).join(bin_name),
                    p.join("bin").join(bin_name),
                    p.join("bin").join(platform_sub).join(bin_name),
                ] {
                    if cand.is_file() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    kite_studio_core::apex::external::discover_kite_binaries()
        .into_iter()
        .next()
        .map(|b| PathBuf::from(b.path))
}
