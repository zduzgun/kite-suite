//! Standalone verification CLI for `apex_vina` (`dock` and `score`).
//!
//! Used for independent Linux `--release` validation on DEV `5avf` / `4zxy` / `1g50` / `1v79`.
//! Not compiled when `apex_vina` is linked as a library crate into `kite3`.

use apex_vina::grid::eval_exact_pose;
use apex_vina::prep::{load_receptor_pocket, parse_single_ligand_sdf, Conf, TreeScratch};
use apex_vina::{search_with_diagnostics, Policy, Pose};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("apex_vina_cli: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<String>) -> Result<(), String> {
    match args.first().map(String::as_str) {
        Some("dock") => run_dock(&args[1..]),
        Some("score") => run_score(&args[1..]),
        _ => Err(
            "usage:\n  apex_vina_cli dock --policy qvina2|gnina --receptor REC.pdb --ligand LIG.sdf --box BOX.json [--seed N] [--max-poses K] [--out-sdf OUT.sdf] [--out-json OUT.json]\n  apex_vina_cli score --receptor REC.pdb --poses POSES.sdf"
                .to_string(),
        ),
    }
}

fn run_dock(args: &[String]) -> Result<(), String> {
    let mut policy: Option<Policy> = None;
    let mut receptor: Option<PathBuf> = None;
    let mut ligand: Option<PathBuf> = None;
    let mut box_json: Option<PathBuf> = None;
    let mut seed: u64 = 20261201;
    let mut max_poses: usize = 10;
    let mut out_sdf: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--policy" => {
                policy = Some(match val.as_str() {
                    "qvina2" => Policy::Qvina2,
                    "gnina" => Policy::Gnina,
                    other => return Err(format!("unknown --policy {other:?}; use qvina2 or gnina")),
                });
            }
            "--receptor" => receptor = Some(PathBuf::from(val)),
            "--ligand" => ligand = Some(PathBuf::from(val)),
            "--box" => box_json = Some(PathBuf::from(val)),
            "--seed" => seed = val.parse().map_err(|_| "invalid --seed integer")?,
            "--max-poses" => max_poses = val.parse().map_err(|_| "invalid --max-poses integer")?,
            "--out-sdf" => out_sdf = Some(PathBuf::from(val)),
            "--out-json" => out_json = Some(PathBuf::from(val)),
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 2;
    }

    let policy = policy.ok_or("missing --policy")?;
    let receptor = receptor.ok_or("missing --receptor")?;
    let ligand = ligand.ok_or("missing --ligand")?;
    let box_json = box_json.ok_or("missing --box")?;

    let t0 = Instant::now();
    let (poses, diag) =
        search_with_diagnostics(&receptor, &ligand, &box_json, policy, seed, max_poses)?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    if let Some(ref sdf_path) = out_sdf {
        let template = fs::read_to_string(&ligand)
            .map_err(|e| format!("failed to read ligand template {}: {e}", ligand.display()))?;
        let rendered = render_poses_sdf(&template, policy, &poses)?;
        fs::write(sdf_path, rendered)
            .map_err(|e| format!("failed to write {}: {e}", sdf_path.display()))?;
    }

    let scores_str: Vec<String> = poses
        .iter()
        .map(|p| format!("{:.5}", p.native_score))
        .collect();
    let json = format!(
        "{{\n  \"policy\": \"{}\",\n  \"seed\": {},\n  \"max_poses\": {},\n  \"pose_count\": {},\n  \"elapsed_seconds\": {:.6},\n  \"chains\": {},\n  \"worker_threads\": {},\n  \"ligand_sdf_atoms\": {},\n  \"ligand_heavy_atoms\": {},\n  \"active_torsions\": {},\n  \"receptor_pocket_atoms\": {},\n  \"mc_steps\": {},\n  \"bfgs_calls\": {},\n  \"bfgs_steps\": {},\n  \"visited_skips\": {},\n  \"native_scores_kcal_mol\": [{}]\n}}\n",
        diag.policy.as_str(),
        seed,
        max_poses,
        poses.len(),
        elapsed_s,
        diag.chains,
        diag.worker_threads,
        diag.ligand_sdf_atoms,
        diag.ligand_heavy_atoms,
        diag.active_torsions,
        diag.receptor_pocket_atoms,
        diag.mc_steps,
        diag.bfgs_calls,
        diag.bfgs_steps,
        diag.visited_skips,
        scores_str.join(", ")
    );

    if let Some(ref json_path) = out_json {
        fs::write(json_path, &json)
            .map_err(|e| format!("failed to write {}: {e}", json_path.display()))?;
    }
    print!("{json}");
    Ok(())
}

fn render_poses_sdf(template_sdf: &str, policy: Policy, poses: &[Pose]) -> Result<String, String> {
    let norm = template_sdf.replace("\r\n", "\n");
    let lines: Vec<&str> = norm.lines().collect();
    let rec_end = lines
        .iter()
        .position(|l| l.trim_end() == "$$$$")
        .unwrap_or(lines.len());
    let rec = &lines[..rec_end];
    let counts = *rec.get(3).ok_or("missing counts line in ligand SDF")?;
    let na: usize = counts[0..3]
        .trim()
        .parse()
        .map_err(|_| "bad atom count in template SDF")?;
    let mol_end = rec
        .iter()
        .position(|l| l.trim_end() == "M  END")
        .ok_or("template SDF lacks M  END")?;

    let mut out = String::new();
    for (rank, pose) in poses.iter().enumerate() {
        if pose.coordinates.len() != na {
            return Err(format!(
                "pose {} coordinate count {} != SDF atom count {}",
                rank + 1,
                pose.coordinates.len(),
                na
            ));
        }
        writeln!(
            out,
            "APEX_{}_Pose_{}\n  APEX_VINA_RS      3D\n\n{}",
            policy.as_str().to_ascii_uppercase(),
            rank + 1,
            counts
        )
        .unwrap();
        for (k, &[x, y, z]) in pose.coordinates.iter().enumerate() {
            let orig = rec[4 + k];
            let tail = if orig.len() >= 30 { &orig[30..] } else { "" };
            writeln!(out, "{x:10.4}{y:10.4}{z:10.4}{tail}").unwrap();
        }
        for l in &rec[4 + na..=mol_end] {
            writeln!(out, "{l}").unwrap();
        }
        writeln!(
            out,
            ">  <APEX_POLICY>\n{}\n\n>  <APEX_VINA_RANK>\n{}\n\n>  <minimizedAffinity>\n{:.5}\n\n$$$$",
            policy.as_str(),
            rank + 1,
            pose.native_score
        )
        .unwrap();
    }
    Ok(out)
}

fn run_score(args: &[String]) -> Result<(), String> {
    let mut receptor: Option<PathBuf> = None;
    let mut poses_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--receptor" => receptor = Some(PathBuf::from(val)),
            "--poses" => poses_path = Some(PathBuf::from(val)),
            other => return Err(format!("unknown option {other:?}")),
        }
        i += 2;
    }
    let receptor = receptor.ok_or("missing --receptor")?;
    let poses_path = poses_path.ok_or("missing --poses")?;
    score_sdf_records(&receptor, &poses_path)
}

fn score_sdf_records(rec_path: &Path, sdf_path: &Path) -> Result<(), String> {
    let rec = load_receptor_pocket(rec_path, None)?;
    let sdf_text = fs::read_to_string(sdf_path)
        .map_err(|e| format!("failed to read {}: {e}", sdf_path.display()))?
        .replace("\r\n", "\n");

    let mut idx = 0usize;
    for (raw_idx, block) in sdf_text.split("$$$$").enumerate() {
        let body = if raw_idx == 0 {
            block
        } else {
            block.strip_prefix('\n').unwrap_or(block)
        };
        if body.trim().is_empty() {
            continue;
        }
        idx += 1;
        let single = format!("{}\n$$$$\n", body.trim_end_matches('\n'));
        let lig = parse_single_ligand_sdf(&single)?;
        let conf = Conf::reference(&lig);
        let mut scratch = TreeScratch::new(&lig);
        lig.forward_kinematics(&conf, &mut scratch);
        let sc = eval_exact_pose(&lig, &rec, &scratch.heavy_xyz);
        if writeln!(
            std::io::stdout(),
            "pose={} name={:?} tors={} affinity={:.5} intra={:.5} g1={:.5} g2={:.5} rep={:.5} hyd={:.5} hb={:.5}",
            idx,
            lig.name,
            lig.num_active_torsions,
            sc.affinity_kcal_mol,
            sc.intra_energy_curled,
            sc.inter_unweighted.gauss1,
            sc.inter_unweighted.gauss2,
            sc.inter_unweighted.repulsion,
            sc.inter_unweighted.hydrophobic,
            sc.inter_unweighted.hbond,
        )
        .is_err()
        {
            break;
        }
    }
    Ok(())
}
