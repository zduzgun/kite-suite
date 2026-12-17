#[cfg(feature = "embedded-cnn")]
mod batch;
#[cfg(feature = "embedded-cnn")]
mod calibration;
#[cfg(feature = "embedded-cnn")]
mod cnn;
#[cfg(feature = "cuda-cnn")]
mod cuda;
#[cfg(feature = "embedded-cnn")]
mod dock;
#[cfg(feature = "embedded-cnn")]
mod pocket;
#[cfg(all(feature = "embedded-cnn", target_os = "linux"))]
mod kite2_support;
#[cfg(feature = "embedded-cnn")]
mod doctor;
#[cfg(feature = "embedded-cnn")]
mod ga_symmetry;
#[cfg(feature = "embedded-cnn")]
mod gnina_original;
#[cfg(feature = "embedded-cnn")]
mod citations;
#[cfg(feature = "embedded-cnn")]
mod complex;
#[cfg(feature = "embedded-cnn")]
mod progress;
mod parity;
#[cfg(any(feature = "embedded-cnn", test))]
mod resources;
mod profile;
mod splash;
#[cfg(feature = "embedded-cnn")]
mod raw;
#[cfg(feature = "embedded-cnn")]
mod score_layout;

use kite3_search::engine::KITE3Engine;
use kite3_search::io::write_poses_to_sdf_with_affinity;
use std::io::IsTerminal;
use std::{env, fs, io, path::Path, process::ExitCode};

const HELP: &str = "KITE3 research release candidate

  kite dock-native RECEPTOR.pdb LIGAND.sdf BOX.json NEW_OUTPUT_DIR
      Run the current in-process KITE3 CPU search and physical ranking.
  kite verify-scores REFERENCE.json CANDIDATE.json ABS_TOLERANCE
      Compare fixed-pose scores and Top1 selections in two JSON score sets.
  kite profiles
      List the pose generators used by each docking mode.
";

fn welcome() {
    if !io::stdout().is_terminal() {
        help();
        return;
    }
    if splash::print().unwrap_or(false) {
        println!(
            "KITE Apex {}  |  kite dock --help  |  kite profiles",
            env!("CARGO_PKG_VERSION")
        );
        return;
    }
    println!("KITE Apex {}", env!("CARGO_PKG_VERSION"));
    #[cfg(feature = "embedded-cnn")]
    println!("\n  {DOCK_EXAMPLE}\n  kite dock --help   Docking options");
    println!("  kite profiles      Show the four profiles\n  kite --help        Show all commands");
}

#[cfg(feature = "embedded-cnn")]
const DOCK_USAGE: &str = "kite dock [--mode hop|cruise|soar|apex|apex+] [--output-poses N|all] RECEPTOR.pdb LIGAND.sdf POCKET.txt|BOX.json NEW_OUTPUT_DIR";

#[cfg(feature = "embedded-cnn")]
const DOCK_EXAMPLE: &str = "kite dock --mode apex receptor.pdb ligand.sdf config.txt results";

#[cfg(feature = "embedded-cnn")]
fn dock_help() {
    println!("Dock and rank poses with the three embedded CNNs.\n\nUsage: {DOCK_USAGE}\nExample: {DOCK_EXAMPLE}");
    println!("\nPocket: config.txt with center_x/y/z and size_x/y/z in Angstroms, or an existing box JSON.");
    println!("Use an output directory that does not exist yet.");
    println!("Outputs: results.txt, results.csv, poses.sdf, complex_top1.pdb, run.json, CITATIONS.txt.");
    println!("Profiles: hop, cruise (default), soar, apex, apex+. See kite profiles.");
    println!("--output-poses N|all: export the top N ranked poses (default: 10), or the complete ranked pool.");
    println!("--resources 60|80|100: limit CPU workers (default: 80 percent of available CPUs).");
    println!("--device auto|cpu|cuda: choose the final CNN backend (default: auto). Auto uses CUDA when available and falls back to CPU.");
    println!("--calibration FILE: use a recommendation from kite calibrate. Explicit resource and device flags take precedence.");
    println!("--kite2 PATH: KITE2 Linux launcher for Apex+ (or set KITE2_BIN). Apex+ takes config.txt.");
    println!("\nPrepared inputs can be supplied with:");
    println!("  --vina-pdbqt RECEPTOR.pdbqt QUERY.pdbqt");
    println!("  --ga-receptor-pdbqt RECEPTOR.pdbqt");
    println!("  --reference-ligands GNINA.sdf GA.sdf");
}

fn help() {
    print!("{HELP}");
    #[cfg(feature = "embedded-cnn")]
    println!("  kite batch MANIFEST.json NEW_OUTPUT_DIR\n      Run independent CPU docking jobs. Run kite batch --help.");
    #[cfg(feature = "embedded-cnn")]
    println!("  kite doctor [--device auto|cpu|cuda] [--resources 60|80|100] [--json]\n      Check CPU worker budgeting and actual CNN inference without docking.");
    #[cfg(feature = "embedded-cnn")]
    println!("  kite calibrate [--mode MODE] RECEPTOR.pdb LIGAND.sdf POCKET.txt|BOX.json NEW_OUTPUT_DIR\n      Measure docking latency and save a validated local recommendation. Run kite calibrate --help.");
    #[cfg(feature = "embedded-cnn")]
    print!(
        "\nCPU docking and raw scoring (development)\n  kite dock [--mode hop|cruise|soar|apex|apex+] [--output-poses N|all] RECEPTOR.pdb LIGAND.sdf POCKET.txt|BOX.json NEW_OUTPUT_DIR\n  kite dock --ga-receptor-pdbqt RECEPTOR.pdbqt RECEPTOR.pdb LIGAND.sdf POCKET.txt|BOX.json NEW_OUTPUT_DIR\n      The dock command accepts --vina-pdbqt RECEPTOR.pdbqt QUERY.pdbqt for QVina2 and GNINA.\n      --reference-ligands GNINA.sdf GA.sdf selects the prepared ligand paths for enabled GNINA and KITE-GA generators.\n      --ga-receptor-pdbqt optionally supplies prepared receptor hydrogens for KITE-GA.\n      Rank fresh physical poses with three embedded CNNs. Default mode: cruise. Run kite profiles to list each mode's pose generators.\n  kite gnina-original [--cnn-receptor-pdb RECEPTOR.pdb] RECEPTOR.pdbqt LIGAND.sdf BOX.json NEW_OUTPUT_DIR\n      Original GNINA v1.3.3 pose pipeline (explicit-H V2000 or V3000 ligand, CNN-ranked refined pool, 1 A filter, 9 poses).\n  kite score RECEPTOR.pdb POSES.sdf [CASE_ID]\n      Score existing SDF poses with the embedded CNNs.\n\nCNN diagnostics\n  kite type-raw RECEPTOR.pdb POSES.sdf\n      Report atom channels, radii and grid centers.\n  kite score-grid CASE_ID POSE_1.f32 [POSE_2.f32 ...]\n      Run the three embedded CNNs on prepared 28 x 48 x 48 x 48 FP32 grids.\n  kite score-typed CASE.json\n      Voxelize atoms with supplied channels, radii and center, then score.\n"
    );
}

fn main() -> ExitCode {
    match run(env::args_os().skip(1).collect()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(message) => {
            eprintln!("KITE3: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: Vec<std::ffi::OsString>) -> Result<bool, String> {
    let command = args.first().and_then(|arg| arg.to_str());
    match (command, &args[..]) {
        (None, []) => welcome(),
        (Some("-h" | "--help" | "help"), [_]) => help(),
        (Some("-V" | "--version"), [_]) => println!("kite3-product {}", env!("CARGO_PKG_VERSION")),
        (Some("profiles"), [_]) => {
            for profile in profile::Profile::ALL {
                println!("{:<6} {:<26} {}", profile.name(), profile.label(), profile.engines().join(" + "));
            }
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("cite"), args) => {
            let mode = match args {
                [_] => profile::Profile::default(),
                [_, flag, mode] if flag == "--mode" => profile::Profile::parse(mode)?,
                _ => return Err("usage: kite cite [--mode hop|cruise|soar|apex|apex+]".into()),
            };
            let engines = mode.engines();
            print!("{}", citations::format(&citations::for_dock(engines)));
        }
        (Some("dock-native"), [_, receptor, ligand, bounds, output]) => {
            dock_native(
                Path::new(receptor),
                Path::new(ligand),
                Path::new(bounds),
                Path::new(output),
            )?;
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("doctor"), [_, arguments @ ..]) => doctor::run(arguments)?,
        #[cfg(feature = "embedded-cnn")]
        (Some("batch"), [_, flag]) if flag == "-h" || flag == "--help" => batch::help(),
        #[cfg(feature = "embedded-cnn")]
        (Some("batch"), [_, arguments @ ..]) => batch::run(arguments)?,
        #[cfg(feature = "embedded-cnn")]
        (Some("dock"), [_, flag]) if flag == "-h" || flag == "--help" => dock_help(),
        #[cfg(feature = "embedded-cnn")]
        (Some("calibrate"), [_, flag]) if flag == "-h" || flag == "--help" => {
            println!("Usage: kite calibrate [--mode MODE] RECEPTOR.pdb LIGAND.sdf POCKET.txt|BOX.json NEW_OUTPUT_DIR");
            println!("Tests CPU and available CUDA with distinct 60, 80 and 100 percent CPU budgets. Uses all poses for validation.");
            println!("Prepared input flags match kite dock --help. Apply the saved settings with kite dock --calibration FILE.");
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("calibrate"), [_, arguments @ ..]) => {
            let (inputs, profile, prepared, parsed) = parse_dock_args(arguments)?;
            if parsed.calibration.is_some() || parsed.resources_explicit || parsed.device_explicit || parsed.poses_explicit {
                return Err("calibrate selects the trial settings and exports all poses. See kite calibrate --help.".into());
            }
            if profile == profile::Profile::ApexPlus {
                return Err("use kite dock for the Apex+ pilot".into());
            }
            calibration::run(inputs, profile, &prepared)?;
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("dock"), [_, arguments @ ..]) => {
            let (inputs, profile, prepared, parsed) = parse_dock_args(arguments)
                .map_err(|error| format!("{error}\n\nUsage: {DOCK_USAGE}\nExample: {DOCK_EXAMPLE}"))?;
            let mut options = parsed.options;
            if let Some(file) = parsed.calibration.filter(|_| !parsed.resources_explicit || !parsed.device_explicit) {
                let (resources, device) = calibration::load(Path::new(file), profile, &prepared)?;
                if !parsed.resources_explicit { options.percentage = resources; }
                if !parsed.device_explicit { options.device = device; }
            }
            dock::run(
                Path::new(inputs[0]),
                Path::new(inputs[1]),
                Path::new(inputs[2]),
                Path::new(inputs[3]),
                profile,
                options,
                prepared.ga_receptor.map(Path::new),
                prepared.vina_pdbqt.map(|[rec, lig]| [Path::new(rec), Path::new(lig)]),
                prepared.reference_ligands.map(|[gnina, ga]| [Path::new(gnina), Path::new(ga)]),
                parsed.kite2_bin.map(Path::new),
            )
            .map_err(|error| format!("{error}\nSee kite dock --help for input and output examples."))?;
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("gnina-original"), [_, arguments @ ..]) => {
            let (pdb, tail) = match arguments {
                [flag, value, tail @ ..] if flag.to_str() == Some("--cnn-receptor-pdb") => {
                    (Some(Path::new(value)), tail)
                }
                tail => (None, tail),
            };
            let [receptor_pdbqt, ligand, bounds, output] = tail else {
                return Err("usage: kite gnina-original [--cnn-receptor-pdb RECEPTOR.pdb] RECEPTOR.pdbqt LIGAND.sdf BOX.json NEW_OUTPUT_DIR".into());
            };
            gnina_original::run(
                Path::new(receptor_pdbqt),
                pdb,
                Path::new(ligand),
                Path::new(bounds),
                Path::new(output),
            )?;
        }
        #[cfg(feature = "embedded-cnn")]
        (Some(command @ ("score" | "score-reference")), [_, receptor, ligand, tail @ ..]) if tail.len() <= 1 => {
            let case_id = match tail.first() {
                Some(value) => value.to_str().ok_or("CASE_ID must be UTF-8")?,
                None => "input",
            };
            let receptor_text = raw::read_text(Path::new(receptor))?;
            // A prepared PDBQT is typed from its AutoDock types, as original GNINA does for the CNN.
            let receptor = if Path::new(receptor).extension().is_some_and(|e| e.eq_ignore_ascii_case("pdbqt")) {
                raw::receptor_atoms_pdbqt(&receptor_text)?
            } else {
                raw::receptor_atoms(&receptor_text)?
            };
            let scores = raw::score(&receptor, &raw::read_text(Path::new(ligand))?, case_id, command == "score-reference")?;
            print_json(&scores)?;
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("type-raw"), [_, receptor, ligand]) => {
            let receptor = raw::read_text(Path::new(receptor))?;
            let ligand = raw::read_text(Path::new(ligand))?;
            print_json(&raw::typing_report(&receptor, &ligand)?)?;
        }
        (Some("verify-scores"), [_, reference, candidate, tolerance]) => {
            let tolerance = tolerance
                .to_str()
                .and_then(|value| value.parse().ok())
                .ok_or("ABS_TOLERANCE must be a decimal number")?;
            let reference = parity::read(Path::new(reference))?;
            let candidate = parity::read(Path::new(candidate))?;
            let report = parity::compare(&reference, &candidate, tolerance)?;
            print_json(&report)?;
            return Ok(report.passed);
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("score-grid"), [_, case_id, first, remaining @ ..]) => {
            let case_id = case_id.to_str().ok_or("CASE_ID must be UTF-8")?;
            let paths: Vec<_> = std::iter::once(first)
                .chain(remaining)
                .map(std::path::PathBuf::from)
                .collect();
            let scores = cnn::score_files(case_id, &paths).map_err(|e| format!("{e:#}"))?;
            print_json(&scores)?;
        }
        #[cfg(feature = "embedded-cnn")]
        (Some("score-typed"), [_, path]) => {
            let scores = cnn::score_typed(Path::new(path)).map_err(|e| format!("{e:#}"))?;
            print_json(&scores)?;
        }
        _ => return Err("invalid command or arguments; see kite --help".into()),
    }
    Ok(true)
}

fn print_json(value: &impl serde::Serialize) -> Result<(), String> {
    serde_json::to_writer_pretty(io::stdout().lock(), value).map_err(|e| e.to_string())?;
    println!();
    Ok(())
}

fn require_new_output(output: &Path) -> Result<(), String> {
    if output.try_exists().map_err(|e| e.to_string())? {
        return Err(format!(
            "output directory already exists: {}",
            output.display()
        ));
    }
    Ok(())
}

fn write_output(
    output: &Path,
    write: impl FnOnce(&Path, &Path) -> Result<(), String>,
) -> Result<(), String> {
    fs::create_dir(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let poses = output.join("poses.sdf");
    let run = output.join("run.json");
    if let Err(error) = write(&poses, &run) {
        let _ = fs::remove_file(output.join("CITATIONS.txt"));
        for name in ["complex_top1.pdb", "results.txt", "results.csv", "pocket.json", "kite2_poses.sdf", "kite2_result.json"] {
            let _ = fs::remove_file(output.join(name));
        }
        let _ = fs::remove_file(&run);
        let _ = fs::remove_file(&poses);
        let _ = fs::remove_dir(output);
        return Err(error);
    }
    Ok(())
}

fn dock_native(receptor: &Path, ligand: &Path, bounds: &Path, output: &Path) -> Result<(), String> {
    require_new_output(output)?;
    // The legacy backend also accepts CUDA through an environment variable.
    // Fix the diagnostic to CPU so the reported backend is always truthful.
    env::set_var("KITE3_GRID_BACKEND", "cpu");

    let engine = KITE3Engine::new(None, None, None, true, true, false);
    let start = std::time::Instant::now();
    let (result, _, topology) = engine.dock_from_files(receptor, ligand, bounds, 12.0)?;
    if result.poses.is_empty() {
        return Err("native search produced no valid poses".into());
    }

    let record = serde_json::json!({
        "status": "complete",
        "operation": "dock-native",
        "engine": "core_branch_v1",
        "device": "cpu",
        "ranking": "kite3-physical",
        "pose_count": result.poses.len(),
        "ligand_torsions": result.num_rotatable_bonds,
        "elapsed_seconds": start.elapsed().as_secs_f64(),
    });
    write_output(output, |poses, run| {
        write_poses_to_sdf_with_affinity(
            poses,
            &topology,
            &result.poses,
            &result.energies,
            Some(&result.rerank_scores),
            Some(&result.pose_affinity_dg_kcal),
            Some(&result.pose_congeneric_dg_kcal),
        )?;
        let json = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
        fs::write(run, json).map_err(|e| e.to_string())
    })?;
    println!(
        "{} poses written to {}",
        result.poses.len(),
        output.display()
    );
    Ok(())
}

#[cfg(any(feature = "embedded-cnn", test))]
#[derive(Debug, Default)]
struct PreparedInputs<'a> {
    ga_receptor: Option<&'a std::ffi::OsStr>,
    vina_pdbqt: Option<[&'a std::ffi::OsStr; 2]>,
    reference_ligands: Option<[&'a std::ffi::OsStr; 2]>,
}

#[cfg(any(feature = "embedded-cnn", test))]
#[derive(Debug)]
struct DockOptions<'a> {
    options: resources::Options,
    resources_explicit: bool,
    device_explicit: bool,
    poses_explicit: bool,
    calibration: Option<&'a std::ffi::OsStr>,
    kite2_bin: Option<&'a std::ffi::OsStr>,
}

#[cfg(any(feature = "embedded-cnn", test))]
fn parse_dock_args(
    arguments: &[std::ffi::OsString],
) -> Result<([&std::ffi::OsStr; 4], profile::Profile, PreparedInputs<'_>, DockOptions<'_>), String> {
    use std::ffi::OsStr;

    let mut mode: Option<profile::Profile> = None;
    let mut output_poses = None;
    let mut resource_percentage = None;
    let mut device = None;
    let mut calibration = None;
    let mut kite2_bin = None;
    let mut prepared = PreparedInputs::default();
    let path_after = |index| {
        arguments.get(index).map(std::ffi::OsString::as_os_str)
            .filter(|value| !value.is_empty() && !value.as_encoded_bytes().starts_with(b"--"))
    };
    let mut positional: Vec<&OsStr> = Vec::with_capacity(4);
    let mut positional_only = false;
    let mut idx = 0;

    while idx < arguments.len() {
        let arg = arguments[idx].as_os_str();
        if !positional_only {
            if arg == "--" {
                positional_only = true;
                idx += 1;
                continue;
            }
            if arg == "--ga-receptor-pdbqt" {
                if prepared.ga_receptor.is_some() {
                    return Err("--ga-receptor-pdbqt specified more than once".into());
                }
                prepared.ga_receptor = Some(
                    path_after(idx + 1).ok_or("missing PDBQT path for --ga-receptor-pdbqt")?,
                );
                idx += 2;
                continue;
            }
            if arg == "--vina-pdbqt" {
                if prepared.vina_pdbqt.is_some() {
                    return Err("--vina-pdbqt specified more than once".into());
                }
                let receptor = path_after(idx + 1).ok_or("missing receptor path for --vina-pdbqt")?;
                let ligand = path_after(idx + 2).ok_or("missing ligand path for --vina-pdbqt")?;
                prepared.vina_pdbqt = Some([receptor, ligand]);
                idx += 3;
                continue;
            }
            if arg == "--reference-ligands" {
                if prepared.reference_ligands.is_some() {
                    return Err("--reference-ligands specified more than once".into());
                }
                let gnina = path_after(idx + 1).ok_or("missing GNINA SDF path for --reference-ligands")?;
                let ga = path_after(idx + 2).ok_or("missing KITE-GA SDF path for --reference-ligands")?;
                prepared.reference_ligands = Some([gnina, ga]);
                idx += 3;
                continue;
            }

            if let Some(flag) = ["--resources", "--device"].into_iter().find(|flag| {
                arg == OsStr::new(flag)
                    || arg.as_encoded_bytes().strip_prefix(flag.as_bytes())
                        .is_some_and(|suffix| suffix.starts_with(b"="))
            }) {
                let value = if arg == OsStr::new(flag) {
                    let value = path_after(idx + 1).ok_or_else(|| format!("missing value for {flag}"))?;
                    idx += 2;
                    value
                } else {
                    idx += 1;
                    let value = arg.to_str().ok_or_else(|| format!("invalid UTF-8 for {flag}"))?;
                    OsStr::new(&value[flag.len() + 1..])
                };
                match flag {
                    "--resources" if resource_percentage.is_none() => {
                        resource_percentage = Some(resources::parse_percentage(value)?);
                    }
                    "--device" if device.is_none() => device = Some(resources::Device::parse(value)?),
                    _ => return Err(format!("{flag} specified more than once")),
                }
                continue;
            }
            if arg == "--kite2" {
                if kite2_bin.is_some() {
                    return Err("--kite2 specified more than once".into());
                }
                kite2_bin = Some(path_after(idx + 1).ok_or("missing launcher path for --kite2")?);
                idx += 2;
                continue;
            }
            if arg == "--calibration" {
                if calibration.is_some() {
                    return Err("--calibration specified more than once".into());
                }
                calibration = Some(path_after(idx + 1).ok_or("missing file for --calibration")?);
                idx += 2;
                continue;
            }
            if arg == "--output-poses" || arg.as_encoded_bytes().starts_with(b"--output-poses=") {
                if output_poses.is_some() {
                    return Err("--output-poses specified more than once".into());
                }
                let value = if arg == "--output-poses" {
                    let value = path_after(idx + 1)
                        .ok_or("missing value for --output-poses; use a positive integer or all")?;
                    idx += 2;
                    value
                } else {
                    idx += 1;
                    let value = arg.to_str().ok_or("invalid UTF-8 for --output-poses")?;
                    OsStr::new(&value["--output-poses=".len()..])
                };
                output_poses = Some(profile::OutputPoses::parse(value)?);
                continue;
            }
            if arg == "--mode" {
                if mode.is_some() {
                    return Err("--mode specified more than once".into());
                }
                let value = arguments
                    .get(idx + 1)
                    .ok_or("missing value for --mode; use hop, cruise, soar, or apex")?;
                mode = Some(profile::Profile::parse(value)?);
                idx += 2;
                continue;
            }
            if let Some(s) = arg.to_str() {
                if let Some(val) = s.strip_prefix("--mode=") {
                    if mode.is_some() {
                        return Err("--mode specified more than once".into());
                    }
                    mode = Some(profile::Profile::parse(OsStr::new(val))?);
                    idx += 1;
                    continue;
                }
                if s.starts_with('-') && s.len() > 1 {
                    return Err(format!(
                        "unknown dock option {:?}; see kite --help",
                        arg
                    ));
                }
            } else if arg.as_encoded_bytes().starts_with(b"--mode=") {
                return Err(format!(
                    "unknown mode {:?}; use hop, cruise, soar, or apex",
                    arg
                ));
            }
        }
        positional.push(arg);
        idx += 1;
    }

    let inputs: [&OsStr; 4] = positional
        .try_into()
        .map_err(|_| "see kite --help for dock arguments".to_string())?;
    let profile = mode.unwrap_or_default();
    if profile != profile::Profile::ApexPlus && kite2_bin.is_some() {
        return Err("--kite2 requires --mode apex+".into());
    }
    if prepared.reference_ligands.is_some()
        && (prepared.vina_pdbqt.is_none() || prepared.ga_receptor.is_none())
    {
        return Err("--reference-ligands requires --vina-pdbqt and --ga-receptor-pdbqt".into());
    }
    let defaults = resources::Options::default();
    let options = resources::Options {
        output_poses: output_poses.unwrap_or(defaults.output_poses),
        percentage: resource_percentage.unwrap_or(defaults.percentage),
        device: device.unwrap_or(defaults.device),
    };
    Ok((inputs, profile, prepared, DockOptions {
        options, resources_explicit: resource_percentage.is_some(),
        device_explicit: device.is_some(), poses_explicit: output_poses.is_some(), calibration, kite2_bin,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use profile::Profile;
    use std::ffi::OsString;

    fn os_vec(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn dock_args_support_legacy_and_explicit_modes() {
        let args = os_vec(&["rec.pdb", "lig.sdf", "box.json", "out"]);
        let (inputs, prof, archive, options) = parse_dock_args(&args).unwrap();
        assert_eq!(options.options.output_poses, profile::OutputPoses::Top(10));
        assert_eq!(options.options.percentage, 80);
        assert_eq!(options.options.device, resources::Device::Cuda);
        assert_eq!(prof, Profile::Cruise);
        assert!(archive.ga_receptor.is_none());
        assert_eq!(inputs[0], "rec.pdb");
        assert_eq!(inputs[3], "out");

        let args = os_vec(&["--mode", "hop", "rec.pdb", "lig.sdf", "box.json", "out"]);
        let (_, prof, _, _) = parse_dock_args(&args).unwrap();
        assert_eq!(prof, Profile::Hop);

        let args = os_vec(&["--mode=soar", "rec.pdb", "lig.sdf", "box.json", "out"]);
        let (_, prof, _, _) = parse_dock_args(&args).unwrap();
        assert_eq!(prof, Profile::Soar);

        let args = os_vec(&["rec.pdb", "lig.sdf", "box.json", "out", "--mode", "apex"]);
        let (_, prof, _, _) = parse_dock_args(&args).unwrap();
        assert_eq!(prof, Profile::Apex);
    }

    #[test]
    fn dock_archive_receptor_works_with_every_mode() {
        let args = os_vec(&["--mode", "apex", "--ga-receptor-pdbqt", "archive.pdbqt", "rec.pdb", "lig.sdf", "box.json", "out"]);
        let (_, _, path, _) = parse_dock_args(&args).unwrap();
        assert_eq!(path.ga_receptor.unwrap(), "archive.pdbqt");

        let cruise = os_vec(&["--ga-receptor-pdbqt", "archive.pdbqt", "rec.pdb", "lig.sdf", "box.json", "out"]);
        let (_, profile, prepared, _) = parse_dock_args(&cruise).unwrap();
        assert_eq!(profile, Profile::Cruise);
        assert_eq!(prepared.ga_receptor.unwrap(), "archive.pdbqt");

        let missing = os_vec(&["--mode", "apex", "--ga-receptor-pdbqt", "--"]);
        assert!(parse_dock_args(&missing).unwrap_err().contains("missing PDBQT path"));
    }

    #[test]
    fn dock_args_reject_invalid_or_malformed_mode_flags() {
        // 4 tokens starting with --mode must fail with mode/argument error rather than opening "--mode" as a file.
        let err = parse_dock_args(&os_vec(&["--mode", "bad", "rec.pdb", "lig.sdf"])).unwrap_err();
        assert!(err.contains("unknown mode"));

        let err = parse_dock_args(&os_vec(&[
            "--mode", "bad", "rec.pdb", "lig.sdf", "box.json", "out",
        ]))
        .unwrap_err();
        assert!(err.contains("unknown mode"));

        let err = parse_dock_args(&os_vec(&[
            "--mode=bad", "rec.pdb", "lig.sdf", "box.json", "out",
        ]))
        .unwrap_err();
        assert!(err.contains("unknown mode"));

        let err = parse_dock_args(&os_vec(&["--mode"])).unwrap_err();
        assert!(err.contains("missing value for --mode"));

        let err = parse_dock_args(&os_vec(&[
            "--mode", "hop", "--mode", "apex", "rec.pdb", "lig.sdf", "box.json", "out",
        ]))
        .unwrap_err();
        assert!(err.contains("more than once"));

        let err = parse_dock_args(&os_vec(&["--unknown", "rec.pdb", "lig.sdf", "box.json"])).unwrap_err();
        assert!(err.contains("unknown dock option"));
    }
}
