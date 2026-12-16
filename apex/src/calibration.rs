//! Explicit, per-host latency calibration for the existing docking command.
use crate::{profile::Profile, resources::{self, Device}, PreparedInputs};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeSet, env, ffi::OsStr, fs, path::Path, process::Command};

const SCHEMA: u32 = 1;
const BUDGETS: [usize; 3] = [80, 60, 100];

#[derive(Serialize, Deserialize, PartialEq, Eq)]
struct Hardware {
    os: String,
    arch: String,
    cpu: String,
    cpu_workers: [usize; 3],
    gpu: Option<String>,
    visible_devices: Option<String>,
    ort_library: Option<String>,
    ga_thread_limit: Option<String>,
}

impl Hardware {
    fn current() -> Self {
        let cpu = cpu_model();
        let windows_root = env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        let windows_smi = Path::new(&windows_root).join("System32/nvidia-smi.exe");
        let wsl_smi = Path::new("/usr/lib/wsl/lib/nvidia-smi");
        let program = if cfg!(windows) && windows_smi.is_file() {
            windows_smi.as_os_str()
        } else if wsl_smi.is_file() {
            wsl_smi.as_os_str()
        } else {
            OsStr::new("nvidia-smi")
        };
        let gpu = Command::new(program).args([
            "--query-gpu=name,uuid,driver_version", "--format=csv,noheader",
        ]).output().ok().filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|text| text.trim().to_owned()).filter(|text| !text.is_empty());
        Self {
            os: env::consts::OS.into(), arch: env::consts::ARCH.into(), cpu,
            cpu_workers: BUDGETS.map(resources::cpu_workers), gpu,
            visible_devices: env::var("CUDA_VISIBLE_DEVICES").ok(),
            ort_library: env::var("ORT_DYLIB_PATH").ok(),
            ga_thread_limit: env::var("APEX_GA_THREADS").ok(),
        }
    }
}

fn cpu_model() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;

        // CPUID is available on x86-64. Check the supported range before
        // reading the three extended leaves containing the brand string.
        const BRAND_START: u32 = 0x8000_0002;
        const BRAND_END: u32 = 0x8000_0004;
        if __cpuid(0x8000_0000).eax >= BRAND_END {
            let mut brand = Vec::with_capacity(48);
            for leaf in BRAND_START..=BRAND_END {
                let registers = __cpuid(leaf);
                for word in [registers.eax, registers.ebx, registers.ecx, registers.edx] {
                    brand.extend(word.to_le_bytes());
                }
            }
            return String::from_utf8_lossy(&brand).trim_matches(char::from(0)).trim().to_owned();
        }
    }

    env::var("PROCESSOR_IDENTIFIER").ok().or_else(|| {
        fs::read_to_string("/proc/cpuinfo").ok()?.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            (name.trim() == "model name").then(|| value.trim().to_owned())
        })
    }).unwrap_or_default()
}

fn layout(prepared: &PreparedInputs<'_>) -> [bool; 3] {
    [prepared.ga_receptor.is_some(), prepared.vina_pdbqt.is_some(), prepared.reference_ligands.is_some()]
}

#[derive(Clone, Serialize, Deserialize)]
struct Choice {
    resources: usize,
    device: String,
    seconds: f64,
}

#[derive(Serialize, Deserialize)]
struct Trial {
    id: String,
    resources: usize,
    device: String,
    eligible: bool,
    seconds: Option<f64>,
    reason: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct Calibration {
    schema: u32,
    version: String,
    mode: String,
    prepared_inputs: [bool; 3],
    hardware: Hardware,
    recommendation: Choice,
    trials: Vec<Trial>,
}

pub(crate) fn load(
    path: &Path, profile: Profile, prepared: &PreparedInputs<'_>,
) -> Result<(usize, Device), String> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let saved: Calibration = serde_json::from_slice(&data)
        .map_err(|e| format!("invalid calibration {}: {e}", path.display()))?;
    if saved.schema != SCHEMA || saved.version != env!("CARGO_PKG_VERSION") {
        return Err("calibration version mismatch. Run kite calibrate with this binary.".into());
    }
    if saved.mode != profile.name() || saved.prepared_inputs != layout(prepared) {
        return Err("calibration mode or input preparation differs. Run kite calibrate with this mode and input setup.".into());
    }
    if saved.hardware != Hardware::current() {
        return Err("calibration hardware or allocation differs. Run kite calibrate on this system and allocation.".into());
    }
    let pick = saved.recommendation;
    let device = Device::parse(OsStr::new(&pick.device))?;
    if !BUDGETS.contains(&pick.resources) || device == Device::Auto || !pick.seconds.is_finite()
        || pick.seconds <= 0.0 || !saved.trials.iter().any(|t|
            t.eligible && t.resources == pick.resources && t.device == pick.device
                && t.seconds == Some(pick.seconds))
    {
        return Err("calibration has no matching validated recommendation".into());
    }
    Ok((pick.resources, device))
}

struct ResultPool {
    meta: Value,
    geometry: Vec<String>,
}

impl ResultPool {
    fn read(path: &Path, device: Device) -> Result<Self, String> {
        let record = crate::raw::read_text(&path.join("run.json"))?;
        let meta: Value = serde_json::from_str(&record).map_err(|e| e.to_string())?;
        let sdf = crate::raw::read_text(&path.join("poses.sdf"))?;
        let geometry: Vec<String> = sdf.split_terminator("$$$$\n").map(|record| {
            record.split_once("\nM  END").map(|(atoms, _)| atoms.to_owned())
                .ok_or("missing molfile geometry in calibration output")
        }).collect::<Result<_, _>>()?;
        let count = geometry.len() as u64;
        if meta["status"] != "complete" || meta["cnn_device"] != device.name()
            || count == 0 || meta["scored_pose_count"].as_u64() != Some(count)
            || meta["exported_pose_count"].as_u64() != Some(count)
            || meta["ranked_poses"].as_array().map(Vec::len) != Some(geometry.len())
        {
            return Err("incomplete calibration pool or unexpected CNN device".into());
        }
        Ok(Self { meta, geometry })
    }

    fn check(&self, candidate: &Self, device: Device) -> Result<(), String> {
        for key in ["seed", "engines_executed", "pool_sources", "top1_native_rank"] {
            if self.meta[key] != candidate.meta[key] {
                return Err(format!("reference {key} differs"));
            }
        }
        if self.geometry != candidate.geometry {
            return Err("ranked ligand coordinates or order differ".into());
        }
        let expected = self.meta["ranked_poses"].as_array().expect("validated pose count");
        let actual = candidate.meta["ranked_poses"].as_array().expect("validated pose count");
        if device == Device::Cpu {
            return if expected == actual { Ok(()) } else { Err("CPU pose scores or ranking differ".into()) };
        }
        for (a, b) in expected.iter().zip(actual) {
            if a["pool_index"] != b["pool_index"] {
                return Err("CUDA pose ranking differs".into());
            }
            for (key, tolerance) in [("model_scores", 1e-4), ("model_affinities_pk", 1e-3)] {
                let left = a[key].as_object().ok_or("missing CPU model scores")?;
                let right = b[key].as_object().ok_or("missing CUDA model scores")?;
                if left.len() != 3 || right.len() != 3 || !left.iter().all(|(name, value)| {
                    value.as_f64().zip(right.get(name).and_then(Value::as_f64))
                        .is_some_and(|(x, y)| (x - y).abs() <= tolerance)
                }) {
                    return Err(format!("CUDA {key} exceeds the numerical tolerance"));
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn run(
    inputs: [&OsStr; 4], profile: Profile, prepared: &PreparedInputs<'_>,
) -> Result<(), String> {
    let output = Path::new(inputs[3]);
    crate::require_new_output(output)?;
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::create_dir(output).map_err(|e| format!("{}: {e}", output.display()))?;
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let hardware = Hardware::current();
    let mut baseline: Option<ResultPool> = None;
    let mut fastest: Option<Choice> = None;
    let mut trials = Vec::new();
    for device in [Device::Cpu, Device::Cuda] {
        let mut worker_counts = BTreeSet::new();
        for (percentage, workers) in BUDGETS.into_iter().zip(hardware.cpu_workers) {
            if !worker_counts.insert(workers) { continue; }
            let id = format!("{}-{percentage}", device.name());
            let dir = output.join(&id);
            println!("Calibration {id} ({workers} CPU workers)");
            let mut cmd = Command::new(&exe);
            cmd.args(["dock", "--mode", profile.name(), "--output-poses", "all", "--device", device.name(), "--resources"])
                .arg(percentage.to_string());
            if let Some([receptor, ligand]) = prepared.vina_pdbqt {
                cmd.arg("--vina-pdbqt").args([receptor, ligand]);
            }
            if let Some(receptor) = prepared.ga_receptor {
                cmd.arg("--ga-receptor-pdbqt").arg(receptor);
            }
            if let Some([gnina, ga]) = prepared.reference_ligands {
                cmd.arg("--reference-ligands").args([gnina, ga]);
            }
            let child = cmd.arg("--").args(&inputs[..3]).arg(&dir)
                .env_remove("KITE3_APEX_DUMP_DIR").env_remove("KITE3_BENCH_POOL_ONLY")
                .output().map_err(|e| format!("{id}: {e}"))?;
            fs::write(output.join(format!("{id}.stdout.txt")), child.stdout).map_err(|e| e.to_string())?;
            fs::write(output.join(format!("{id}.stderr.txt")), &child.stderr).map_err(|e| e.to_string())?;
            let log = String::from_utf8_lossy(&child.stderr);
            let unavailable = !child.status.success() && log.contains("CUDA initialization failed");
            let mut trial = Trial {
                id, resources: percentage, device: device.name().into(), eligible: false,
                seconds: None, reason: None,
            };
            let measured = if child.status.success() {
                ResultPool::read(&dir, device)
            } else {
                let reason = log.lines().find(|line| line.starts_with("KITE3:"))
                    .map(str::to_owned).unwrap_or_else(|| format!("dock exited with {}", child.status));
                Err(reason)
            };
            let accepted = measured.and_then(|result| {
                let seconds = result.meta["elapsed_seconds"].as_f64()
                    .filter(|s| s.is_finite() && *s > 0.0).ok_or("invalid docking duration")?;
                trial.seconds = Some(seconds);
                if let Some(reference) = &baseline { reference.check(&result, device)?; }
                else { baseline = Some(result); }
                Ok(seconds)
            });
            match accepted {
                Ok(seconds) => {
                    trial.eligible = true;
                    if fastest.as_ref().is_none_or(|best| seconds < best.seconds) {
                        fastest = Some(Choice { resources: percentage, device: device.name().into(), seconds });
                    }
                }
                Err(reason) => {
                    if baseline.is_none() {
                        return Err(format!("CPU reference failed: {reason}. See {}", output.display()));
                    }
                    trial.reason = Some(reason);
                }
            }
            trials.push(trial);
            if unavailable { break; }
        }
    }
    let recommendation = fastest.ok_or("no validated calibration run")?;
    let saved = Calibration {
        schema: SCHEMA, version: env!("CARGO_PKG_VERSION").into(), mode: profile.name().into(),
        prepared_inputs: layout(prepared), hardware, recommendation, trials,
    };
    let report = serde_json::to_vec_pretty(&saved).map_err(|e| e.to_string())?;
    let path = output.join("calibration.json");
    fs::write(&path, report).map_err(|e| e.to_string())?;
    println!("Recommended --resources {} --device {} ({:.2} s)",
             saved.recommendation.resources, saved.recommendation.device, saved.recommendation.seconds);
    println!("Apply with kite dock --calibration \"{}\" and the same mode.", path.display());
    Ok(())
}
