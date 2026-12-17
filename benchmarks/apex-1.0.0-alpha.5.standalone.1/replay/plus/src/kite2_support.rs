use serde_json::Value;
use std::{
    env, fs, io,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) struct Output {
    pub sdf: String,
    pub result_json: String,
    pub binary_sha256: String,
    pub pose_count: usize,
    pub config_sha: String,
}

pub(crate) fn executable(explicit: Option<&Path>, pocket: &Path) -> Result<PathBuf, String> {
    if !pocket.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("txt")) {
        return Err("Apex+ requires config.txt as the pocket input".into());
    }
    let path = explicit.map(Path::to_path_buf)
        .or_else(|| env::var_os("KITE2_BIN").map(PathBuf::from))
        .ok_or("Apex+ requires --kite2 PATH or KITE2_BIN pointing to the KITE2 Linux launcher")?;
    let path = fs::canonicalize(&path).map_err(|err| format!("KITE2 {}: {err}", path.display()))?;
    if !path.is_file() {
        return Err(format!("KITE2 launcher is not a file: {}", path.display()));
    }
    Ok(path)
}

pub(crate) fn run(exe: &Path, receptor: &Path, ligand: &Path, pocket: &str, seed: u32) -> Result<Output, String> {
    let scratch = Scratch::new()?;
    let out = scratch.0.join("poses");
    let config = scratch.0.join("config.txt");
    fs::write(&config, pocket).map_err(|err| format!("KITE2 config.txt: {err}"))?;
    let binary_sha256 = kite3_search::native_s03_parity_and_validator::sha256_file_hex(exe)
        .map_err(|err| format!("could not hash KITE2 launcher: {err}"))?;
    let process = Command::new(exe).arg("apex-support")
        .arg("--receptor").arg(receptor).arg("--ligand").arg(ligand).arg("--box").arg(&config)
        .arg("--seed").arg(seed.to_string()).arg("--out").arg(&out)
        .output().map_err(|err| format!("could not launch KITE2 {}: {err}", exe.display()))?;
    let result = fs::read_to_string(out.join("result.json"));
    if !process.status.success() {
        let detail = result.ok().and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|v| v["error"].as_str().map(str::to_owned))
            .unwrap_or_else(|| String::from_utf8_lossy(&process.stderr).trim().to_owned());
        return Err(format!("KITE2 apex-support failed ({}): {detail}", process.status));
    }
    let result_json = result.map_err(|err| format!("KITE2 result.json: {err}"))?;
    let info: Value = serde_json::from_str(&result_json).map_err(|err| format!("KITE2 result.json: {err}"))?;
    if info["status"] != "ok" || info["operation"] != "apex-support" || info["scoring"] != "disabled"
        || info["seed"].as_u64() != Some(u64::from(seed))
    {
        return Err("expected a successful unscored KITE2 apex-support result at the same seed".into());
    }
    let pose_count = info["exported_pose_count"].as_u64()
        .and_then(|n| usize::try_from(n).ok()).filter(|&n| n > 0)
        .ok_or("KITE2 did not return a positive pose count")?;
    let config_sha = info["config_sha"].as_str().ok_or("KITE2 config digest missing")?.to_owned();
    let sdf = fs::read_to_string(out.join("poses.sdf")).map_err(|err| format!("KITE2 poses.sdf: {err}"))?;
    if !sdf.ends_with("$$$$\n") || sdf.split_terminator("$$$$\n").count() != pose_count {
        return Err("KITE2 SDF does not match the reported pose count".into());
    }
    Ok(Output { sdf, result_json, binary_sha256, pose_count, config_sha })
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Self, String> {
        let root = env::temp_dir();
        let pid = std::process::id();
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        for attempt in 0..16 {
            let path = root.join(format!("kite-apex-kite2-{pid}-{stamp}-{attempt}"));
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(format!("{}: {err}", path.display())),
            }
        }
        Err(format!("could not create a KITE2 work directory under {}", root.display()))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

