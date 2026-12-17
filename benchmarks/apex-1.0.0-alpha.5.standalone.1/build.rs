use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

fn collect_notices(dir: &Path, include: fn(&Path) -> bool, paths: &mut Vec<PathBuf>) -> io::Result<()> {
    println!("cargo:rerun-if-changed={}", dir.display());
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            collect_notices(&path, include, paths)?;
        } else if kind.is_file() && include(&path) {
            paths.push(path);
        }
    }
    Ok(())
}

fn is_vendor_notice(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            let upper = name.to_ascii_uppercase();
            ["LICENSE", "COPYING", "NOTICE"].iter().any(|prefix| upper.starts_with(prefix))
        })
}

fn main() -> io::Result<()> {
    let mut paths = ["LICENSE", "NOTICE", "LICENSING.md", "PROVENANCE.md", "RELINKING.md"]
        .map(PathBuf::from)
        .to_vec();
    let mut dependencies = Vec::new();
    collect_notices(Path::new("third-party-licenses"), |_| true, &mut dependencies)?;
    collect_notices(Path::new("vendor"), is_vendor_notice, &mut dependencies)?;
    dependencies.sort();
    paths.extend(dependencies);

    let mut bundle = String::new();
    for path in paths {
        println!("cargo:rerun-if-changed={}", path.display());
        let heading = path.to_string_lossy().replace('\\', "/");
        let contents = fs::read_to_string(&path)
            .map_err(|error| io::Error::new(error.kind(), format!("{heading}: {error}")))?;
        bundle.push_str(&format!("===== {heading} =====\n"));
        bundle.push_str(&contents);
        if !contents.ends_with('\n') {
            bundle.push('\n');
        }
        bundle.push('\n');
    }

    let out = env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR for build scripts");
    fs::write(PathBuf::from(out).join("license-bundle.txt"), bundle)
}
