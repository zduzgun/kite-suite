"""Plan 6 Görev 8: imaj derleme bağlamı (DESIGN_D 1 ve 4).

Bağlam düzeni: repo/ (kod: CODE_PATHS, package/{kite_judge,envs,assets,vendor,ALGO_FREEZE.json,tests_in_image.txt,lisanslar,README},
seçili testler ve yardımcıları), blobs/ (vina, mmseqs, ccd_cache.tar; SHA denetimli), python/ (WSL ortamlarının uv yönetimli
CPython 3.13.15 kurulumu, stdlib testleri hariç), Dockerfile, kite-judge.def, runtime.container.json, bin/. PoseBusters ya da
PDBbind kaynaklı hiçbir yapı girmez. Bütün dosyaların SHA256'sı build_manifest.json."""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "package"))
from kite_judge import manifest  # noqa: E402
from kite_judge.errors import PackageError  # noqa: E402
from kite_judge.runtime import Runtime  # noqa: E402
from kite_judge.workspace import CODE_PATHS  # noqa: E402

PY_SRC = Path.home() / "lipdock_wsl/python/cpython-3.13.15-linux-x86_64-gnu"
PACKAGE_FILES = ("package/envs", "package/tools", "package/assets", "package/vendor", "package/ALGO_FREEZE.json",
                 "package/tests_in_image.txt", "package/LICENSE", "package/NOTICE", "package/THIRD_PARTY_LICENSES",
                 "package/README.md", "package/README.tr.md", "package/runtime.wsl.json", "package/rust_image.txt",
                 "rust/kite_core/Cargo.toml", "rust/kite_core/Cargo.lock", "rust/kite_core/pyproject.toml", "rust/kite_core/src")
WHEELS = Path.home() / "kite_wsl/package/wheels"
TOP = ("Dockerfile", "kite-judge.def", "runtime.container.json", "bin")
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbi", "*.nbc")


def _copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=_IGNORE, symlinks=True)
    else:
        shutil.copyfile(src, dst)
        shutil.copymode(src, dst)


def test_files():
    listed = [l.strip() for l in (ROOT / "package/tests_in_image.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    helpers = [p.name for p in (ROOT / "tests").glob("*.py") if not p.name.startswith("test_")]
    pkg = [p.name for p in (ROOT / "tests").glob("test_package_*.py")]
    return sorted(set(listed) | set(helpers) | set(pkg))


def build(out, rt, py_src=PY_SRC):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    repo = out / "repo"
    for rel in CODE_PATHS + PACKAGE_FILES + (("package/base_image.txt",) if (ROOT / "package/base_image.txt").exists() else ()):
        _copy(ROOT / rel, repo / rel)
    for name in test_files():
        _copy(ROOT / "tests" / name, repo / "tests" / name)
    if (ROOT / "tests/data").exists():
        _copy(ROOT / "tests/data", repo / "tests/data")
    m = manifest.load(repo / "package/assets/MANIFEST.json")["files"]
    for e in m:
        if e["store"] == "blobs":
            _copy(rt.blobs_dir / e["path"], out / "blobs" / e["path"])
    checks = dict(assets=manifest.verify([e for e in m if e["store"] == "assets"], repo / "package/assets"),
                  blobs=manifest.verify([e for e in m if e["store"] == "blobs"], out / "blobs"),
                  vendor=manifest.verify(manifest.load(repo / "package/vendor/lipdock_prep/MANIFEST.json")["files"], repo / "package/vendor/lipdock_prep"),
                  algo=manifest.verify(manifest.load(repo / "package/ALGO_FREEZE.json")["files"], repo))
    if any(checks.values()):
        raise PackageError("E_ASSET", f"manifest uyuşmazlığı: {checks}")
    for l in (ROOT / "package/envs/kite_core.lock").read_text(encoding="utf-8").splitlines():
        if l.strip() and not l.startswith("#"):
            name, sha = l.split()
            _copy(WHEELS / name, out / "wheels" / name)
            if manifest.sha256_file(out / "wheels" / name) != sha:
                raise PackageError("E_ASSET", f"kite_core tekerleği SHA256 kilitle uyuşmuyor: {name}")
    shutil.copytree(py_src, out / "python", symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "test", "idle_test"))
    for name in TOP:
        _copy(ROOT / "package" / name, out / name)
    entries = [dict(path=p.relative_to(out).as_posix(), sha256=manifest.sha256_file(p)) for p in sorted(out.rglob("*"))
               if p.is_file() and not p.is_symlink()]
    return manifest.write(out / "build_manifest.json", entries, note="Plan 6 Görev 8 derleme bağlamı", python_source=str(py_src))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ns = ap.parse_args(argv)
    doc = build(Path(ns.out).expanduser(), Runtime.load(ROOT / "package/runtime.wsl.json"))
    print(len(doc["files"]), "dosya")


if __name__ == "__main__":
    main()
