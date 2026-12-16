"""R0 öz sınaması (DESIGN_D 3): imaj ya da WSL çalışma zamanında.

1) iki ortamın `sys.version` dizesi `package/envs/inventory.json` ile aynı; 2) ortam dondurmaları kilit dosyalarıyla
(konteynerde birebir, `--subset` ile kapsama); 3) varlık, blob, vendor ve ALGO_FREEZE manifestleri; 4) pytest:
`package/tests_in_image.txt` modülleri ve `tests/test_package_*.py`. Rapor `--out` klasörüne `selftest.json`."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from . import manifest, runinfo
from .runtime import Runtime


def _sysver(python):
    return subprocess.run([str(python), "-c", "import sys; print(sys.version)"], capture_output=True, text=True, timeout=60).stdout.strip()


def kite_core_lines():
    """package/envs/kite_core.lock'taki tekerlek adından dondurma satırı (ör. kite-core==0.1.0); kilit yoksa boş."""
    p = Path(runinfo.LOCKS) / "kite_core.lock"
    if not p.exists():
        return []
    out = []
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip() and not l.startswith("#"):
            name, ver = l.split()[0].split("-")[:2]
            out.append(runinfo._norm(f"{name}=={ver}"))
    return out


def env_checks(rt, subset=False):
    inv = json.loads((Path(runinfo.LOCKS) / "inventory.json").read_text(encoding="utf-8"))
    out = {}
    for name, py, lock in (("kite", rt.kite_python, "kite.lock"), ("prep", rt.prep_python, "prep.lock")):
        lock_lines = {runinfo._norm(l) for l in (Path(runinfo.LOCKS) / lock).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
        fr = set(runinfo.env_freeze(py) or [])
        if name == "kite":                    # Plan 8 Görev 8: imajdaki kite_core tekerleği kendi kilidinde (kite_core.lock)
            fr -= set(kite_core_lines())
        ok = lock_lines <= fr if subset else lock_lines == fr
        out[name] = dict(sys_version_ok=_sysver(py) == inv["envs"][name]["sys"]["version"], freeze_ok=ok,
                         missing=sorted(lock_lines - fr), extra=sorted(fr - lock_lines)[:20])
    return out


def manifest_checks(rt):
    m = manifest.load(rt.assets_dir / "MANIFEST.json")["files"]
    vendor = manifest.load(rt.lipdock_root / "MANIFEST.json")["files"]
    algo = manifest.load(rt.code_root / "package/ALGO_FREEZE.json")["files"]
    return dict(assets=manifest.verify([e for e in m if e["store"] == "assets"], rt.assets_dir),
                blobs=manifest.verify([e for e in m if e["store"] == "blobs"], rt.blobs_dir),
                vendor=manifest.verify(vendor, rt.lipdock_root), algo=manifest.verify(algo, rt.code_root))


def test_files(code_root, have_data=True):
    """(dosyalar, kapsam). Yerel veri (data/prepared_pb1) bağlı değilse yalnız paket testleri: KITE takımının veri
    isteyen testleri atlanmaz, hata verir (ör. TRUBA'da veri bağlanmadan öz sınama)."""
    code_root = Path(code_root)
    pkg = sorted(p.name for p in (code_root / "tests").glob("test_package_*.py"))
    if not have_data:
        return [f"tests/{n}" for n in pkg], "package_only (data/prepared_pb1 bağlı değil)"
    listed = [l.strip() for l in (code_root / "package/tests_in_image.txt").read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    return [f"tests/{n}" for n in sorted(set(listed) | set(pkg))], "full"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out")
    ap.add_argument("--subset", action="store_true", help="ortam dondurması kilidi kapsasın yeter (WSL)")
    ap.add_argument("--no-pytest", action="store_true")
    ns = ap.parse_args(argv)
    rt = Runtime.load()
    rep = dict(runtime=str(rt.source), envs=env_checks(rt, ns.subset), manifests=manifest_checks(rt))
    ok = all(v["sys_version_ok"] and v["freeze_ok"] for v in rep["envs"].values()) and not any(rep["manifests"].values())
    if not ns.no_pytest:
        with tempfile.TemporaryDirectory(prefix="kj_selftest_") as tmp:
            from .workspace import make_home
            home = str(make_home(Path(tmp) / "home", rt))                      # vina, mmseqs, CCD, ortam bağlantıları
            env = dict(os.environ, HOME=home, KITE_LIPDOCK_ROOT=str(rt.lipdock_root),
                       PYTHONPATH=f"{rt.code_root}/src:{rt.code_root}/tools:{rt.code_root}/package")
            files, scope = test_files(rt.code_root, have_data=(rt.code_root / "data/prepared_pb1/cases").is_dir())
            p = subprocess.run([str(rt.kite_python), "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", *files], cwd=rt.code_root, env=env,
                               capture_output=True, text=True)
            full = p.stdout + p.stderr
            if ns.out:
                Path(ns.out).mkdir(parents=True, exist_ok=True)
                (Path(ns.out) / "pytest.log").write_text(full, encoding="utf-8")
            tail = full.strip().splitlines()[-60:]
            rep["pytest"] = dict(rc=p.returncode, scope=scope, n_files=len(files), summary=tail[-1] if tail else "", tail=tail)
            ok = ok and p.returncode == 0
    rep["passed"] = bool(ok)
    text = json.dumps(rep, indent=1, ensure_ascii=False)
    if ns.out:
        Path(ns.out).mkdir(parents=True, exist_ok=True)
        (Path(ns.out) / "selftest.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
