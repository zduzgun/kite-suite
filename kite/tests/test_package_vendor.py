"""Plan 6 Görev 2: LIPDock hazırlık zinciri vendor edilir (bayt düzeyinde) ve dondurulmuş hazırlığı aynen üretir."""
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

import kite_judge_prep as KP
from kite_judge import manifest
from kitedock import evalkit

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "package/vendor/lipdock_prep"
PB_ZIP = ROOT / "data/posebusters_v1/source/posebusters_paper_data.zip"
PREP_FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "reference_ligand.sdf")


def _vendor_manifest():
    return manifest.load(VENDOR / "MANIFEST.json")


def test_vendor_manifest_verifies():
    m = _vendor_manifest()
    assert m["files"]
    assert manifest.verify(m["files"], VENDOR) == []


def test_vendor_has_lipdock_modules():
    paths = {e["path"] for e in _vendor_manifest()["files"]}
    assert set(KP.LIPDOCK_MODULES) <= paths


@pytest.mark.skipif(not KP.LIPDOCK_ROOT.exists(), reason="LIPDOCK_ROOT yok (kaynakla karşılaştırma yalnız WSL'de)")
def test_vendor_matches_source():
    assert manifest.verify(_vendor_manifest()["files"], KP.LIPDOCK_ROOT) == []


def run_prep_child(src, ident, folder, ccd_cache, lipdock_root=VENDOR, python=KP.LIPDOCK_PY):
    env = dict(os.environ, KITE_LIPDOCK_ROOT=str(lipdock_root), PYTHONPATH=f"{ROOT}/src:{ROOT}/tools:{ROOT}/package")
    p = subprocess.run([str(python), "-m", "kite_judge.prep_child", "--src", str(src), "--id", ident, "--folder", str(folder),
                        "--ccd-cache", str(ccd_cache)], capture_output=True, text=True, env=env, cwd=ROOT, timeout=KP.CASE_TIMEOUT_S)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads((Path(folder) / "result.json").read_text(encoding="utf-8"))


def extract_pb(ident, dest):
    d = Path(dest) / ident
    d.mkdir(parents=True)
    with zipfile.ZipFile(PB_ZIP) as z:
        for suf in ("protein.pdb", "ligand.sdf"):
            (d / f"{ident}_{suf}").write_bytes(z.read(f"posebusters_benchmark_set/{ident}/{ident}_{suf}"))
    return d


@pytest.mark.slow
@pytest.mark.skipif(not KP.LIPDOCK_PY.exists() or not KP.CCD_SEED.exists(), reason="hazırlık ortamı ya da PB1 CCD önbelleği yok")
def test_vendor_prep_equivalence(tmp_path):
    files = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))["files"]
    ccd = tmp_path / "ccd_cache"
    shutil.copytree(KP.CCD_SEED, ccd)
    for ident in sorted(evalkit.load_ids("tune"))[:2]:
        src = extract_pb(ident, tmp_path / "src")
        res = run_prep_child(src, ident, tmp_path / "out" / ident, ccd)
        assert res["status"].startswith("prepared_"), res.get("reason")
        for name in PREP_FILES:
            assert manifest.sha256_file(tmp_path / "out" / ident / name) == files[f"data/prepared_pb1/cases/{ident}/{name}"], (ident, name)
        ref = json.loads((evalkit.CASES / ident / "result.json").read_text(encoding="utf-8"))
        assert res["box"] == ref["box"]


def test_vendor_code_only():
    """Vendor yalnız kod (src/, tools/); CCD önbelleği varlık olarak ayrı paketlenir (Görev 3)."""
    paths = [e["path"] for e in _vendor_manifest()["files"]]
    assert all(p.startswith(("src/", "tools/")) and p.endswith(".py") for p in paths), [p for p in paths if not p.startswith(("src/", "tools/"))][:5]


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git deposu değil (imaj)")
@pytest.mark.parametrize("path", ["package/vendor/lipdock_prep/src/lipdock_research/__init__.py", "package/assets/model_h2.txt"])
def test_package_bytes_not_normalized_by_git(path):
    """Vendor ve varlık dosyaları git satır sonu dönüşümünden muaf (manifest SHA'ları depodan çıkan kopyada da tutsun)."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    out = subprocess.run(["git", "-C", str(ROOT), "check-attr", "text", "--", path], capture_output=True, text=True, env=env, check=True).stdout
    assert out.strip().endswith("text: unset"), out
