"""Plan 6 Görev 8: imaj derleme bağlamı, imaj testleri listesi, lisans dosyaları, öz sınama."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import package_runtime  # noqa: E402
from kite_judge import manifest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
SOURCE_TREE = (ROOT / ".git").exists()
need_source = pytest.mark.skipif(not SOURCE_TREE, reason="kaynak ağaç değil (imaj)")
PY_SRC = Path.home() / "lipdock_wsl/python/cpython-3.13.15-linux-x86_64-gnu"
need_build = pytest.mark.skipif(not (SOURCE_TREE and PY_SRC.exists() and package_runtime() is not None), reason="derleme kaynakları yok (yalnız WSL)")
LOCK_NAMES = {l.split("==")[0].lower() for f in ("kite.lock", "prep.lock") for l in (ROOT / "package/envs" / f).read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")}


@need_source
def test_tests_in_image_frozen():
    import select_image_tests as S
    text = (ROOT / "package/tests_in_image.txt").read_text(encoding="utf-8")
    assert text == S.render()
    kept = [l for l in text.splitlines() if l and not l.startswith("#")]
    assert "test_kite_judge_test.py" in kept and "test_kite_b.py" not in kept


def test_license_texts_present():
    lic = (ROOT / "package/LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic and "Version 2.0, January 2004" in lic
    notice = (ROOT / "package/NOTICE").read_text(encoding="utf-8")
    assert "kite-judge" in notice and "Copyright 2026" in notice
    tp = (ROOT / "package/THIRD_PARTY_LICENSES").read_text(encoding="utf-8")
    heads = {l[4:].split(" ")[0].lower() for l in tp.splitlines() if l.startswith("=== ")}
    assert LOCK_NAMES | {"autodock-vina", "mmseqs2", "cpython"} <= heads, sorted((LOCK_NAMES | {"autodock-vina", "mmseqs2", "cpython"}) - heads)


@pytest.mark.slow
@need_build
def test_build_context(tmp_path):
    import build_context as B
    out = tmp_path / "ctx"
    doc = B.build(out, package_runtime(), PY_SRC)
    assert manifest.verify(doc["files"], out) == []
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert {"Dockerfile", "runtime.container.json", "bin/kite-judge", "bin/selftest", "blobs/vina", "repo/package/assets/MANIFEST.json",
            "repo/package/vendor/lipdock_prep/MANIFEST.json", "repo/package/ALGO_FREEZE.json", "repo/tests/conftest.py",
            "python/bin/python3.13"} <= names
    bad = sorted(n for n in names if n.endswith((".pdb", ".sdf", ".pdbqt", ".cif", ".zip")) or "prepared_pb1" in n)
    assert bad == []
    assert not any(n.startswith("repo/artifacts/") for n in names)
    rt = json.loads((out / "runtime.container.json").read_text(encoding="utf-8"))
    assert rt["code_root"] == "/opt/kite/repo" and rt["assets_dir"] == "/opt/kite/repo/package/assets"


@pytest.mark.slow
@need_build
def test_selftest_wsl_subset(tmp_path):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/package")
    p = subprocess.run([sys.executable, "-m", "kite_judge.selftest", "--subset", "--no-pytest", "--out", str(tmp_path)],
                       capture_output=True, text=True, env=env, cwd=ROOT, timeout=300)
    rep = json.loads((tmp_path / "selftest.json").read_text(encoding="utf-8"))
    assert p.returncode == 0, rep
    assert rep["passed"] and all(v["sys_version_ok"] for v in rep["envs"].values())


@need_source
def test_version_consistent():
    import kite_judge
    v = kite_judge.__version__
    assert (ROOT / "package/README.md").read_text(encoding="utf-8").splitlines()[0] == f"# kite-judge {v}"
    assert (ROOT / "package/README.tr.md").read_text(encoding="utf-8").splitlines()[0].startswith(f"# kite-judge {v} ")
    assert (ROOT / "package/NOTICE").read_text(encoding="utf-8").splitlines()[0] == f"kite-judge {v}"
    d = (ROOT / "package/kite-judge.def").read_text(encoding="utf-8")
    assert f"From: kite-judge-{v}.tar" in d and f"org.opencontainers.image.version {v}" in d
    assert "ARG KJ_VERSION" in (ROOT / "package/Dockerfile").read_text(encoding="utf-8")


@need_source
def test_build_image_rejects_version_mismatch():
    env = dict(os.environ, PY=sys.executable)
    p = subprocess.run(["bash", str(ROOT / "package/tools/build_image.sh"), "0.0.0"], capture_output=True, text=True, env=env, cwd=ROOT, timeout=60)
    assert p.returncode == 2 and "0.0.0" in p.stderr
