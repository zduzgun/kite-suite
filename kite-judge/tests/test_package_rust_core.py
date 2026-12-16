"""Plan 8 Görev 2: kite_core eklentisinin yüklenmesi ve tekerlek kilidi."""
import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_TREE = (ROOT / ".git").exists()
LOCK = ROOT / "package/envs/kite_core.lock"
WHEELS = Path.home() / "kite_wsl/package/wheels"


def _core_available():
    from kite_judge.errors import PackageError
    from kite_judge.rust_engine import load_core
    try:
        load_core()
        return True
    except (PackageError, ImportError):
        return False


need_core = pytest.mark.skipif(not SOURCE_TREE and importlib.util.find_spec("kite_judge") is not None and not _core_available(),
                               reason="kite_core bu imajda yok (2.0 öncesi)")


@need_core
def test_kite_core_imports():
    from kite_judge.rust_engine import load_core
    assert load_core().version() == "0.1.0"


@pytest.mark.skipif(not SOURCE_TREE, reason="kaynak ağaç değil (imaj)")
def test_kite_core_wheel_sha_matches_lock():
    rows = [l.split() for l in LOCK.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    assert len(rows) == 1 and rows[0][0].startswith("kite_core-0.1.0-cp313-")
    name, sha = rows[0]
    assert hashlib.sha256((WHEELS / name).read_bytes()).hexdigest() == sha


def test_load_core_missing_raises_e_engine(monkeypatch, tmp_path):
    from kite_judge.errors import PackageError
    from kite_judge import rust_engine
    monkeypatch.setitem(sys.modules, "kite_core", None)
    monkeypatch.setenv("KITE_CORE_SITE", str(tmp_path / "yok"))
    with pytest.raises(PackageError) as e:
        rust_engine.load_core()
    assert e.value.code == "E_ENGINE"


def test_third_party_lists_rust_crates():
    tp = (ROOT / "package/THIRD_PARTY_LICENSES").read_text(encoding="utf-8")
    heads = {l[4:].split(" ")[0].lower() for l in tp.splitlines() if l.startswith("=== ")}
    assert {"crate:pyo3", "crate:numpy", "crate:rayon", "crate:rand_pcg"} <= heads


def test_selftest_allows_kite_core_line():
    from kite_judge.selftest import kite_core_lines
    assert kite_core_lines() == ["kite-core==0.1.0"]
