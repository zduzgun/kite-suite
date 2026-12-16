"""Plan 8 Görev 1b: Numba önbelleği kod kopyasının yolundan bağımsız (kite-judge 1.1.1)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))


def _func(path, lineno=3):
    code = compile("\n" * (lineno - 1) + "def f():\n    return 1\n", str(path), "exec")
    ns = {}
    exec(code, ns)
    return ns["f"]


def _tree(base, text="x = 1\n"):
    f = Path(base) / "src/kitedock/mod.py"
    f.parent.mkdir(parents=True)
    f.write_text(text, encoding="utf-8")
    return f


def test_locator_same_path_for_two_copies(tmp_path, monkeypatch):
    from numba.core import caching, config
    from kite_judge.numba_cache import StableLocator
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path / "cache"))
    fa, fb = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    monkeypatch.setenv("KITE_JUDGE_CODE_ROOT", str(tmp_path / "a"))
    la = StableLocator.from_function(_func(fa), str(fa))
    monkeypatch.setenv("KITE_JUDGE_CODE_ROOT", str(tmp_path / "b"))
    lb = StableLocator.from_function(_func(fb), str(fb))
    assert la.get_cache_path() == lb.get_cache_path()
    outside = _tree(tmp_path / "c")
    lc = StableLocator.from_function(_func(outside), str(outside))
    ref = caching.UserProvidedCacheLocator.from_function(_func(outside), str(outside))
    assert lc.get_cache_path() == ref.get_cache_path() != la.get_cache_path()


def test_locator_stamp_content_based(tmp_path, monkeypatch):
    from numba.core import config
    from kite_judge.numba_cache import StableLocator
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path / "cache"))
    fa, fb = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    os.utime(fb, (1_000_000_000, 1_000_000_000))
    monkeypatch.setenv("KITE_JUDGE_CODE_ROOT", str(tmp_path / "a"))
    sa = StableLocator(_func(fa), str(fa)).get_source_stamp()
    monkeypatch.setenv("KITE_JUDGE_CODE_ROOT", str(tmp_path / "b"))
    sb = StableLocator(_func(fb), str(fb)).get_source_stamp()
    assert sa == sb
    fb.write_text("x = 2\n", encoding="utf-8")
    assert StableLocator(_func(fb), str(fb)).get_source_stamp() != sa


def test_workspace_env_sets_locator(tmp_path):
    from kite_judge.workspace import Workspace
    rt = SimpleNamespace(lipdock_root=tmp_path / "lip", cache_root=tmp_path / "cache")
    e = Workspace(tmp_path / "out", rt).env()
    assert e["NUMBA_CACHE_LOCATOR_CLASSES"].split(",")[0] == "kite_judge.numba_cache.StableLocator"
    assert e["KITE_JUDGE_CODE_ROOT"] == str(tmp_path / "out" / "_ws" / "kite")
    assert "NUMBA_CACHE_DIR" not in e


def test_second_copy_hits_cache(tmp_path):
    prog = ("import numpy as np\nfrom kitedock.fastpose import _rotmat\n_rotmat(np.ones(3))\n"
            "print(sum(_rotmat.stats.cache_hits.values()))\n")
    hits = []
    for name in ("a", "b"):
        root = tmp_path / name
        shutil.copytree(ROOT / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if name == "b":
            for f in (root / "src").rglob("*.py"):
                os.utime(f, (1_000_000_000, 1_000_000_000))
        env = {k: v for k, v in os.environ.items() if k != "NUMBA_CACHE_DIR"}
        env.update(PYTHONPATH=f"{root}/src:{ROOT}/package", KITE_JUDGE_CODE_ROOT=str(root),
                   KITE_NUMBA_CACHE_ROOT=str(tmp_path / "numba"),
                   NUMBA_CACHE_LOCATOR_CLASSES="kite_judge.numba_cache.StableLocator,UserProvidedCacheLocator")
        p = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, env=env, cwd=root)
        assert p.returncode == 0, p.stderr[-800:]
        hits.append(int(p.stdout.strip().splitlines()[-1]))
    assert hits == [0, 1]


def test_cache_gate_analyze(tmp_path):
    import cache_gate
    for sub, idn, r0, r1, expect in (("ok", True, True, True, True), ("idn", False, True, True, False),
                                     ("r0", True, False, True, False), ("r1", True, True, False, False)):
        t = tmp_path / sub
        s = t / "study"
        s.mkdir(parents=True)
        (s / "protocol_freeze.json").write_text(json.dumps(dict(ids=["A", "B"], thresholds={})), encoding="utf-8")
        per = [dict(id=i, identical=idn) for i in ("A", "B")]
        (s / "identity.json").write_text(json.dumps(dict(passed=idn, n=2, n_identical=2 * idn, per_case=per)), encoding="utf-8")
        for name, ok, f in (("r0", r0, "selftest.json"), ("r1", r1, "analysis.json")):
            (t / name).mkdir()
            (t / name / f).write_text(json.dumps(dict(passed=ok)), encoding="utf-8")
        assert cache_gate.analyze(s, t / "r0", t / "r1")["passed"] is expect, sub
        with pytest.raises(SystemExit):
            cache_gate.analyze(s, t / "r0", t / "r1")
