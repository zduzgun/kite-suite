"""Plan 7 Görev 2: fast.py (Vina çok çekirdek, paralel öznitelik ön hesabı, önbellekli vina_raw)."""
import json
import tempfile
from pathlib import Path

import pytest

import kite_judge_feat as F
import kite_judge_pool as P
from kite_judge import dock_pipeline as DP
from kite_judge import fast
from kitedock import evalkit

ROOT = Path(__file__).resolve().parents[1]
K3 = ROOT / "artifacts/20261004T202817Z_k3"
SEED = 20260926
need_local = pytest.mark.skipif(not (K3.exists() and evalkit.CASES.exists() and Path(__import__("kite_k0").VINA).exists()),
                                reason="depo içi K3, veri ya da Vina yok (imaj)")


def _tune0():
    return sorted(evalkit.load_ids("tune"))[0]


@pytest.mark.skipif(not evalkit.CASES.exists(), reason="veri yok")
def test_vina_command_only_cpu_differs():
    case = evalkit.load_case(_tune0())
    a, b = P.vina_command(case, SEED, "o.pdbqt"), fast.vina_command(case, SEED, "o.pdbqt", cpu=8)
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(a) == len(b) and diff == [a.index("--cpu") + 1] and b[diff[0]] == "8"


def test_cached_vina_restores_on_exception():
    orig = F.vina_raw
    with pytest.raises(RuntimeError):
        with fast.cached_vina(fast.VinaCache()):
            assert F.vina_raw is not orig
            raise RuntimeError("x")
    assert F.vina_raw is orig


def test_cache_miss_falls_back_and_counts(monkeypatch):
    monkeypatch.setattr(F, "vina_raw", lambda case, ligand, mode, out=None: f"ORIG {Path(ligand).name} {mode}")
    cache = fast.VinaCache()
    with fast.cached_vina(cache):
        assert F.vina_raw(None, Path("a_in.pdbqt"), "score_only") == "ORIG a_in.pdbqt score_only"
    assert cache.misses == 1


def test_cache_hit_writes_local_out_and_reraises(tmp_path):
    cache = fast.VinaCache()
    cache[("p_in.pdbqt", "local_only")] = ("ok", "STDOUT", b"POSE")
    cache[("p_in.pdbqt", "score_only")] = ("err", RuntimeError("vina çıkış 1"))
    with fast.cached_vina(cache):
        assert F.vina_raw(None, tmp_path / "p_in.pdbqt", "local_only", tmp_path / "o.pdbqt") == "STDOUT"
        with pytest.raises(RuntimeError, match="vina çıkış 1"):
            F.vina_raw(None, tmp_path / "p_in.pdbqt", "score_only")
    assert (tmp_path / "o.pdbqt").read_bytes() == b"POSE" and cache.misses == 0


def _tune_entries(ident, cache_dir):
    import kite_dev as KD
    case = evalkit.load_case(ident)
    cs = F.CaseScorers(case, cache_dir)
    d = K3 / "runs" / ident / f"s{SEED}"
    kt, krun = (d / "poses.pdbqt").read_text(encoding="utf-8"), json.loads((d / "run.json").read_text(encoding="utf-8"))
    vt = KD._vina_texts([ident], [SEED])[(ident, SEED)]
    return case, cs, DP.build_entries(cs, kt, krun, vt)


def _same(a, b):
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)                 # NaN dahil birebir


@pytest.mark.slow
@need_local
def test_threads1_equals_frozen_features(tmp_path):
    case, cs, entries = _tune_entries(_tune0(), tmp_path / "cache")
    with tempfile.TemporaryDirectory(dir=tmp_path) as w:
        ref = F._row_features(cs, entries, w, "query")
    for workers in (1, 8):
        with tempfile.TemporaryDirectory(dir=tmp_path) as w:
            cache = fast.prefetch_vina(case, entries, w, "query", workers=workers)
            with fast.cached_vina(cache):
                got = F._row_features(cs, entries, w, "query")
        assert cache.misses == 0 and _same(ref, got), workers


@pytest.mark.slow
@need_local
def test_prefetch_error_same_as_frozen(tmp_path, monkeypatch):
    orig = F.vina_raw

    def flaky(case, ligand, mode, out=None):
        if Path(ligand).name == "query_3_in.pdbqt" and mode == "score_only":
            raise RuntimeError("vina --score_only çıkış 1: sahte")
        return orig(case, ligand, mode, out) if out is not None else orig(case, ligand, mode)
    monkeypatch.setattr(F, "vina_raw", flaky)
    case, cs, entries = _tune_entries(_tune0(), tmp_path / "cache")
    with tempfile.TemporaryDirectory(dir=tmp_path) as w:
        ref = F._row_features(cs, entries, w, "query")
    with tempfile.TemporaryDirectory(dir=tmp_path) as w:
        cache = fast.prefetch_vina(case, entries, w, "query", workers=8)
        with fast.cached_vina(cache):
            got = F._row_features(cs, entries, w, "query")
    assert "vina_score" in ref[3]["errors"] and _same(ref, got)


@pytest.mark.slow
@need_local
def test_vina_dock_cpu8_equals_r05(tmp_path):
    import kite_dev as KD
    ident = _tune0()
    text = fast.vina_dock(evalkit.load_case(ident), tmp_path, SEED, cpu=8)
    assert text == KD._vina_texts([ident], [SEED])[(ident, SEED)]
