"""Plan 5 Görev 6b: tune değerlendirmesi ve kapı (kite_judge_eval)."""
import json

import numpy as np
import pytest

import kite_judge_common as C
import kite_judge_eval as E
import kite_dev as KD
from kite_judge_feat import FEATURE_NAMES
from kitedock import evalkit
from kitedock.errors import KiteError


class _B:
    """Sabit skor: ilk özniteliğin ters işareti (küçük rmsd -> yüksek skor)."""
    def __init__(self, sign=-1.0):
        self.sign = sign

    def predict(self, X):
        return self.sign * np.asarray(X)[:, 0]


def _row(seed, rmsds, srcs, status="ok"):
    poses, n = [], {"kite": 0, "vina": 0}
    for r, s in zip(rmsds, srcs):
        n[s] += 1
        poses.append(dict(src=s, rank=n[s], rmsd=r, features=[r] + [0.0] * (len(FEATURE_NAMES) - 1), errors=[]))
    return dict(id="X", seed=seed, status=status, poses=poses)


def test_case_pick_refuses_locked():
    with pytest.raises(KiteError) as e:
        E.case_pick(evalkit.load_ids("test")[0], [], None, None)
    assert e.value.code == "E_LOCKED"


def test_case_pick_argmax():
    rows = [_row(1, [3.0, 1.0, 5.0, 2.5], ["kite", "kite", "vina", "vina"])]
    p = E.case_pick("T1", rows, _B(-1.0), _B(+1.0))
    assert p[1]["h0"] == 3.0 and p[1]["vina"] == 5.0 and p[1]["oracle"] == 1.0 and p[1]["h1"] == 1.0 and p[1]["h2"] == 5.0 and not p[1]["error"]


def test_case_pick_tie_pool_order():
    rows = [_row(1, [4.0, 4.0, 4.0], ["kite", "kite", "vina"])]
    p = E.case_pick("T1", rows, _B(0.0), None)
    assert p[1]["h1"] == 4.0 and p[1]["h2"] is None


def test_eval_error_counts_as_failure():
    rows = [_row(1, [], [], status="error"), _row(2, [1.0], ["vina"])]
    p = E.case_pick("T1", rows, _B(), _B())
    assert p[1]["error"] and p[1]["h1"] is None and p[1]["h0"] is None
    assert p[2]["h1"] == 1.0 and p[2]["h0"] is None and p[2]["vina"] == 1.0
    s = E.summarize(["T1", "T2"], [1, 2], {("T1", 1): p[1], ("T1", 2): p[2]}, boot_n=50, boot_seed=1)
    assert s["n_case_seeds"] == 4 and s["n_error"] == 1 and s["top1"]["h1"] == 0.25 and s["top1"]["vina"] == 0.25 and s["top1"]["h0"] == 0.0


def test_gate_thresholds():
    assert E.GATES == {"P": 0.50, "S2": 0.565}


def test_summarize_paired_ci_uses_kite_dev(monkeypatch):
    seen = {}
    def fake(diff, n_boot, seed):
        seen["args"] = (n_boot, seed); return [0.1, 0.2]
    monkeypatch.setattr(KD, "_boot_ci", fake)
    picks = {("A", 1): dict(h0=3.0, h1=1.0, h2=1.0, vina=3.0, oracle=1.0, error=False)}
    s = E.summarize(["A"], [1], picks)
    assert seen["args"] == (KD.BOOT_N, KD.BOOT_SEED) and s["paired"]["h1-vina"]["ci95"] == [0.1, 0.2] and s["h1_beats_vina"]
    assert s["paired"]["h1-vina"]["only_a"] == 1 and s["paired"]["h1-vina"]["only_b"] == 0


def test_analyze_once(tmp_path):
    (tmp_path / "analysis.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        E.analyze(tmp_path)
