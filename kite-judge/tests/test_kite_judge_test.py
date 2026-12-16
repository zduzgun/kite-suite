"""Plan 5 Kapı T: test kapısı ve tek seferlik test aracı (kite_judge_test)."""
import json

import numpy as np
import pytest

import kite_dev as KD
import kite_judge_test as T
from kitedock import evalkit
from kitedock.errors import KiteError


def _gate_file(tmp_path, **kw):
    p = tmp_path / "protocol_freeze.json"
    p.write_text(json.dumps(dict(kind="judge_test_gate", user_approval="test onayı", **kw)), encoding="utf-8")
    return p


def test_gate_opens_test_only_inside_context(tmp_path):
    tid = evalkit.load_ids("test")[0]
    with pytest.raises(KiteError):
        evalkit.refuse_locked(tid)
    with evalkit.test_gate(_gate_file(tmp_path)):
        evalkit.refuse_locked(tid)                                    # geçer
        with pytest.raises(KiteError) as e:
            evalkit.refuse_locked(evalkit.load_ids("val")[0])          # val açılmaz
        assert e.value.code == "E_LOCKED"
    with pytest.raises(KiteError):
        evalkit.refuse_locked(tid)                                    # bağlam kapanınca yine kilitli


def test_gate_requires_kind_and_approval(tmp_path):
    bad = tmp_path / "a.json"
    bad.write_text(json.dumps(dict(kind="judge_eval", user_approval="x")), encoding="utf-8")
    with pytest.raises(KiteError):
        evalkit.test_gate(bad)
    bad.write_text(json.dumps(dict(kind="judge_test_gate", user_approval=" ")), encoding="utf-8")
    with pytest.raises(KiteError):
        evalkit.test_gate(bad)
    with pytest.raises(KiteError) as e:
        evalkit.test_gate(tmp_path / "yok.json")
    assert e.value.code == "E_LOCKED"


def test_case_job_refuses_non_test_ids():
    for ident in (evalkit.load_ids("tune")[0], evalkit.load_ids("val")[0]):
        with pytest.raises(KiteError) as e:
            T.case_job(ident, "/nonexistent")
        assert e.value.code == "E_LOCKED"


def test_case_job_test_without_gate_file():
    with pytest.raises(KiteError) as e:
        T.case_job(evalkit.load_ids("test")[0], "/nonexistent")
    assert e.value.code == "E_LOCKED"


def test_model_shas_match_design():
    text = (T.ROOT / "docs/DESIGN_C.md").read_text(encoding="utf-8")
    assert T.MODEL_SHA["h2"] in text and T.MODEL_SHA["h1"] in text and T.PRIMARY == "h2"


def test_freeze_requires_approval():
    with pytest.raises(ValueError):
        T.freeze("x", "  ")


class _B:
    def __init__(self, sign):
        self.sign = sign

    def predict(self, X):
        return self.sign * np.asarray(X)[:, 0]


def test_picks_and_error():
    row = dict(status="ok", poses=[dict(src="kite", rank=1, rmsd=3.0, features=[3.0]), dict(src="kite", rank=2, rmsd=1.0, features=[1.0]),
                                   dict(src="vina", rank=1, rmsd=5.0, features=[5.0])])
    p = T.picks(row, {"h2": _B(-1.0), "h1": _B(1.0)})
    assert (p["h0"], p["vina"], p["oracle"], p["h2"], p["h1"], p["error"]) == (3.0, 5.0, 1.0, 1.0, 5.0, False)
    e = T.picks(dict(status="error", poses=[]), {"h2": _B(-1.0)})
    assert e["error"] and e["h2"] is None and e["vina"] is None


def test_summarize_primary_h2_and_missing(monkeypatch):
    monkeypatch.setattr(KD, "_boot_ci", lambda diff, n, seed: [0.01, 0.2])
    table = {("A", 1): dict(h2=1.0, h1=3.0, h0=3.0, vina=3.0, oracle=1.0, error=False)}
    s = T.summarize(["A", "B"], [1], table)
    assert s["n_case_seeds"] == 2 and s["top1"]["h2"] == 0.5 and s["top1"]["vina"] == 0.0
    assert s["primary"] == "h2" and s["h2_beats_vina"] and "h2-vina" in s["paired"]


def test_analyze_once(tmp_path):
    (tmp_path / "analysis.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError):
        T.analyze(tmp_path)
