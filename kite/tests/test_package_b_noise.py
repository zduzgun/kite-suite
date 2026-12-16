"""Plan 8 B kapısı sonrası gürültü tanısı aracı (kapı değil)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import b_noise  # noqa: E402


def test_perm_test_same_and_different():
    rng = np.random.default_rng(0)
    X = rng.random((60, 3)) < 0.5
    obs, p = b_noise.perm_test(X, X.copy(), 500, 1)
    assert obs == 0.0 and p == 1.0
    obs, p = b_noise.perm_test(np.ones((60, 3), bool), np.zeros((60, 3), bool), 500, 1)
    assert obs == 1.0 and p < 0.01


def _res(p0, p2, ci, rn_nn0, rn_nn2):
    c = lambda d, p, ci=(-1.0, 1.0): dict(diff=d, ci95=list(ci), p_perm=p)
    return dict(d1_rg_nr=dict(h0=c(-0.03, p0), h2=c(-0.03, p2)), d2_nn_nr=dict(h0=c(0.0, 1.0), h2=c(0.0, 1.0, ci)),
                d3_rn_nn=dict(h0=c(rn_nn0, 1.0), h2=c(rn_nn2, 1.0)))


def test_interpret_rules():
    assert b_noise.interpret(_res(0.4, 0.3, (-0.05, 0.02), 0.0, 0.0), -0.03) == "gurultuyle_uyumlu"
    assert b_noise.interpret(_res(0.4, 0.3, (-0.02, 0.02), 0.0, 0.0), -0.03) == "belirsiz"
    assert b_noise.interpret(_res(0.4, 0.01, (-0.05, 0.02), 0.0, -0.02), -0.03) == "sistematik_fark_isareti"
    assert b_noise.interpret(_res(0.01, 0.01, (-0.05, 0.02), 0.01, -0.02), -0.03) == "belirsiz"


def test_analyze_one_shot(tmp_path, monkeypatch):
    ids = [f"C{k}" for k in range(8)]
    gate = tmp_path / "gate"
    gate.mkdir()
    rows = lambda seeds, v: "".join(json.dumps(dict(id=i, seed=s, rc=0, h0=v, h2=v, oracle=1.0)) + "\n" for i in ids for s in seeds)
    (gate / "rows.jsonl").write_text(rows([1], 1.0), encoding="utf-8")
    monkeypatch.setattr(b_noise, "ROOT", tmp_path)
    monkeypatch.setattr(b_noise.b_gate, "reference", lambda i, s: {(x, y): dict(h0=1.0, h2=1.0, oracle=1.0) for x in i for y in s})
    s = tmp_path / "study"
    s.mkdir()
    (s / "protocol_freeze.json").write_text(json.dumps(dict(
        ids=ids, ref_seeds=[1], new_seeds=[2], gate_study="gate", gate_h2_diff=0.0, boot=dict(n=200, seed=1),
        perm=dict(n=200, seed=1), alpha=0.05, comparisons={k: list(v) for k, v in b_noise.COMPARISONS.items()})), encoding="utf-8")
    (s / "rows_numba.jsonl").write_text(rows([2], 1.0), encoding="utf-8")
    (s / "rows_rust.jsonl").write_text(rows([2], 1.0)[: -1].rsplit("\n", 1)[0] + "\n", encoding="utf-8")
    out = b_noise.analyze(s)
    assert out["is_gate"] is False and out["counts"]["RN"]["n_missing"] == 1
    assert out["comparisons"]["d1_rg_nr"]["h2"]["diff"] == 0.0 and out["verdict"] == "gurultuyle_uyumlu"
    assert out["comparisons"]["d3_rn_nn"]["h2"]["diff"] == pytest.approx(-1 / 8)
    with pytest.raises(SystemExit):
        b_noise.analyze(s)


@pytest.mark.skipif(not (ROOT / "data/posebusters_v1").is_dir() or not (b_noise.GATE_STUDY / "analysis.json").exists(),
                    reason="veri ya da kapı kaydı yok")
def test_freeze_contents(tmp_path):
    fz = json.loads((b_noise.freeze(out_root=tmp_path) / "protocol_freeze.json").read_text(encoding="utf-8"))
    assert len(fz["ids"]) == 124 and fz["new_seeds"] == [20261010, 20261011, 20261012]
    assert not set(fz["new_seeds"]) & set(fz["ref_seeds"]) and fz["gate_h2_diff"] == pytest.approx(-0.02957, abs=1e-4)
    assert fz["boot"] == dict(n=10000, seed=20261004) and fz["perm"] == dict(n=10000, seed=20261010)
