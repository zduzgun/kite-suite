"""Plan 8 hat denetimi aracı (kapı değil)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import b_pipe  # noqa: E402

R = dict(best=-50.0, h0=1.0, vina=3.0, h2=1.0, oracle=0.5)


def test_compare_and_first_divergence():
    ids, seeds = ["A", "B", "C"], [1]
    ref = {(i, 1): dict(R) for i in ids}
    rows = {("A", 1): dict(R), ("B", 1): dict(R, h0=2.5, h2=2.5)}
    frac, first, mism, flips = b_pipe.compare(ref, rows, ids, seeds)
    assert frac["best"] == pytest.approx(2 / 3) and frac["h0"] == pytest.approx(1 / 3)
    assert first == dict(h0=1, best=1) and len(mism) == 2 and flips == dict(h0=2, h2=2, oracle=1)
    assert b_pipe.same(1.0, 1.0 + 5e-5, 1e-4) and not b_pipe.same(None, 1.0, 1e-4)


def test_verdict():
    full = {c: 1.0 for c in b_pipe.COMPONENTS}
    r = dict(h0=0.446, h2=0.613, oracle=0.825)
    assert b_pipe.verdict(full, r, dict(r)) == "hat_ayni"
    assert b_pipe.verdict(dict(full, vina=0.98), r, dict(r)) == "hat_farkli"
    assert b_pipe.verdict(full, r, dict(r, h2=0.612)) == "hat_farkli"


def test_analyze_one_shot(tmp_path, monkeypatch):
    ids = ["A", "B"]
    monkeypatch.setattr(b_pipe, "reference", lambda i, s: {(x, y): dict(R) for x in i for y in s})
    s = tmp_path / "s"
    s.mkdir()
    (s / "protocol_freeze.json").write_text(json.dumps(dict(ids=ids, seeds=[1], tol=b_pipe.TOL, match_min=0.99, rate_tol=0.0005)),
                                            encoding="utf-8")
    (s / "rows.jsonl").write_text("".join(json.dumps(dict(id=i, seed=1, rc=0, **R)) + "\n" for i in ids), encoding="utf-8")
    out = b_pipe.analyze(s)
    assert out["verdict"] == "hat_ayni" and out["n_mismatch"] == 0 and out["is_gate"] is False
    with pytest.raises(SystemExit):
        b_pipe.analyze(s)


@pytest.mark.skipif(not (ROOT / "data/posebusters_v1").is_dir() or not b_pipe.b_gate.REF_PICKS.exists(), reason="veri yok")
def test_reference_and_freeze(tmp_path):
    from kite_judge_common import TUNE_SEEDS
    fz = json.loads((b_pipe.freeze(out_root=tmp_path) / "protocol_freeze.json").read_text(encoding="utf-8"))
    assert len(fz["ids"]) == 124 and fz["seeds"] == [int(x) for x in TUNE_SEEDS] and fz["run"]["engine"] == "numba"
    ref = b_pipe.reference(fz["ids"], fz["seeds"])
    assert sum(v["vina"] is not None for v in ref.values()) == 372 and sum(v["best"] is not None for v in ref.values()) == 372
