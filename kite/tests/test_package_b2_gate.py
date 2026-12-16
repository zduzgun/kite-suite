"""Plan 8 Görev 7b: B2 eşdeğerlik kapısı aracı (DESIGN_E 3b)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import b2_gate  # noqa: E402

T1 = dict(passed_ab=True, terms=[dict(max_abs=0.0)], build=[dict(max_abs=0.0)], decode=[dict(code_match=1.0)],
          refine=[dict(n=1, n_evals_equal=1, hit_equal=1, max_abs_score=0.0, max_abs_x=0.0)])
IDS = [f"C{k:02d}" for k in range(40)]


def _study(tmp, numba, rust, t1=T1):
    s = tmp
    s.mkdir(parents=True)
    (s / "protocol_freeze.json").write_text(json.dumps(dict(ids=IDS, seeds=[1, 2], thresholds=b2_gate.T, t1=t1,
                                                            boot=dict(n=300, seed=1))), encoding="utf-8")
    for name, rows in (("numba", numba), ("rust", rust)):
        (s / f"rows_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return s


def _rows(val, best=-50.0, skip=()):
    return [dict(id=i, seed=s, rc=0, h0=val(i, s), h2=val(i, s), oracle=1.0, best=best)
            for i in IDS for s in (1, 2) if (i, s) not in skip]


def test_b2_thresholds(tmp_path):
    half = lambda i, s: 1.0 if int(i[1:]) % 2 == 0 else 5.0
    cases = dict(
        same=(_rows(half), _rows(half), T1, True),
        rust_worse=(_rows(half), _rows(lambda i, s: 1.0 if int(i[1:]) % 4 == 0 else 5.0), T1, False),
        rust_better=(_rows(half), _rows(lambda i, s: 1.0), T1, True),
        t1_fail=(_rows(half), _rows(half), dict(T1, passed_ab=False), False),
        worse_score=(_rows(half), _rows(half, best=-40.0), T1, False),
        missing_fails=(_rows(half), _rows(half, skip={(i, s) for i in IDS[:2] for s in (1, 2)}), T1, False))
    got, want = {}, {}
    for name, (n, r, t1, expect) in cases.items():
        s = _study(tmp_path / name, n, r, t1)
        out = b2_gate.analyze(s)
        got[name], want[name] = out["passed"], expect
        if name == "missing_fails":
            assert out["counts"]["rust"]["n_missing"] == 4 and not out["checks"]["e3"]
        with pytest.raises(SystemExit):
            b2_gate.analyze(s)
    assert got == want


@pytest.mark.skipif(not (ROOT / "data/posebusters_v1").is_dir() or not (b2_gate.T1_DIR / "t1.json").exists(), reason="veri yok")
def test_b2_freeze(tmp_path):
    fz = json.loads((b2_gate.freeze(out_root=tmp_path) / "protocol_freeze.json").read_text(encoding="utf-8"))
    assert len(fz["ids"]) == 124 and fz["seeds"] == list(range(20261101, 20261107)) and fz["n_case_seeds"] == 744
    assert fz["thresholds"]["e1_h2_ci_low_min"] == -0.04 and fz["thresholds"]["e3_oracle_ci_low_min"] == -0.03
    assert fz["boot"] == dict(n=10000, seed=20261004) and b2_gate.t1_ok(fz["t1"], fz["thresholds"])
