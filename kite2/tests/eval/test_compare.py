"""Karşılaştırma ve ara kapı araçları (Plan 2 Görev 8)."""
import json
import sys
from pathlib import Path

import numpy as np

from kite2.eval import compare
from kite2.eval.baselines import BaselineRow, load_rows, success_pb

ROOT = Path(__file__).resolve().parents[2]
TSV = ROOT / "baselines/bench_f/results/tum_gorevler.tsv"
FROZEN = ROOT / "baselines/bench_f/results/analiz_A_asamaA.json"


def test_compare_reproduces_frozen_analysis():
    rows = load_rows(TSV)
    ids = sorted({k[0] for k in rows})
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert len(ids) == frozen["n_cases"] == 1512
    p2 = frozen["primary"]["P2"]
    res = compare.paired_bootstrap(compare.case_values(rows, ids, "h2", compare.success_2a),
                                   compare.case_values(rows, ids, "gnina", compare.success_2a))
    assert round(res["diff"], 5) == p2["diff"]
    assert [round(x, 5) for x in res["ci95"]] == p2["ci95"]
    for arm in ("h2", "vina", "gnina"):
        assert round(float(compare.case_values(rows, ids, arm, compare.success_2a).mean()), 5) == frozen["rate"][arm]
        assert round(float(compare.case_values(rows, ids, arm, success_pb).mean()), 5) == \
            frozen["secondary"]["pb_valid"][arm]["success_and_pb_valid"]


def test_missing_rows_are_failures():
    row = BaselineRow("X", "a", 20261201, "ok", 1.0, True, True, "s", True, "")
    vals = compare.case_values({("X", "a", 20261201): row}, ["X", "Y"], "a", success_pb)
    assert np.allclose(vals, [1 / 3, 0.0])


def _write_rows(path, arm, seed, ids, success):
    from kite2.eval.kite2_rows import write_tsv
    write_tsv(path, [(BaselineRow(i, arm, seed, "ok", 1.0 if success else 3.0, success, success, "s", True, "kite2"),
                      10.0) for i in ids])


def test_dev_gate_check(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import dev_gate
    ids = dev_gate.dev_ids()
    freeze = tmp_path / "gate"
    doc = dev_gate.freeze(freeze)
    assert 0.0 < doc["vina_dev_rate"] < 1.0 and doc["dev_n_cases"] == 228
    paths = []
    for s in compare.SEEDS:
        p = tmp_path / f"r{s}.tsv"
        _write_rows(p, "kite2_x", s, ids, True)
        paths.append(p)
    timing = tmp_path / "rows.jsonl"
    timing.write_text("\n".join(json.dumps({"pdb_id": i, "seed": 20261201, "no_input": False, "wall_s": 20.0})
                                for i in ids), encoding="utf-8")
    res = dev_gate.check(freeze / "protocol_freeze.json", paths, timing)
    assert res["gate_a"] and res["gate_b"] and res["pass"] and res["kite2_dev_rate"] == 1.0
    timing.write_text("\n".join(json.dumps({"pdb_id": i, "seed": 20261201, "no_input": False, "wall_s": 31.0})
                                for i in ids), encoding="utf-8")
    assert not dev_gate.check(freeze / "protocol_freeze.json", paths, timing)["gate_b"]
