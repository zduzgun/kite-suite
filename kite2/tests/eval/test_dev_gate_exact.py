"""Ara kapı (a) tam sayı denetimi (Plan 4, ADR-K2-11): beraberlik geçmez, bir fazla başarı geçer."""
import json
import sys
from pathlib import Path

from kite2.eval import compare
from kite2.eval.baselines import BaselineRow, load_rows, success_pb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))


def _write(path, arm, seed, ids, ok):
    from kite2.eval.kite2_rows import write_tsv
    write_tsv(path, [(BaselineRow(i, arm, seed, "ok", 1.0 if ok[i] else 3.0, ok[i], ok[i], "s", True, "kite2"), 10.0)
                     for i in ids])


def test_tie_with_vina_fails_and_one_more_passes(tmp_path):
    import dev_gate
    import dev_gate_exact
    ids = dev_gate.dev_ids()
    freeze = tmp_path / "gate"
    dev_gate.freeze(freeze)
    vina = load_rows(dev_gate.BASELINE)
    oks = {s: {i: bool(vina.get((i, "vina", s)) is not None and success_pb(vina[(i, "vina", s)])) for i in ids}
           for s in compare.SEEDS}
    timing = tmp_path / "rows.jsonl"
    timing.write_text("\n".join(json.dumps({"pdb_id": i, "seed": 20261201, "no_input": False, "wall_s": 20.0})
                                for i in ids), encoding="utf-8")

    def run():
        paths = []
        for s in compare.SEEDS:
            p = tmp_path / f"r{s}.tsv"
            _write(p, "kite2_x", s, ids, oks[s])
            paths.append(p)
        return dev_gate_exact.check(freeze / "protocol_freeze.json", paths, timing)

    res = run()
    assert res["kite2_k"] == res["vina_k"] and res["n_tasks"] == 684
    assert not res["gate_a_exact"] and not res["pass_exact"]
    first_fail = next(i for i in ids if not oks[20261201][i])
    oks[20261201][first_fail] = True
    res = run()
    assert res["kite2_k"] == res["vina_k"] + 1 and res["gate_a_exact"] and res["pass_exact"]
