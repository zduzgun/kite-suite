"""Plan 4 Görev 5 ek denemesi B: `tools/ranker_physics.py` (Boltz öznitelikleri olmadan L1; GPU yok)."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ranker_physics as rp  # noqa: E402
import ranker_train as rt  # noqa: E402
from test_ranker_dev_compare import _Fixed  # noqa: E402
from test_ranker_train import _labels, _row, _task  # noqa: E402


def test_columns_drop_only_boltz():
    assert set(rp.BOLTZ) <= set(rt.COLUMNS) and len(set(rp.BOLTZ)) == 14
    assert rp.P_COLUMNS == tuple(c for c in rt.COLUMNS if c not in rp.BOLTZ)
    assert {"chemplp", "plp_clash", "rec_min_dist", "cons_pool", "kind_polish"} <= set(rp.P_COLUMNS)
    assert not {"confidence_score", "complex_plddt", "ligand_plddt", "conf_rank", "lig_pae"} & set(rp.P_COLUMNS)


def test_decide_strict():
    assert rp.decide(111, 112) == dict(proceed=True, n_p1=112, n_f2c=111)
    assert not rp.decide(111, 111)["proceed"]


def test_choose_uses_physics_columns():
    feats = [_row(0), _row(1, kind="flip0", chemplp=-5.0), _row(2, kind="flip1")]
    b = dict(kind="P1", model=_Fixed([0.2, 0.6, 0.6], len(rp.P_COLUMNS)))
    assert rp.choose(b, feats) == 1


def test_train_smoke(tmp_path):
    rng = np.random.default_rng(1)
    items, groups = [], ["id\tgroup"]
    for t in range(12):
        name = f"t{t:03d}"
        rows = [_row(c, kind=rt.KINDS[c % 4], chemplp=float(rng.normal()), confidence_score=float(rng.random()))
                for c in range(4)]
        _task(tmp_path / "pool", f"{name}_1", rows)
        items += [(name, 1, c, rt.KINDS[c % 4], int(rng.random() < 0.3)) for c in range(4)]
        groups.append(f"{name}\t{t}")
    (tmp_path / "groups.tsv").write_text("\n".join(groups) + "\n", encoding="utf-8")
    _labels(tmp_path / "labels.jsonl", items)
    out = tmp_path / "out"
    assert rp.main(["train", "--tasks-root", str(tmp_path / "pool"), "--labels", str(tmp_path / "labels.jsonl"),
                    "--groups", str(tmp_path / "groups.tsv"), "--out", str(out), "--work", str(tmp_path / "w"),
                    "--jobs", "1", "--threads", "1"]) == 0
    b = joblib.load(out / "model_P1.joblib")
    assert b["kind"] == "P1" and b["columns"] == list(rp.P_COLUMNS) and b["dropped"] == list(rp.BOLTZ)
    rep = json.loads((out / "cv_report.json").read_text(encoding="utf-8"))
    assert len(rep["grid"]) == len(rt.GRID_L1) and rep["n_tasks"] == 12
    assert b["model"].n_features_in_ == len(rp.P_COLUMNS)
