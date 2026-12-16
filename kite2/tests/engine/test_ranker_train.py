"""Plan 4 Görev 4: `tools/ranker_train.py` yardımcıları (GPU yok, küçük yapay veri)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ranker_train as rt  # noqa: E402


def _row(cand, kind="polish", **over):
    r = {k: 1.0 for k in rt.TAB}
    r.update(cand=cand, sample=cand // 4, kind=kind, hit_budget=False, pb_dist_ok=True)
    r.update(over)
    return r


def _task(root, name, rows, trunk=None):
    d = root / "shard0" / "s1" / "tasks" / name
    d.mkdir(parents=True)
    (d / "features.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    np.save(d / "trunk.npy", np.zeros((2, 384), np.float32) if trunk is None else trunk)
    return d


def _labels(path, items):
    path.write_text("".join(json.dumps(dict(id=i, seed=s, cand=c, kind=k, label=l)) + "\n"
                            for i, s, c, k, l in items), encoding="utf-8")


def test_top1_tie_takes_smallest_cand():
    score = np.array([0.2, 0.9, 0.9, 0.5, 0.5])
    y = np.array([0, 0, 1, 1, 0])
    task = np.array([0, 0, 0, 1, 1])
    t, succ = rt.top1(score, y, task)
    assert t.tolist() == [0, 1]
    assert succ.tolist() == [0, 1]


def test_oracle_any_positive():
    t, hit = rt.oracle(np.array([0, 1, 0, 0]), np.array([0, 0, 1, 1]))
    assert t.tolist() == [0, 1] and hit.tolist() == [1, 0]


def test_task_matrix_missing_inf_and_kind():
    r = _row(0, kind="flip2", rec_min_vdw_ratio=float("inf"))
    del r["lig_pae"]
    x, missing = rt.task_matrix([r])
    assert missing == 1
    assert np.isnan(x[0, rt.COLUMNS.index("lig_pae")])
    assert np.isnan(x[0, rt.COLUMNS.index("rec_min_vdw_ratio")])
    assert x[0, rt.COLUMNS.index("kind_flip2")] == 1.0 and x[0, rt.COLUMNS.index("kind_polish")] == 0.0
    with pytest.raises(ValueError, match="bilinmeyen öznitelik"):
        rt.task_matrix([_row(0, surprise=1.0)])


def test_load_joins_labels_and_checks_kind(tmp_path):
    _task(tmp_path, "aaaa_1", [_row(0), _row(1, kind="flip0")])
    _task(tmp_path, "bbbb_1", [_row(0)])
    _task(tmp_path, "abab_1", [])  # boş havuz atlanır
    (tmp_path / "groups.tsv").write_text("id\tgroup\naaaa\t0\nbbbb\t1\nabab\t2\n", encoding="utf-8")
    _labels(tmp_path / "labels.jsonl", [("aaaa", 1, 0, "polish", 0), ("aaaa", 1, 1, "flip0", 1),
                                        ("bbbb", 1, 0, "polish", 1)])
    d = rt.load(tmp_path, tmp_path / "labels.jsonl", tmp_path / "groups.tsv")
    assert d["X"].shape == (3, len(rt.COLUMNS)) and d["T"].shape == (2, rt.TRUNK_DIM)
    assert d["y"].tolist() == [0, 1, 1] and d["task"].tolist() == [0, 0, 1]
    assert d["task_group"].tolist() == [0, 1] and d["empty_pools"] == 1
    _labels(tmp_path / "bad.jsonl", [("aaaa", 1, 0, "polish", 0), ("aaaa", 1, 1, "flip1", 1),
                                     ("bbbb", 1, 0, "polish", 1)])
    with pytest.raises(ValueError, match="tür uyuşmazlığı"):
        rt.load(tmp_path, tmp_path / "bad.jsonl", tmp_path / "groups.tsv")


def test_group_bootstrap_identical_methods():
    a = np.array([1.0, 0.0, 1.0, 1.0])
    b = rt.group_bootstrap(a, a, np.array([0, 0, 1, 2]), n=50)
    assert b["diff"] == 0.0 and b["ci95"] == [0.0, 0.0] and b["n_groups"] == 3
