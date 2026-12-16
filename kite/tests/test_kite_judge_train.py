"""Plan 5 Görev 6a: LightGBM hakem eğitimi (kite_judge_train)."""
import json

import numpy as np
import pytest

import kite_judge_common as C
import kite_judge_train as T
from kite_judge_feat import FEATURE_NAMES


def test_grid_values():
    assert T.GRID == dict(num_leaves=(15, 31, 63), learning_rate=(0.03, 0.1), n_estimators=(300, 1000), feature_fraction=(0.8,))
    assert T.OBJECTIVES == ("binary", "lambdarank") and T.K_FOLDS == 5 and T.LABEL_GAIN == [0, 1, 2]


def test_gain_labels():
    assert [T.gain_label(v) for v in (0.5, 1.0, 1.5, 2.0, 3.0)] == [2, 2, 1, 1, 0]


def _synthetic(tmp_path, n_pools=30, seed=0):
    rng = np.random.default_rng(seed)
    rows, kept = [], []
    for g in range(n_pools):
        poses = []
        for k in range(4):
            rmsd = float(rng.choice([0.8, 1.5, 3.0, 6.0]))
            f = rng.normal(size=len(FEATURE_NAMES)).tolist()
            f[0] = -rmsd + rng.normal(scale=0.1)                     # bilgi taşıyan öznitelik
            poses.append(dict(src="kite" if k < 2 else "vina", rank=k % 2 + 1, rmsd=rmsd, features=f, errors=[]))
        rows.append(dict(id=f"p{g}", seed=1, status="ok", has_positive=any(p["rmsd"] <= 2 for p in poses), poses=poses))
        kept.append(dict(id=f"p{g}", group=g % 7))
    rows.append(dict(id="bad", seed=1, status="error", has_positive=False, poses=[]))
    kept.append(dict(id="bad", group=0))
    C.write_jsonl(tmp_path / "f.jsonl", rows)
    C.write_jsonl(tmp_path / "k.jsonl", kept)
    return T.load_matrix(tmp_path / "f.jsonl", tmp_path / "k.jsonl")


def test_load_matrix_shapes(tmp_path):
    m = _synthetic(tmp_path)
    assert m["X"].shape == (120, 34) and len(m["ids"]) == 30 and m["has_positive"].shape == (30,)
    assert set(m["gain"].tolist()) <= {0, 1, 2} and (m["y_bin"] == (m["y_rmsd"] <= 2)).all()
    assert m["group_id"].max() == 29 and set(m["cluster"].tolist()) == set(range(7))


def test_folds_group_disjoint(tmp_path):
    m = _synthetic(tmp_path)
    f = T.folds(m["cluster"], 5, 20261010)
    assert set(f.tolist()) <= set(range(5)) and len(f) == 120
    for c in set(m["cluster"].tolist()):
        assert len(set(f[m["cluster"] == c].tolist())) == 1
    assert (T.folds(m["cluster"], 5, 20261010) == f).all()


def test_lambdarank_drops_no_positive_pools(tmp_path, monkeypatch):
    m = _synthetic(tmp_path)
    seen = {}
    class _DS:
        def __init__(self, X, label=None, group=None, **kw):
            seen["n"] = len(X); seen["group"] = group
    class _LGB:
        Dataset = _DS
        @staticmethod
        def train(params, ds, num_boost_round):
            return "booster"
    monkeypatch.setitem(__import__("sys").modules, "lightgbm", _LGB)
    T.fit(m, np.ones(120, bool), dict(num_leaves=15, learning_rate=0.1, feature_fraction=0.8), "lambdarank", 10)
    expected = int(m["has_positive"][m["group_id"]].sum())
    assert seen["n"] == expected and sum(seen["group"]) == expected and len(seen["group"]) == int(m["has_positive"].sum())


def test_pool_top1_tie_prefers_first():
    s = np.array([0.5, 0.5, 0.1, 0.9]); y = np.array([1.0, 5.0, 5.0, 1.0]); g = np.array([0, 0, 1, 1])
    assert T.pool_top1(s, y, g) == 1.0
    assert T.pool_top1(np.array([0.5, 0.5]), np.array([5.0, 1.0]), np.array([0, 0])) == 0.0


def test_select_tie_prefers_fewer_leaves(tmp_path, monkeypatch):
    m = _synthetic(tmp_path)
    monkeypatch.setattr(T, "cv_top1", lambda mat, fold, p, obj, n: 0.5)
    table, best = T.select(m, np.zeros(120, int), objectives=("binary",), log=lambda s: None)
    assert len(table) == 12 and best["binary"]["num_leaves"] == 15 and best["binary"]["n_estimators"] == 300 and best["binary"]["learning_rate"] == 0.03


@pytest.mark.slow
def test_fit_final_deterministic_and_learns(tmp_path):
    pytest.importorskip("lightgbm")
    m = _synthetic(tmp_path, n_pools=60)
    p = dict(num_leaves=15, learning_rate=0.1, feature_fraction=0.8)
    b1 = T.fit(m, np.ones(len(m["y_rmsd"]), bool), p, "binary", 50)
    b2 = T.fit(m, np.ones(len(m["y_rmsd"]), bool), p, "binary", 50)
    assert np.allclose(b1.predict(m["X"]), b2.predict(m["X"]))
    assert T.pool_top1(b1.predict(m["X"]), m["y_rmsd"], m["group_id"]) > 0.8
    b3 = T.fit(m, np.ones(len(m["y_rmsd"]), bool), p, "lambdarank", 50)
    assert T.pool_top1(b3.predict(m["X"]), m["y_rmsd"], m["group_id"]) > 0.8
    f = T.folds(m["cluster"], 5, 1)
    assert T.cv_top1(m, f, p, "binary", 50) > 0.6
    imp = T.importance(b1)
    assert imp[0][0] == "chemplp_total" and len(imp) == 34
