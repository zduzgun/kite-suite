"""Plan 8 Görev 5: Rust cila (T1 c) ve Rust dock akışı."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
from test_package_rust_core import need_core  # noqa: E402
from test_package_rust_t1 import need_data  # noqa: E402


def _small():
    import kite_judge_pool as KP
    from kitedock.ga_core import GAConfig
    return GAConfig(**dict(KP.motor_a_config()["cfg"], n_ops=3000))


def _case():
    import b_t1
    from kitedock import evalkit
    return evalkit.load_case(b_t1.cases()[0])


@need_core
@need_data
def test_rust_refine_matches_numba():
    import b_t1
    for ident in b_t1.cases():
        r = b_t1.refine_diff(ident)
        assert r["n"] >= 30 and r["n_evals_equal"] == r["n"] and r["hit_equal"] == r["n"], r
        assert r["max_abs_score"] <= 1e-6 and r["max_abs_x"] <= 1e-6, r


@need_core
@need_data
def test_rust_polish_nonfinite():
    import b_t1
    from kite_judge.rust_engine import load_core, pose_tuple
    from kitedock.fastlocal import refine_pose_fast
    ga = b_t1.problem(b_t1.cases()[0]).ga
    nt = ga.spec.n_tors
    trans, rotvec, tors = np.array([np.nan, 0.0, 0.0]), np.zeros(3), np.zeros(nt)
    a = refine_pose_fast(ga.builder, ga.scorer, rotvec, trans, tors, max_evals=200)
    b = load_core().refine(pose_tuple(ga.builder), ga.sargs, np.concatenate([trans, rotvec, tors]), 200)
    assert a["n_evals"] == b["n_evals"] and a["hit_budget"] == b["hit_budget"]
    assert not np.isfinite(a["score"]) and not np.isfinite(b["score"])


@need_core
@need_data
def test_rust_dock_thread_independent(tmp_path):
    from kite_judge.rust_engine import dock_rust
    outs = [dock_rust(_case(), 20260926, 4, polish_evals=500, threads=t, cfg=_small()) for t in (1, 4, 10)]
    ref = [(p["run"], p["exact"], np.asarray(p["xyz"]).tobytes()) for p in outs[0]["poses"]]
    assert ref
    for o in outs[1:]:
        assert [(p["run"], p["exact"], np.asarray(p["xyz"]).tobytes()) for p in o["poses"]] == ref


@need_core
@need_data
def test_rust_dock_result_schema(tmp_path):
    from kite_judge.rust_engine import dock_rust, load_core
    from kitedock.dock import dock, write_outputs
    from kitedock.ligand import Ligand
    case = _case()
    a = dock(case, 20260926, 2, polish_evals=300, workers=1, cfg=_small())
    b = dock_rust(case, 20260926, 2, polish_evals=300, threads=2, cfg=_small())
    assert set(b) == set(a) | {"engine", "kite_core_version"} and b["engine"] == "rust"
    assert b["kite_core_version"] == load_core().version() and 1 <= len(b["poses"]) <= 9
    assert set(b["poses"][0]) == set(a["poses"][0]) and set(b["runs"][0]) == set(a["runs"][0])
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    write_outputs(b, lig, Path(case["query_pdbqt"]).read_text(encoding="utf-8"), tmp_path / "out")
    assert (tmp_path / "out/poses.pdbqt").read_text(encoding="utf-8").count("MODEL") == len(b["poses"])
