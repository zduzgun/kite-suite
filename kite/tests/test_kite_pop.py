"""Küme popülasyonu sınaması: kurallar ve dock'un aday çıktısı."""
import numpy as np

import kite_pop as P
from kitedock import evalkit
from kitedock.dock import dock
from kitedock.ga_core import GAConfig


def test_pick_rules():
    poses = [dict(exact=-10.0, pop_runs=1, pop_cands=1), dict(exact=-9.0, pop_runs=5, pop_cands=4),
             dict(exact=-8.0, pop_runs=5, pop_cands=9)]
    assert P.pick(poses, "P0") == 0
    assert P.pick(poses, "P1") == 1                 # pop_runs eşit: kesin skor
    assert P.pick(poses, "P3") == 2
    assert P.pick(poses, "P2") == 1                 # sıralar: skor 0,1,2; pop 2,0,1 -> toplam 2,1,3


def test_dock_candidates_do_not_change_poses(tune_ids):
    case = evalkit.load_case(tune_ids[0])
    small = GAConfig(pop=20, n_ops=3000)
    a = dock(case, 5, 2, polish_evals=200, workers=1, cfg=small)
    b = dock(case, 5, 2, polish_evals=200, workers=1, cfg=small, return_candidates=True)
    assert "candidates" not in a and len(b["candidates"]) == b["n_candidates"]
    for p, q in zip(a["poses"], b["poses"]):
        assert np.array_equal(p["xyz"], q["xyz"]) and p["exact"] == q["exact"]


def test_populations_self():
    from kitedock.dock import symmetry_maps
    from kitedock.ligand import Ligand
    case = evalkit.load_case("5SIS_JSM")
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    maps = symmetry_maps(lig)
    x = lig.xyz0
    cands = [dict(run=0, exact=-1.0, xyz=x), dict(run=1, exact=-1.0, xyz=x + 0.5), dict(run=1, exact=-1.0, xyz=x + 5.0)]
    assert P.populations([dict(xyz=x)], cands, lig.heavy, maps) == [(2, 2)]
