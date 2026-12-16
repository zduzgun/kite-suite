"""Plan 4 Görev 3: aday öznitelik kaydı. Seçim ve `poses.sdf` değişmez; kristal ligand yalnız teknik poz kaynağı."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import boltz_profile as bp
from kite2.engine import features as fz
from kite2.engine import inputs, refine, rerank
from test_rerank import CASE, _poses

ROOT = Path(__file__).resolve().parents[2]


def test_polish_terms_sum_to_score():
    from kite2.score.rescore import CasePaths, CaseScorer
    inp, q, poses = _poses()
    sc = CaseScorer(CasePaths(inp.receptor_pdbqt, inp.query_sdf, inp.query_pdbqt, inp.box_json))
    p = sc.polish(poses[0][1].GetConformer().GetPositions(), max_evals=300)
    assert abs(sum(p["terms"].values()) - p["score"]) < 1e-6 * max(1.0, abs(p["score"]))


def test_keep_pool_does_not_change_selection():
    inp, q, poses = _poses()
    rec = refine.receptor_atoms(inp.receptor_pdb)
    a, ia = rerank.chemplp_flip(q, inp, poses, rec)
    pool = []
    b, ib = rerank.chemplp_flip(q, inp, poses, rec, keep_pool=pool)
    assert ia["chosen"] == ib["chosen"] and len(pool) == ib["pool_size"]
    assert all(np.array_equal(x[1].GetConformer().GetPositions(), y[1].GetConformer().GetPositions())
               for x, y in zip(a, b))
    assert {c["kind"] for c in pool} <= {"polish", "flip0", "flip1", "flip2"}


def test_candidate_rows():
    inp, q, poses = _poses()
    rec = refine.receptor_atoms(inp.receptor_pdb)
    pool = []
    rerank.chemplp_flip(q, inp, poses, rec, keep_pool=pool)
    samples = [{k: 0.5 for k in fz.SAMPLE_KEYS} for _ in poses]
    metrics = [{"lig_pae": 1.0} for _ in poses]
    rows = fz.candidate_rows(pool, samples, metrics, dict(poses), rec, inputs.load_box(inp.box_json))
    assert len(rows) == len(pool) and [r["cand"] for r in rows] == list(range(len(pool)))
    assert sorted(r["chemplp_rank"] for r in rows) == list(range(1, len(pool) + 1))
    assert min(r["chemplp_delta"] for r in rows) == 0.0
    assert all(0.0 <= r["cons_pool"] <= 1.0 and 0.0 <= r["cons_raw"] <= 1.0 for r in rows)
    assert all(any(k.startswith("plp_") for k in r) for r in rows)
    native = [r for r in rows if r["sample"] == 0 and r["kind"] == "polish"]
    assert native and native[0]["pb_dist_ok"] and native[0]["own_raw_rmsd"] < 2.0


def _cli(case, config, out, *extra):
    cmd = [sys.executable, "-m", "kite2.engine.cli", "dock", "--receptor", str(case / "reseptor_hazirlanmis.pdb"),
           "--box", str(case / "docking_girdileri/box.json"), "--ligand", str(case / "docking_girdileri/query.sdf"),
           "--config", str(config), "--seed", "20261201", "--out", str(out), *extra]
    env = dict(__import__("os").environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'tools'}")
    return subprocess.run(cmd, env=env).returncode


@pytest.mark.gpu
def test_dock_features_keeps_poses_and_is_deterministic(tmp_path):
    case = bp.INPUTS / "9PSQ"
    cfg = dict(json.loads((ROOT / "configs/kite2_v1.json").read_text()), sampling_steps=20, diffusion_samples=3,
               use_kernels=False)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    assert _cli(case, path, tmp_path / "plain") == 0
    assert _cli(case, path, tmp_path / "f1", "--features") == 0
    assert _cli(case, path, tmp_path / "f2", "--features") == 0
    assert (tmp_path / "plain/poses.sdf").read_bytes() == (tmp_path / "f1/poses.sdf").read_bytes()
    for name in (fz.FEATURES, fz.CANDIDATES, fz.TRUNK):
        assert (tmp_path / "f1" / name).read_bytes() == (tmp_path / "f2" / name).read_bytes(), name
    res = json.loads((tmp_path / "f1/result.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (tmp_path / "f1" / fz.FEATURES).read_text().splitlines()]
    assert len(rows) == res["rescore"]["pool_size"] == res["features"]["n_candidates"]
    assert np.load(tmp_path / "f1" / fz.TRUNK).shape == (2, 384)
    assert all("lig_pae" in r and "ptm" in r for r in rows)
    print("features_s", res["timings_s"].get("features"), "rescore_s", res["timings_s"]["rescore"])
