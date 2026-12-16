"""RMSD-Pred yeniden sıralama sınaması: kurallar, reseptör dönüşümü, SDF yazımı, özet ve tek vaka uçtan uca."""
import numpy as np
import pytest

import kite_rmsdpred as R


def _p(src, rank, rmsd, pab=None, prm=None):
    return dict(src=src, rank=rank, rmsd=rmsd, p_above=pab, prmsd=prm)


def test_pick_rules():
    poses = [_p("kite", 1, 5.0, 0.9, 4.0), _p("kite", 2, 1.0, 0.3, 1.5),
             _p("vina", 1, 0.8, 0.1, 2.5), _p("vina", 2, 3.0, float("nan"), 0.5)]
    assert R.pick(poses, "Q0") == 5.0
    assert R.pick(poses, "Q1") == 1.0                 # yalnız KITE
    assert R.pick(poses, "Q2") == 0.8                 # birleşik havuz, NaN düşer
    assert R.pick(poses, "Q3") == 3.0                 # en küçük tahmini RMSD
    assert R.pick([_p("vina", 1, 1.0, float("nan"))], "Q2") is None
    assert R.pick([_p("vina", 1, 1.0, 0.2)], "Q0") is None
    tie = [_p("kite", 1, 4.0, 0.5), _p("vina", 1, 1.0, 0.5)]
    assert R.pick(tie, "Q2") == 4.0                   # eşitlikte havuz sırası


def test_receptor_pdb(tune_ids, tmp_path):
    from kitedock import evalkit
    case = evalkit.load_case(tune_ids[0])
    out = R.receptor_pdb(case["receptor"], tmp_path / "r.pdb")
    lines = [l for l in out.read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
    src = [l for l in case["receptor"].read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
    assert 0 < len(lines) < len(src)
    assert all(l.split()[-1] != "H" and l[76:78].strip() for l in lines)
    heavy_src = [l for l in src if l[77:].strip() not in R.H_TYPES]
    assert [l[:54] for l in lines] == [l[:54] for l in heavy_src]


def test_sdf_roundtrip(tune_ids, tmp_path):
    from rdkit import Chem
    from kitedock import evalkit
    case = evalkit.load_case(tune_ids[0])
    ctx = evalkit.Context(case)
    mol = R.heavy_mol(ctx)
    text = (R.K3_STUDY / "runs" / tune_ids[0] / "s20260926" / "poses.pdbqt").read_text()
    blk = evalkit.pdbqt_models(text)[0]
    xyz = R.block_xyz(ctx, blk)
    R.write_sdf(mol, [xyz], ["a"], tmp_path / "p.sdf")
    m = next(iter(Chem.SDMolSupplier(str(tmp_path / "p.sdf"))))
    assert np.allclose(m.GetConformer().GetPositions(), xyz, atol=1e-3)
    assert ctx.rmsd(m.GetConformer().GetPositions()) == pytest.approx(evalkit.poses_rmsd(text, ctx)[0]["rmsd_A"],
                                                                         abs=1e-3)


def test_summarize_failures_in_denominator():
    ok = dict(status="ok", poses=[_p("kite", 1, 5.0, 0.9), _p("kite", 2, 1.0, 0.1), _p("vina", 1, 3.0, 0.5)])
    err = dict(status="error", poses=[_p("kite", 1, 1.0), _p("vina", 1, 1.0)])
    rows = {("a", 1): ok, ("a", 2): err}
    o = R.summarize([("a", 1), ("a", 2)], rows, 100, 1)
    assert o["top1"]["Q2"] == 0.5 and o["top1"]["Q0"] == 0.0 and o["top1"]["vina"] == 0.5
    assert o["top1"]["oracle14"] == 1.0
    assert o["paired"]["Q2-Q0"]["only_a"] == 1


@pytest.mark.skipif(not R.RP_PY.exists(), reason="rp_venv yok")
def test_case_job_one(tune_ids, tmp_path):
    rows = R.case_job(tune_ids[0], [20260926], tmp_path)
    assert rows[0]["status"] == "ok", rows[0].get("error")
    q = rows[0]["poses"]
    assert sum(p["src"] == "vina" for p in q) == 5 and 1 <= sum(p["src"] == "kite" for p in q) <= 9
    assert all(0.0 <= p["p_above"] <= 1.0 and np.isfinite(p["prmsd"]) for p in q)
