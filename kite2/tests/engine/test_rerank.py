"""Plan 3B Görev 4: motorda ChemPLP yeniden sıralaması (CPU). Kristal ligand yalnız teknik poz kaynağı olarak okunur."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import boltz_profile as bp
from kite2.engine import filters, inputs, refine, rerank, writer
from kite2.engine.config import EngineConfig
from kite2.engine.driver import EngineError

CASE = "8BHG"  # dev vakası (ayar alt kümesi)


def _poses(case=CASE):
    """Teknik pozlar: kristal pozu, iki ters çevrilmiş hali ve küçük gürültülü bir kopyası (sorgu atom sırasında)."""
    from rdkit import Chem
    from kite2.score.rescore import flip_candidates
    inp = inputs.from_case_dir(bp.INPUTS / case)
    q = inputs.read_query(inp.query_sdf)
    x = Chem.RemoveHs(next(Chem.SDMolSupplier(str(bp.INPUTS / case / "kristal_ligand.sdf"), removeHs=False)))
    m = x.GetSubstructMatch(q, useChirality=True)
    heavy = x.GetConformer().GetPositions()[list(m)]
    rng = np.random.default_rng(11)
    sets = [heavy] + flip_candidates(heavy)[:2] + [heavy + rng.normal(0, 0.3, heavy.shape)]
    order = np.arange(q.GetNumAtoms())
    return inp, q, [(s, filters.pose_mol(q, xyz, order)) for s, xyz in enumerate(sets)]


def test_config_rescore_values():
    assert EngineConfig().rescore == "none"
    assert EngineConfig(rescore="chemplp_flip").rescore == "chemplp_flip"
    with pytest.raises(EngineError):
        EngineConfig(rescore="vina")


def test_with_prep_finds_bench_f_files(tmp_path):
    inp = inputs.from_case_dir(bp.INPUTS / CASE)
    assert inp.receptor_pdbqt.name == "receptor.pdbqt" and inp.query_pdbqt.name == "query.pdbqt"
    lonely = inputs.CaseInputs(inp.receptor_pdb, inp.box_json, tmp_path / "query.sdf")
    got = inputs.with_prep(lonely)
    assert got.receptor_pdbqt == inp.receptor_pdbqt and got.query_pdbqt is None


def test_engine_rerank_equals_offline_f2c(tmp_path):
    """Motorun seçimi `tools/rescore_offline.py` F2c seçimiyle aynı (aynı SDF pozlarından)."""
    from rdkit import Chem
    import rescore_offline
    inp, q, poses = _poses()
    writer.write_poses(tmp_path, [(m, {"KITE2_SAMPLE": s}) for s, m in poses], {})
    read = [m for m in Chem.SDMolSupplier(str(tmp_path / writer.POSES), removeHs=False)]
    ranked, info = rerank.chemplp_flip(q, inp, [(int(m.GetProp("KITE2_SAMPLE")), m) for m in read],
                                       refine.receptor_atoms(inp.receptor_pdb))
    _, picks, _ = rescore_offline.rescore_case(tmp_path, bp.INPUTS / CASE)
    off = picks["F2c"]
    assert (info["chosen"]["sample"], info["chosen"]["kind"]) == (off["sample"], off["kind"].replace("+clash", ""))
    assert np.array_equal(ranked[0][1].GetConformer().GetPositions(), off["mol"].GetConformer().GetPositions())
    assert info["pool_size"] > 0 and len({s for s, _, _ in ranked}) == len(ranked)


def test_rerank_without_receptor_pdbqt_is_input_error():
    inp, q, poses = _poses()
    with pytest.raises(EngineError) as e:
        rerank.chemplp_flip(q, replace(inp, receptor_pdbqt=None), poses, refine.receptor_atoms(inp.receptor_pdb))
    assert e.value.code == rerank.E_RESCORE_INPUT


def test_rerank_without_query_pdbqt_uses_sdf_tree():
    inp, q, poses = _poses()
    ranked, info = rerank.chemplp_flip(q, replace(inp, query_pdbqt=None), poses,
                                       refine.receptor_atoms(inp.receptor_pdb))
    assert np.isfinite(info["chosen"]["chemplp"]) and ranked
    ok, reason = filters.check(q, ranked[0][1])
    assert ok, reason


def test_polish_parallel_equals_serial(monkeypatch):
    """Hız (23.11.2026): fork havuzlu cila, seri cilayla bayt düzeyinde aynı seçimi ve havuzu verir."""
    inp, q, poses = _poses()
    rec = refine.receptor_atoms(inp.receptor_pdb)
    monkeypatch.setenv(rerank.ENV_WORKERS, "1")
    ranked1, info1 = rerank.chemplp_flip(q, inp, poses, rec)
    monkeypatch.setenv(rerank.ENV_WORKERS, "4")
    ranked4, info4 = rerank.chemplp_flip(q, inp, poses, rec)
    assert info1["polish_workers"] == 1 and info4["polish_workers"] == 4
    assert info1["chosen"] == info4["chosen"] and info1["pool_size"] == info4["pool_size"]
    assert info1["per_sample"] == info4["per_sample"]
    assert [(s, p) for s, _, p in ranked1] == [(s, p) for s, _, p in ranked4]
    for (_, m1, _), (_, m4, _) in zip(ranked1, ranked4):
        assert np.array_equal(m1.GetConformer().GetPositions(), m4.GetConformer().GetPositions())


def test_polish_all_falls_back_to_serial_on_pool_error(monkeypatch):
    class Scorer:
        def polish(self, x):
            return {"v": x}

    monkeypatch.setattr(rerank, "POOL_TIMEOUT_S", -1.0)  # havuz süresi doldu gibi davranır
    got, w = rerank.polish_all(Scorer(), list(range(8)), workers=4)
    assert w == 1 and [g["v"] for g in got] == list(range(8))


def test_worker_count_rules(monkeypatch):
    monkeypatch.delenv(rerank.ENV_WORKERS, raising=False)
    assert rerank.worker_count(3, workers=16) == 3 and rerank.worker_count(100, workers=0) == 1
    monkeypatch.setenv(rerank.ENV_WORKERS, "5")
    assert rerank.worker_count(100) == 5
