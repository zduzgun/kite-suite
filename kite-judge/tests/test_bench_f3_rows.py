"""Synthetic Addendum 8 contracts; no benchmark scientific values are read."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from bench_f import f3_rows as R


def order(arm, h2, h1):
    return np.argsort(-np.asarray(h2 if arm == "h2" else h1), kind="stable")


def features():
    return [dict(pool_index=i, src="kite" if i < 2 else "vina", engine_rank=i+1 if i < 2 else i-1,
                 h1_prob=v, h2_score=w) for i, (v, w) in enumerate([(0.2, 1), (0.8, 3), (0.8, 2)])]


def test_selection_gate_t_rank_and_ties():
    assert R.selection(features(), order) == dict(h0=0, vina=2, h1=1, h2=1)


def test_original_pool_inverts_ranked_order():
    assert R.original_pool(["second", "third", "first"], [1, 2, 0]) == ["first", "second", "third"]
    with pytest.raises(RuntimeError):
        R.original_pool([1, 2], [1, 1])


def test_pool_selection_tie_lowest_original_index():
    records = [dict(pool_index=2, CNNscore=0.9), dict(pool_index=1, CNNscore=0.9), dict(pool_index=0, CNNscore=0.1)]
    assert R.pool_pick(records, 3) == (1, 0.9)
    with pytest.raises(RuntimeError):
        R.pool_pick(records[:2], 3)


@pytest.mark.parametrize("code", ["E_PDB_FORMAT", "E_QUERY_MACROCYCLE_SCOPE", "E_ENGINE_REJECTED"])
def test_preparation_failure_for_every_arm_and_seed(code):
    for seed in R.SEEDS:
        rows = R.failure_rows("AAAA", seed, code)
        assert len(rows) == 7
        assert all(r["status"] == code and r["rmsd"] is None and r["pb_valid"] is False and r["score"] is None for r in rows)


def test_rows_validator_counts_only_and_duplicate_rejection(tmp_path):
    path = tmp_path / "rows.jsonl"
    rows = [r for s in R.SEEDS for r in R.failure_rows("AAAA", s, "E_PDB_FORMAT")]
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    receipt = R.validate(path, ["AAAA"])
    assert receipt["n_rows"] == 21
    assert receipt["rows_per_arm"] == dict.fromkeys(R.ARMS, 3)
    assert not {"rmsd", "pb_valid", "score", "success", "rate"} & receipt.keys()
    with path.open("a") as f:
        f.write(json.dumps(rows[0])+"\n")
    with pytest.raises(RuntimeError, match="E_ROW_KEY"):
        R.validate(path, ["AAAA"])


def test_rows_validator_missing_schema_status(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(R.failure_rows("AAAA", R.SEEDS[0], "bad")[0])+"\n")
    with pytest.raises(RuntimeError, match="E_ROW_STATUS"):
        R.validate(path, ["AAAA"])
    path.write_text("{}\n")
    with pytest.raises(RuntimeError, match="E_ROW_FIELDS"):
        R.validate(path, ["AAAA"])
    path.write_text("")
    with pytest.raises(RuntimeError, match="E_ROW_COVERAGE"):
        R.validate(path, ["AAAA"])


def molecule(smiles="CCO"):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    return mol


def test_evalkit_receptor_frame_no_fit_and_symmetry(tmp_path):
    mol = molecule()
    reference = tmp_path / "reference.sdf"
    writer = Chem.SDWriter(str(reference)); writer.write(mol); writer.close()
    assert R.mapped_rmsd(mol, reference) == pytest.approx(0, abs=1e-3)
    moved = Chem.Mol(mol)
    conf = moved.GetConformer()
    for i in range(moved.GetNumAtoms()):
        p = conf.GetAtomPosition(i); p.x += 3; conf.SetAtomPosition(i, p)
    assert R.mapped_rmsd(moved, reference) == pytest.approx(3, abs=1e-3)
    with pytest.raises(ValueError):
        R.mapped_rmsd(molecule("CCN"), reference)


def test_mapping_failure_is_null_with_reason(monkeypatch):
    def fail(*args):
        raise ValueError("private")
    monkeypatch.setattr(R, "mapped_rmsd", fail)
    assert R.pose_result(molecule(), "ref", "rec") == ("E_MAPPING", None, False, "private")
    assert R.pose_result(None, "ref", "rec") == ("E_MAPPING", None, False, "SDF_LOAD_FAILED")


def test_posebusters_no_true_reference_and_no_value_print(monkeypatch, capsys):
    class Table:
        columns = ["one", "two"]
        def __len__(self): return 1
        def fillna(self, value): return self
        def astype(self, typ): return self
        def to_numpy(self): return np.array([[True, True]])
    class FakePB:
        def bust(self, **kwargs):
            assert kwargs["mol_true"] is None and kwargs["full_report"] is False
            assert kwargs["mol_cond"] == Path("receptor.pdb")
            return Table()
    monkeypatch.setattr(R, "PB", FakePB(), raising=False)
    monkeypatch.setattr(R, "mapped_rmsd", lambda *args: 9.876)
    assert R.pose_result(molecule(), "ref", "receptor.pdb") == ("ok", 9.876, True, None)
    assert capsys.readouterr().out == ""


def test_known_kite_failure_keeps_gnina_own_arm(tmp_path, monkeypatch):
    mol = molecule(); mol.SetProp("CNNscore", "0.42")
    sdf = tmp_path / "out.sdf"
    w = Chem.SDWriter(str(sdf)); w.write(mol); w.close()
    monkeypatch.setattr(R, "pose_result", lambda *args: ("ok", 4.5, True, None))
    task = dict(pdb_id="21ZF", seed=20261203, failure=None, gnina_status="OK", gnina_sdf=str(sdf),
                kite_failure="E_KITE_FAILED", reference="ref", receptor="rec")
    rows, reasons = R.task_rows(task)
    assert len(rows) == 7 and not reasons
    assert next(r for r in rows if r["arm"] == "gnina")["status"] == "ok"
    assert all(r["status"] == "E_KITE_FAILED" for r in rows if r["arm"] != "gnina")


def test_complete_synthetic_task_pool_mapping_selection_and_ceiling(tmp_path, monkeypatch):
    feats = features()
    for f, score in zip(feats, [-1, -2, -3]):
        f.update(chemplp_total=score, vina_total=score)
    source = tmp_path / "source"; source.mkdir()
    with (source / "features.tsv").open("w") as f:
        w = csv.DictWriter(f, delimiter="\t", fieldnames=list(feats[0])); w.writeheader(); w.writerows(feats)
    pool = []
    for index, f in enumerate(feats):
        mol = molecule(); mol.SetProp("KITE_JUDGE_SOURCE", f["src"])
        mol.SetProp("KITE_JUDGE_ENGINE_RANK", str(f["engine_rank"]))
        mol.SetProp("TEST_INDEX", str(index)); pool.append(mol)
    w = Chem.SDWriter(str(source / "ranked_poses.sdf"))
    for i in [1, 2, 0]: w.write(pool[i])
    w.close()
    g = Chem.Mol(pool[0]); g.SetProp("CNNscore", "0.123")
    w = Chem.SDWriter(str(tmp_path / "out.sdf")); w.write(g); w.close()
    with (tmp_path / "pool.tsv").open("w") as f:
        f.write("pool_index\tCNNscore\n2\t0.9\n0\t0.9\n1\t0.1\n")
    monkeypatch.setattr(R, "ORDER", order, raising=False)
    monkeypatch.setattr(R, "pose_result", lambda m, *args: ("ok", int(m.GetProp("TEST_INDEX"))+1., True, None))
    monkeypatch.setattr(R, "mapped_rmsd", lambda m, *args: int(m.GetProp("TEST_INDEX"))+1.)
    task = dict(pdb_id="AAAA", seed=R.SEEDS[0], failure=None, gnina_status="OK", gnina_sdf=str(tmp_path/"out.sdf"),
                kite_failure=None, reference="ref", receptor="rec", kite_source=str(source),
                pool_tsv=str(tmp_path/"pool.tsv"), metadata=dict(count=3, order=[1, 2, 0]))
    rows, reasons = R.task_rows(task)
    selected = {r["arm"]:r for r in rows}
    assert not reasons and set(selected) == set(R.ARMS)
    assert selected["h0"]["rmsd"] == 1 and selected["h1"]["rmsd"] == 2
    assert selected["h2"]["rmsd"] == 2 and selected["vina"]["rmsd"] == 3
    assert selected["gnina_pool"]["rmsd"] == 1 and selected["ceiling"]["rmsd"] == 1
    assert selected["ceiling"]["score"] is None and selected["gnina"]["score"] == 0.123


def test_actual_frozen_arm_order_matches_gate_t():
    import sys
    sys.path.insert(0, str(R.ROOT/"package"))
    from kite_judge.dock_pipeline import arm_order
    assert R.selection(features(), arm_order) == dict(h0=0, vina=2, h1=1, h2=1)


def test_hash_check_and_exclusive_output(tmp_path):
    path = tmp_path / "x.json"
    R.save_new(path, {"n": 1})
    R.verify(path, R.sha(path))
    with pytest.raises(FileExistsError):
        R.save_new(path, {})
    with pytest.raises(RuntimeError, match="E_HASH"):
        R.verify(path, "0"*64)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_selector_rejected(bad):
    with pytest.raises(ValueError, match="E_NONFINITE_SELECTOR"):
        R.finite(bad)
    assert R.optional_score(bad) is None


def write_synthetic_reference(tmp_path, mol):
    path = tmp_path / "reference.sdf"
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return path


def imine_pose():
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    mol = Chem.MolFromSmiles("[H]/N=C(/C)CC", parser)
    AllChem.EmbedMolecule(mol, randomSeed=17)
    return mol


def test_noh_normal_targets_and_rmsd_identical_to_evalkit(tmp_path):
    from bench_f.f3_mapping import mapping_targets_noh
    from kitedock import evalkit
    mol = molecule("CCO")
    reference = write_synthetic_reference(tmp_path, mol)
    expected = evalkit.mapping_targets(mol, reference)
    np.testing.assert_array_equal(mapping_targets_noh(mol, reference), expected)
    ctx = object.__new__(evalkit.Context)
    ctx.targets = expected
    assert R.mapped_rmsd(mol, reference) == ctx.rmsd(Chem.RemoveHs(mol).GetConformer().GetPositions())


def test_noh_imine_representation_maps_old_raises(tmp_path):
    from bench_f.f3_mapping import mapping_targets_noh, strip_hydrogens
    from kitedock import evalkit
    mol = imine_pose()
    reference = write_synthetic_reference(tmp_path, strip_hydrogens(mol))
    assert Chem.RemoveHs(mol).GetNumAtoms() == strip_hydrogens(mol).GetNumAtoms() + 1
    with pytest.raises(ValueError, match="Different chemistry"):
        evalkit.mapping_targets(mol, reference)
    targets = mapping_targets_noh(mol, reference)
    assert targets.shape[1:] == (strip_hydrogens(mol).GetNumAtoms(), 3)
    assert R.mapped_rmsd(mol, reference) == pytest.approx(0, abs=1e-3)


def test_noh_different_heavy_graph_still_rejected(tmp_path):
    from bench_f.f3_mapping import mapping_targets_noh
    reference = write_synthetic_reference(tmp_path, molecule("CCO"))
    with pytest.raises(ValueError, match="Different chemistry"):
        mapping_targets_noh(molecule("CCN"), reference)


def test_noh_heavy_stereo_inversion_still_rejected(tmp_path):
    from bench_f.f3_mapping import mapping_targets_noh
    reference = write_synthetic_reference(tmp_path, molecule("F[C@H](Cl)Br"))
    with pytest.raises(ValueError, match="Different chemistry"):
        mapping_targets_noh(molecule("F[C@@H](Cl)Br"), reference)


def test_noh_positions_use_stripped_query_order_no_fit(tmp_path):
    from bench_f.f3_mapping import strip_hydrogens
    mol = imine_pose()
    mol = Chem.RenumberAtoms(mol, list(reversed(range(mol.GetNumAtoms()))))
    reference = write_synthetic_reference(tmp_path, strip_hydrogens(mol))
    query = strip_hydrogens(mol)
    np.testing.assert_array_equal(strip_hydrogens(query).GetConformer().GetPositions(),
                                  query.GetConformer().GetPositions())
    moved = Chem.Mol(mol)
    conf = moved.GetConformer()
    for i in range(moved.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        p.x += 3
        conf.SetAtomPosition(i, p)
    assert R.mapped_rmsd(moved, reference) == pytest.approx(3, abs=1e-3)


def test_noh_symmetry_limit_kept(tmp_path):
    from bench_f.f3_mapping import mapping_targets_noh
    # Eight equivalent disconnected atoms have more than 4096 matches.
    mol = molecule("[Na+].[Na+].[Na+].[Na+].[Na+].[Na+].[Na+].[Na+]")
    reference = write_synthetic_reference(tmp_path, mol)
    with pytest.raises(ValueError, match="Incomplete symmetry enumeration"):
        mapping_targets_noh(mol, reference)
