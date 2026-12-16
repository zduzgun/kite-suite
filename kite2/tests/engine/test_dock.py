"""Süzgeç, sıralama, çıktı ve tek görev CLI (Plan 2 Görev 6). Kristal ligand kullanılmaz."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import boltz_profile as bp
from kite2.engine import dock, filters, inputs, rank
from kite2.engine.config import EngineConfig, load_config

ROOT = Path(__file__).resolve().parents[2]
SMILES = "C/C=C/[C@H](O)[C@@H](N)C"


def _query(tmp_path, smiles=SMILES):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    path = tmp_path / "q.sdf"
    Chem.MolToMolFile(mol, str(path))
    return inputs.read_query(path)


def _coords_of_isomer(query, smiles):
    """Başka bir stereoizomerin 3D koordinatları, sorgu atom sırasıyla."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    iso = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(iso, randomSeed=5)
    iso = Chem.RemoveHs(iso)
    match = iso.GetSubstructMatch(query, useChirality=False)
    assert len(match) == query.GetNumAtoms()
    pos = iso.GetConformer().GetPositions()
    return np.array([pos[match[i]] for i in range(query.GetNumAtoms())])


def _pose(query, xyz):
    return filters.pose_mol(query, xyz, np.arange(query.GetNumAtoms()))


def test_stereo_filter_cases(tmp_path):
    q = _query(tmp_path)
    xyz = q.GetConformer().GetPositions()
    assert filters.check(q, _pose(q, xyz)) == (True, "ok")
    mirror = xyz * np.array([-1.0, 1.0, 1.0])
    assert filters.check(q, _pose(q, mirror)) == (False, "chirality")
    one_center = _coords_of_isomer(q, "C/C=C/[C@@H](O)[C@@H](N)C")
    assert filters.check(q, _pose(q, one_center)) == (False, "chirality")
    ez = _coords_of_isomer(q, "C/C=C\\[C@H](O)[C@@H](N)C")
    assert filters.check(q, _pose(q, ez)) == (False, "double_bond_stereo")
    flat = _query(tmp_path, "Oc1ccccc1C(=O)N")
    assert filters.check(flat, _pose(flat, flat.GetConformer().GetPositions())) == (True, "ok")


def test_phosphate_pseudo_stereo_is_repaired():
    """8RAY (ATP): bir fosfatın iki uç oksijeninin yeri değişince fosfor etiketi ters döner; süzgeç bunu reddeder,
    onarım (oksijen koordinatlarının geri yer değişimi) sonrası poz kabul edilir ve bütün etiketler sorguyla
    aynıdır. Ayna görüntüsü (şeker merkezleri ters) onarımdan sonra da reddedilir."""
    case = inputs.from_case_dir(bp.INPUTS / "8RAY")
    q = inputs.read_query(case.query_sdf)
    xyz = q.GetConformer().GetPositions().copy()
    pseudo = filters.pseudo_stereo_atoms(q)
    assert len(pseudo) >= 3 and all(q.GetAtomWithIdx(i).GetSymbol() == "P" for i in pseudo)
    p = sorted(pseudo)[0]
    term = [nb.GetIdx() for nb in q.GetAtomWithIdx(p).GetNeighbors()
            if nb.GetSymbol() == "O" and nb.GetDegree() == 1][:2]
    swapped = xyz.copy()
    swapped[term[0]], swapped[term[1]] = xyz[term[1]].copy(), xyz[term[0]].copy()
    assert filters.check(q, _pose(q, xyz)) == (True, "ok")
    assert filters.check(q, _pose(q, swapped)) == (False, "chirality")
    repaired = filters.repair_pseudo_stereo(q, _pose(q, swapped))
    assert filters.check(q, repaired) == (True, "ok")
    assert np.allclose(repaired.GetConformer().GetPositions(), xyz)
    mirror = filters.repair_pseudo_stereo(q, _pose(q, xyz * np.array([-1.0, 1.0, 1.0])))
    assert filters.check(q, mirror) == (False, "chirality")


def test_pose_sdf_is_readable_for_nh_heterocycle(tmp_path):
    """Pilot hatası: aromatik bağ tipiyle yazılan `[nH]` içeren poz geri okunamıyordu."""
    from rdkit import Chem
    from kite2.engine import writer
    case = inputs.from_case_dir(bp.INPUTS / "9WOI")
    q = inputs.read_query(case.query_sdf)
    pose = _pose(q, q.GetConformer().GetPositions())
    path = writer.write_poses(tmp_path, [(pose, {"KITE2_SAMPLE": 0})], {"KITE2_SEED": 1})
    back = next(iter(Chem.SDMolSupplier(str(path), removeHs=False)))
    assert back is not None and Chem.MolToSmiles(back) == Chem.MolToSmiles(q)


def test_connectivity_filter(tmp_path):
    q = _query(tmp_path)
    xyz = q.GetConformer().GetPositions().copy()
    # Terminal C0'ı bağlı olduğu atomdan 3 Å uzağa taşı.
    nb = q.GetAtomWithIdx(0).GetNeighbors()[0].GetIdx()
    v = xyz[0] - xyz[nb]
    xyz[0] = xyz[nb] + 3.0 * v / np.linalg.norm(v)
    assert filters.check(q, _pose(q, xyz)) == (False, "connectivity")


def test_pose_mol_uses_atom_order(tmp_path):
    q = _query(tmp_path)
    xyz = q.GetConformer().GetPositions()
    perm = np.random.default_rng(0).permutation(q.GetNumAtoms())
    pose = filters.pose_mol(q, xyz[perm], perm)
    assert np.allclose(pose.GetConformer().GetPositions(), xyz)


def test_rank_order():
    scores = [{"confidence_score": 0.5}, {"confidence_score": 0.9}, {"confidence_score": 0.9},
              {"confidence_score": 0.1}]
    assert rank.order(scores, [0, 1, 2, 3], "confidence_score") == [1, 2, 0, 3]
    assert rank.order(scores, [0, 3], "confidence_score") == [0, 3]
    with pytest.raises(ValueError):
        rank.order(scores, [0], "unknown")


def test_exit_codes():
    assert dock.exit_code("ok") == 0
    assert dock.exit_code("E_INPUT_MISSING") == 2 and dock.exit_code("E_LIGAND_TOO_LARGE") == 2
    assert dock.exit_code("E_NO_VALID_SAMPLE") == 3 and dock.exit_code("E_OOM") == 4
    assert dock.exit_code("E_FEATURIZE") == 5 and dock.exit_code("E_INTERNAL") == 5


def test_pilot_configs_load():
    a = load_config(ROOT / "configs/pilot_v0_inpaint.json")
    b = load_config(ROOT / "configs/pilot_v0_free.json")
    assert a.mode == "inpaint" and b.mode == "free_kabsch" and a.diffusion_samples == 5
    assert {k: v for k, v in a.__dict__.items() if k != "mode"} == {k: v for k, v in b.__dict__.items() if k != "mode"}


def test_no_silent_fallback(tmp_path, monkeypatch):
    from kite2.engine import base, featurize
    from kite2.engine.driver import EngineError

    def broken(*a, **k):
        raise EngineError("E_FEATURIZE: sahte hata")

    monkeypatch.setattr(featurize, "featurize", broken)
    monkeypatch.setattr(base, "verify_boltz_base", lambda: None)
    case = inputs.from_case_dir(bp.INPUTS / "9PSQ")
    out = tmp_path / "out"
    out.mkdir()
    (out / "poses.sdf").write_text("eski", encoding="utf-8")
    rc = dock.run_dock(case, EngineConfig(), 20261201, out, model=object())
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert rc == 5 and res["status"] == "E_FEATURIZE" and res["exit_code"] == 5
    assert not (out / "poses.sdf").exists()


def test_cli_missing_input(tmp_path):
    from kite2.engine import cli
    rc = cli.main(["dock", "--receptor", str(tmp_path / "x.pdb"), "--box", str(tmp_path / "b.json"),
                   "--ligand", str(tmp_path / "q.sdf"), "--config", str(ROOT / "configs/pilot_v0_inpaint.json"),
                   "--seed", "1", "--out", str(tmp_path / "o")])
    res = json.loads((tmp_path / "o/result.json").read_text(encoding="utf-8"))
    assert rc == 2 and res["status"] == "E_INPUT_MISSING"


def _cli(case_dir: Path, config: Path, out: Path, seed=20261201) -> int:
    env = dict(os.environ, **bp.CHILD_ENV, PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'tools'}")
    cmd = [sys.executable, "-m", "kite2.engine.cli", "dock", "--receptor", str(case_dir / inputs.RECEPTOR_NAME),
           "--box", str(case_dir / inputs.BOX_NAME), "--ligand", str(case_dir / inputs.QUERY_NAME),
           "--config", str(config), "--seed", str(seed), "--out", str(out)]
    return subprocess.run(cmd, env=env, capture_output=True).returncode


@pytest.mark.gpu
def test_cli_determinism(tmp_path):
    case = bp.INPUTS / "9PSQ"
    cfg = ROOT / "configs/pilot_v0_inpaint.json"
    assert _cli(case, cfg, tmp_path / "a") == 0
    assert _cli(case, cfg, tmp_path / "b") == 0
    a, b = (tmp_path / "a/poses.sdf").read_bytes(), (tmp_path / "b/poses.sdf").read_bytes()
    res = json.loads((tmp_path / "a/result.json").read_text(encoding="utf-8"))
    print("n_valid", res["n_valid"], "timings", res["timings_s"], "wall_in_process", res["wall_s_in_process"],
          "filters", [s["filter"] for s in res["samples"]])
    assert a == b


@pytest.mark.gpu
def test_dock_modes_smoke(tmp_path):
    """Serbest kip ve kiral yönlendirme kod yolları gerçek modelde çalışır (hızlı ayar)."""
    case = bp.INPUTS / "9RLY"
    for name, extra in (("free", {"mode": "free_kabsch"}), ("chiral", {"guidance": "chiral"}),
                        ("physical_refine", {"guidance": "physical", "refine": "clash"})):
        cfg = dict(json.loads((ROOT / "configs/pilot_v0_inpaint.json").read_text()), recycling_steps=0,
                   sampling_steps=50, diffusion_samples=2, **extra)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(cfg))
        rc = _cli(case, path, tmp_path / name)
        res = json.loads((tmp_path / name / "result.json").read_text(encoding="utf-8"))
        print(name, rc, res["status"], [(s["filter"], s.get("pocket_ca_rmsd"), s.get("ligand_centroid_box_dist"))
                                         for s in res.get("samples", [])])
        assert rc in (0, 3) and res["status"] in ("ok", "E_NO_VALID_SAMPLE"), res.get("error")


@pytest.mark.gpu
def test_rescore_smoke_and_determinism(tmp_path):
    """Plan 3B: `rescore="chemplp_flip"` gerçek modelde çalışır, hazırlık dosyalarını bulur ve aynı tohumla
    `poses.sdf` bayt olarak aynıdır (hızlı ayar, 9PSQ)."""
    case = bp.INPUTS / "9PSQ"
    cfg = dict(json.loads((ROOT / "configs/pilot_v0_inpaint.json").read_text()), recycling_steps=0,
               sampling_steps=50, diffusion_samples=3, guidance="physical", pocket_condition=True,
               rescore="chemplp_flip")
    path = tmp_path / "rescore.json"
    path.write_text(json.dumps(cfg))
    assert _cli(case, path, tmp_path / "a") == 0
    assert _cli(case, path, tmp_path / "b") == 0
    res = json.loads((tmp_path / "a/result.json").read_text(encoding="utf-8"))
    print("rescore", {k: res["rescore"][k] for k in ("chosen", "pool_size", "setup_s", "total_s")},
          "timings", res["timings_s"], "wall_in_process", res["wall_s_in_process"])
    assert res["rescore"]["method"] == "chemplp_flip" and res["inputs"]["receptor_pdbqt"].endswith("receptor.pdbqt")
    assert res["top1_sample"] == res["rescore"]["chosen"]["sample"]
    assert (tmp_path / "a/poses.sdf").read_bytes() == (tmp_path / "b/poses.sdf").read_bytes()


def test_skip_confidence_config_and_sha():
    """Hız (23.11.2026): skip_confidence yalnız chemplp_flip ile; varsayılan (kapalı) config_sha'yı değiştirmez."""
    from kite2.engine.config import config_sha
    from kite2.engine.driver import EngineError
    v1 = load_config(ROOT / "configs/kite2_v1.json")
    assert v1.skip_confidence is False and config_sha(v1).startswith("c3f959b7")
    fast = EngineConfig(**{**v1.__dict__, "skip_confidence": True})
    assert config_sha(fast) != config_sha(v1)
    with pytest.raises(EngineError):
        EngineConfig(skip_confidence=True)  # rescore none


def test_sample_scores_without_confidence():
    import torch
    out = {"coords": torch.zeros(3, 4, 3)}
    assert rank.sample_scores(out, [0]) == [{}, {}, {}]


def test_matmul_precision_config_sha_and_context():
    """TF32 ön kaydı (23.11.2026): matmul_precision varsayılanda config_sha'ya girmez; geçerli değerler; bağlam geri alınır."""
    import torch
    from kite2.engine import driver
    from kite2.engine.config import config_sha
    from kite2.engine.driver import EngineError
    v1 = load_config(ROOT / "configs/kite2_v1.json")
    assert v1.matmul_precision == "highest" and config_sha(v1).startswith("c3f959b7")
    tf32 = EngineConfig(**{**v1.__dict__, "matmul_precision": "high"})
    assert config_sha(tf32) != config_sha(v1)
    with pytest.raises(EngineError):
        EngineConfig(matmul_precision="medium")
    before = torch.get_float32_matmul_precision()
    with driver.matmul_precision("highest"):
        assert torch.get_float32_matmul_precision() == before
    with driver.matmul_precision("high"):
        assert torch.get_float32_matmul_precision() == "high"
    assert torch.get_float32_matmul_precision() == before
