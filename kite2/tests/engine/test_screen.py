"""Tarama kipi (Plan 2 Görev 7)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import boltz_profile as bp
from kite2.engine import inputs, screen

ROOT = Path(__file__).resolve().parents[2]


def test_split_ligands_multi_sdf(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    path = tmp_path / "ligs.sdf"
    w = Chem.SDWriter(str(path))
    for name, smi in (("aspirin", "CC(=O)Oc1ccccc1C(=O)O"), ("aspirin", "c1ccccc1O"), ("", "CCO"),
                      ("a/b c", "CCN")):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", name)
        w.write(m)
    w.close()
    items = screen.split_ligands(path, tmp_path / "out")
    assert [n for n, _ in items] == ["aspirin", "aspirin_2", "lig00003", "a_b_c"]
    for _, p in items:
        assert inputs.read_query(p).GetNumAtoms() > 0


def test_split_ligands_directory_keeps_bytes(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for i in ("9RLY", "8X46"):
        shutil.copy(bp.INPUTS / i / inputs.QUERY_NAME, src / f"{i}.sdf")
    items = screen.split_ligands(src, tmp_path / "out")
    assert [n for n, _ in items] == ["8X46", "9RLY"]
    for n, p in items:
        assert p.read_bytes() == (src / f"{n}.sdf").read_bytes()


def _env():
    return dict(os.environ, **bp.CHILD_ENV, PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'tools'}")


@pytest.mark.gpu
def test_screen_equals_single(tmp_path):
    """9PSQ reseptörü ve kutusu; ligandlar 9PSQ sorgusu ve iki başka dev vakasının sorgusu (yalnız teknik deneme)."""
    case = bp.INPUTS / "9PSQ"
    ligs = tmp_path / "ligs"
    ligs.mkdir()
    for i in ("9PSQ", "9RLY", "8X46"):
        assert i in bp.dev_ids()
        shutil.copy(bp.INPUTS / i / inputs.QUERY_NAME, ligs / f"{i}.sdf")
    cfg = dict(json.loads((ROOT / "configs/pilot_v0_inpaint.json").read_text()), recycling_steps=0,
               sampling_steps=50, diffusion_samples=2)
    cfg_path = tmp_path / "fast.json"
    cfg_path.write_text(json.dumps(cfg))
    base = [sys.executable, "-m", "kite2.engine.cli"]
    common = ["--receptor", str(case / inputs.RECEPTOR_NAME), "--box", str(case / inputs.BOX_NAME),
              "--config", str(cfg_path), "--seed", "20261201"]
    rc = subprocess.run(base + ["screen", "--ligands", str(ligs), "--out", str(tmp_path / "scr")] + common,
                        env=_env(), capture_output=True).returncode
    assert rc == 0
    rows = [json.loads(x) for x in (tmp_path / "scr" / screen.SUMMARY).read_text().splitlines()]
    print([(r.get("name"), r.get("status"), r.get("wall_s")) for r in rows])
    for name in ("9PSQ", "9RLY", "8X46"):
        single = tmp_path / f"single_{name}"
        rc1 = subprocess.run(base + ["dock", "--ligand", str(tmp_path / "scr" / name / "query.sdf"),
                                     "--out", str(single)] + common, env=_env(), capture_output=True).returncode
        a = json.loads((tmp_path / "scr" / name / "result.json").read_text())
        b = json.loads((single / "result.json").read_text())
        assert a["status"] == b["status"] and a["exit_code"] == rc1
        if a["status"] == "ok":
            assert (tmp_path / "scr" / name / "poses.sdf").read_bytes() == (single / "poses.sdf").read_bytes()
