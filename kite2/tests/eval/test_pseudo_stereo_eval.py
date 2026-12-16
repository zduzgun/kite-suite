"""Onarılmış fosfat etiketleri değerlendiriciyle uyumlu mu (Plan 2 pilot bulgusu). Kristal ligand yalnız burada,
değerlendirici tarafında."""
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from kite2.engine import filters  # yalnız RDKit; torch gerektirmez
from kite2.eval.rmsd import mapped_rmsd

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "data/bench_f/inputs/8RAY"


def _read_query(path):
    """`kite2.engine.inputs.read_query` ile aynı kural (o modül torch içe aktarır)."""
    mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
    Chem.AssignStereochemistryFrom3D(mol)
    return Chem.RemoveHs(mol)


def _roundtrip(mol):
    """Motorun `poses.sdf` yazımı ve değerlendiricinin okuması gibi: SDF bloğu üzerinden; okumada stereo 3D
    koordinatlardan yeniden atanır."""
    return Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), removeHs=False)


def test_repaired_phosphate_pose_maps_in_evaluator():
    """Her etiketli fosfor için iki uç oksijen yer değiştirilir. Değerlendiricinin "Different chemistry" ile
    reddettiği en az bir merkez vardır (pilottaki `E_MAPPING`); onarımdan sonra her durumda eşleme yapılır."""
    q = _read_query(CASE / "docking_girdileri/query.sdf")
    ref = CASE / "kristal_ligand.sdf"
    base = q.GetConformer().GetPositions()
    labeled = [p for p in sorted(filters.pseudo_stereo_atoms(q)) if p in filters._stereo(q)[0]]
    assert labeled
    rejected = 0
    for p in labeled:
        xyz = base.copy()
        term = [nb.GetIdx() for nb in q.GetAtomWithIdx(p).GetNeighbors()
                if nb.GetSymbol() == "O" and nb.GetDegree() == 1][:2]
        xyz[term[0]], xyz[term[1]] = base[term[1]].copy(), base[term[0]].copy()
        flipped = filters.pose_mol(q, xyz, np.arange(q.GetNumAtoms()))
        try:
            mapped_rmsd(_roundtrip(flipped), ref)
        except ValueError as e:
            assert "Different chemistry" in str(e)
            rejected += 1
        repaired = filters.repair_pseudo_stereo(q, flipped)
        assert np.isfinite(mapped_rmsd(_roundtrip(repaired), ref))
    assert rejected >= 1
