from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from kite2.eval.rmsd import mapped_rmsd

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "data/bench_f/inputs"
REF = CASES / "10GW/kristal_ligand.sdf"


def read_sdf(path):
    with Path(path).open("rb") as f:
        return next(Chem.ForwardSDMolSupplier(f, removeHs=False))


def shifted(mol, dx):
    mol = Chem.Mol(mol)
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + dx, p.y, p.z))
    return mol


def test_mapped_rmsd_self_is_zero():
    assert mapped_rmsd(read_sdf(REF), REF) < 1e-9


def test_mapped_rmsd_translation():
    assert abs(mapped_rmsd(shifted(read_sdf(REF), 1.0), REF) - 1.0) < 1e-9


def test_mapped_rmsd_symmetry_swap_is_zero(tmp_path):
    # Graf düzeyinde gerçekten simetrik: CF3'ün iki F'si ve para-ikameli halkanın çevrilmesi.
    mol = Chem.AddHs(Chem.MolFromSmiles("FC(F)(F)c1ccc(Cl)cc1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    ref = tmp_path / "ref.sdf"
    with Chem.SDWriter(str(ref)) as w:
        w.write(mol)
    mol = read_sdf(ref)  # SDF 4 ondalık basamak: poz da aynı hassasiyetteki koordinatlardan kurulur
    heavy = {a.GetIdx(): a for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    o1, o2 = [i for i, a in heavy.items() if a.GetSymbol() == "F"][:2]
    ipso = next(i for i, a in heavy.items() if a.GetIsAromatic() and
                any(n.GetSymbol() == "C" and not n.GetIsAromatic() for n in a.GetNeighbors()))
    ortho = [n.GetIdx() for n in mol.GetAtomWithIdx(ipso).GetNeighbors() if n.GetIsAromatic()]
    meta = [next(m.GetIdx() for m in mol.GetAtomWithIdx(o).GetNeighbors()
                 if m.GetIsAromatic() and m.GetIdx() != ipso) for o in ortho]
    pos = mol.GetConformer().GetPositions()
    swapped = Chem.Mol(mol)
    conf = swapped.GetConformer()
    for a, b in ((o1, o2), tuple(ortho), tuple(meta)):
        conf.SetAtomPosition(a, Point3D(*pos[b]))
        conf.SetAtomPosition(b, Point3D(*pos[a]))
    assert mapped_rmsd(swapped, ref) < 1e-6


def test_mapped_rmsd_matches_legacy_on_hydrogen_variant():
    from legacy_eval import evalkit
    from legacy_eval.f3_mapping import mapping_targets_noh, strip_hydrogens

    pose = Chem.AddHs(read_sdf(REF), addCoords=True)
    query = strip_hydrogens(pose)
    ctx = object.__new__(evalkit.Context)
    ctx.targets = mapping_targets_noh(query, REF)
    expected = ctx.rmsd(query.GetConformer().GetPositions())
    assert mapped_rmsd(pose, REF) == expected


def test_mapped_rmsd_different_chemistry_raises():
    other = read_sdf(CASES / "10HA/kristal_ligand.sdf")
    with pytest.raises(ValueError, match="Different chemistry"):
        mapped_rmsd(other, REF)
