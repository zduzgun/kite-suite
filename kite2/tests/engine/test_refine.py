"""Çakışma giderici yerel iyileştirme (Plan 3 Görev 2). Kristal ligand kullanılmaz."""
import numpy as np

import boltz_profile as bp
from kite2.engine import filters, inputs, refine


def _query(case="9RLY"):
    return inputs.read_query(inputs.from_case_dir(bp.INPUTS / case).query_sdf)


def _rec(xyz, elements):
    from rdkit import Chem
    t = Chem.GetPeriodicTable()
    z = [t.GetAtomicNumber(e) for e in elements]
    metal = np.array([e in ("Zn", "Mg", "Fe", "Na") for e in elements])
    return (np.asarray(xyz, dtype=float), np.array([t.GetRvdw(v) for v in z]),
            np.array([t.GetRcovalent(v) for v in z]), metal)


def test_clash_is_relieved_and_chemistry_kept():
    q = _query()
    xyz = q.GetConformer().GetPositions()
    pose = filters.pose_mol(q, xyz, np.arange(q.GetNumAtoms()))
    # Ligandın +x yüzündeki 6 ağır atomun 2,0 Å ötesinde birer karbon (tek taraflı cep duvarı): güçlü çakışma
    # (PoseBusters eşiği C-C için 2,55 Å). Ligand duvardan uzaklaşarak çakışmayı giderebilir.
    side = np.argsort(-xyz[:, 0])[:6]
    pts = [xyz[i] + np.array([2.0, 0.0, 0.0]) for i in side]
    rec = _rec(pts, ["C"] * len(pts))
    lvdw = np.full(len(xyz), 1.7)
    assert refine.min_ratio(xyz, lvdw, lvdw, rec) < 0.75
    out, info = refine.refine_clash(pose, rec)
    assert info["status"] == "ok" and info["ff"] in ("mmff94", "uff")
    assert info["min_ratio_before"] < 0.75 <= info["min_ratio_after"]
    assert info["rmsd_shift_A"] < 1.0
    assert filters.check(q, out) == (True, "ok")


def test_metal_coordination_not_pushed():
    q = _query()
    xyz = q.GetConformer().GetPositions()
    pose = filters.pose_mol(q, xyz, np.arange(q.GetNumAtoms()))
    o = [a.GetIdx() for a in q.GetAtoms() if a.GetSymbol() in ("O", "N")][0]
    c = xyz.mean(0)
    zn = xyz[o] + 2.05 * (xyz[o] - c) / np.linalg.norm(xyz[o] - c)
    out, info = refine.refine_clash(pose, _rec([zn], ["Zn"]))
    moved = np.linalg.norm(out.GetConformer().GetPositions()[o] - xyz[o])
    assert info["status"] == "ok" and moved < 0.3


def test_receptor_atoms_from_pdb():
    rec = refine.receptor_atoms(bp.INPUTS / "9RLY" / inputs.RECEPTOR_NAME)
    xyz, vdw, cov, metal = rec
    assert len(xyz) > 100 and len(vdw) == len(xyz) and not metal.all()
