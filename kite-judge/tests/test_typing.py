"""Görev 3: ChemPLP atom tipleme (Korb 2009 Tablo 1), ligand ve reseptör."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.receptor import METAL_H_CUTOFF, Receptor
from kitedock.typing import ACCEPTOR, DONACC, DONOR, METAL, NONPOLAR, ligand_types


def typed(smi):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))  # ağır atom indeksleri SMILES sırasıyla aynı
    return mol, ligand_types(mol)


@pytest.mark.parametrize("smi,idx,expected,charge", [
    ("CC(=O)OC", 3, NONPOLAR, 0),      # ester -O-
    ("CC(=O)OC", 2, ACCEPTOR, 0),      # karbonil O
    ("COC", 1, ACCEPTOR, 0),           # eter O
    ("CCO", 2, DONACC, 0),             # hidroksil
    ("CC(=O)NC", 3, DONOR, 0),         # amid N
    ("CN(C)C", 1, NONPOLAR, 0),        # üçüncül amin N (3 ağır komşu)
    ("c1ccncc1", 3, ACCEPTOR, 0),      # piridin N
    ("CC(=O)[O-]", 3, ACCEPTOR, -1),   # karboksilat O
    ("C[N+](=O)[O-]", 3, ACCEPTOR, 0), # nitro O: yük yok sayılır
    ("C[N+](=O)[O-]", 1, NONPOLAR, 0), # nitro N: 3 ağır komşu, yük yok sayılır
    ("CCN", 2, DONACC, 0),             # nötr sp3 amin (kullanıcı kararı 03.10.2026)
    ("CNC", 1, DONACC, 0),             # nötr ikincil amin
    ("Nc1ccccc1", 0, DONOR, 0),        # anilin
    ("c1cc[nH]c1", 3, DONOR, 0),       # pirol tipi NH
    ("CS(=O)(=O)NC", 4, DONOR, 0),     # sülfonamid NH
    ("CC[NH3+]", 2, DONOR, 1),         # amonyum
    ("CC#N", 2, ACCEPTOR, 0),          # nitril N
    ("CCS", 2, NONPOLAR, 0),           # S apolar
    ("CCF", 2, NONPOLAR, 0),           # F apolar
])
def test_ligand_types(smi, idx, expected, charge):
    _, t = typed(smi)
    assert t["ptype"][idx] == expected
    assert t["charge"][idx] == charge


@pytest.mark.parametrize("smi,idxs,q", [
    ("CC(=O)[O-]", [2, 3], -1),                 # karboksilat: iki uç O
    ("COP(=O)([O-])[O-]", [3, 4, 5], -1),       # fosfat monoesteri: üç uç O, ester O nötr
    ("COP(=O)(O)[O-]", [3, 5], -1),             # fosfat, bir OH: OH uç değil
    ("CS(=O)(=O)[O-]", [2, 3, 4], -1),          # sülfonat
    ("NC(=[NH2+])c1ccccc1", [0, 2], 1),         # benzamidinyum: iki N
    ("CNC(=[NH2+])N", [1, 3, 4], 1),            # metilguanidinyum: üç N
    ("c1c[nH+]c[nH]1", [2, 4], 1),              # imidazolyum: iki halka N
])
def test_ligand_charge_delocalized(smi, idxs, q):
    # Kullanıcı kararı 04.10.2026 (bütün dal incelemesi): formal yük rezonansla eşdeğer uç atomlara paylaştırılır;
    # reseptör tarafındaki karboksilat/guanidinyum/imidazolyum kuralıyla tutarlı.
    mol, t = typed(smi)
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    assert sorted(i for i in heavy if t["charge"][i] != 0) == sorted(idxs)
    assert np.all(t["charge"][idxs] == q)
    assert t["formal_charged"] is True


def test_ligand_charge_unchanged_cases():
    for smi in ("CC(=O)O", "CCO", "CC(=O)NC"):
        _, t = typed(smi)
        assert not np.any(t["charge"]) and t["formal_charged"] is False
    _, t = typed("C[N+](=O)[O-]")       # nitro: yük yok sayılır, paylaştırılmaz
    assert not np.any(t["charge"]) and t["formal_charged"] is True
    _, t = typed("CC[NH3+]")            # amonyum: tek N, ortak C yok
    assert t["charge"].tolist().count(1) == 1


def test_ligand_hydrogens_and_donor_h():
    mol, t = typed("CCO")
    h = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    assert np.all(t["ptype"][h] == -1)
    assert t["donor_h"].shape == (1, 2) and t["donor_h"][0, 1] == 2
    assert mol.GetAtomWithIdx(int(t["donor_h"][0, 0])).GetAtomicNum() == 1
    assert set(t["acc_nb"][2].tolist()) == {1, int(t["donor_h"][0, 0])}


def test_pyridine_cho_donors():
    mol, t = typed("c1ccncc1")
    assert t["cho_h"].shape == (2, 2)
    assert set(t["cho_h"][:, 1].tolist()) == {2, 4}
    for h, c in t["cho_h"]:
        assert mol.GetBondBetweenAtoms(int(h), int(c)) is not None


@pytest.fixture(scope="module")
def rec(case):
    return Receptor.from_pdbqt(case["receptor"])


def sel(rec, res, name):
    return np.array([i for i in range(len(rec.xyz)) if rec.resname[i] == res and rec.name[i] == name], dtype=int)


STD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE",
       "PRO", "SER", "THR", "TRP", "TYR", "VAL"}


def test_receptor_backbone_and_serine(rec):
    bb_o = [i for i in range(len(rec.xyz)) if rec.name[i] == "O" and rec.resname[i] in STD]
    assert bb_o and np.all(rec.ptype[bb_o] == ACCEPTOR)
    bb_n = [i for i in range(len(rec.xyz)) if rec.name[i] == "N" and rec.resname[i] in STD and rec.n_h[i] == 1]
    assert bb_n and np.all(rec.ptype[bb_n] == DONOR)
    # Nötr N-uç NH2 (5SIS_JSM LEU 459: 2 H, PDBQT 'NA'): erişilebilir ortaklanmamış çift, DONACC.
    nterm = [i for i in range(len(rec.xyz)) if rec.name[i] == "N" and rec.resname[i] in STD and rec.n_h[i] == 2]
    assert nterm and np.all(rec.ptype[nterm] == DONACC) and np.all(rec.charge[nterm] == 0)
    og = sel(rec, "SER", "OG")
    assert len(og) and np.all(rec.ptype[og] == DONACC)


def test_receptor_formal_charges(rec):
    nz = sel(rec, "LYS", "NZ")
    assert len(nz) and np.all(rec.charge[nz[rec.n_h[nz] == 3]] == 1) and np.any(rec.n_h[nz] == 3)
    for res, name, q in (("ASP", "OD1", -1), ("ASP", "OD2", -1), ("GLU", "OE2", -1), ("ARG", "NH1", 1), ("ARG", "NE", 1)):
        idx = sel(rec, res, name)
        assert len(idx) and np.all(rec.charge[idx] == q), (res, name)
    assert np.all(rec.charge[sel(rec, "HIS", "ND1")] == 0)  # bu vakada His tek protonlu (HIE)
    assert np.all(rec.charge[rec.elem == "C"] == 0)


def test_unknown_residue_falls_back_to_element_rules(tmp_path):
    def line(serial, name, x, y, ad):
        return f"HETATM{serial:5d} {name:<4s} XYZ A 901    {x:8.3f}{y:8.3f}{0.0:8.3f}  1.00  0.00    {0.0:+6.3f} {ad:<2s}"
    path = tmp_path / "rec.pdbqt"
    path.write_text("\n".join([
        line(1, "C1", 0.0, 0.0, "C"),
        line(2, "O1", 1.23, 0.0, "OA"),
        line(3, "N1", -1.47, 0.0, "N"),
        line(4, "H1", -1.97, 0.87, "HD"),
    ]) + "\n", encoding="utf-8")
    r = Receptor.from_pdbqt(path)
    assert list(r.ptype) == [NONPOLAR, ACCEPTOR, DONOR, -1]
    assert r.donor_h.tolist() == [[3, 2]]



def test_thiol_h_assigned_to_sulfur(tmp_path):
    # Hazırlıkta Cys SG-H 1,37 Å (dev kümesinde 1649 örnek); bir N 1,35 Å'da olsa bile H, S'ye bağlanmalı.
    def line(serial, name, x, y, z, ad):
        return f"HETATM{serial:5d} {name:<4s} XYZ A 901    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    {0.0:+6.3f} {ad:<2s}"
    path = tmp_path / "rec.pdbqt"
    path.write_text("\n".join([
        line(1, "CB", 0.0, 0.0, 0.0, "C"),
        line(2, "SG", 1.82, 0.0, 0.0, "SA"),
        line(3, "HG", 1.82, 1.37, 0.0, "HD"),
        line(4, "N1", 1.01, 2.45, 0.0, "N"),
    ]) + "\n", encoding="utf-8")
    r = Receptor.from_pdbqt(path)
    assert r.neighbors[2].tolist() == [1]
    assert r.n_h[1] == 1 and r.n_h[3] == 0
    assert r.ptype[1] == NONPOLAR and r.donor_h.shape == (0, 2)

def test_receptor_metals_detected(rec):
    assert len(rec.metals) >= 2
    assert np.all(rec.ptype[rec.metals] == METAL)
    assert {"Zn", "Mg"} <= set(rec.metal_elem)


def test_metal_not_bonded_and_metal_h_ignored(rec):
    # Kullanıcı kararı 03.10.2026: metale METAL_H_CUTOFF'tan yakın polar H'ler yok sayılır.
    zn = int(rec.metals[list(rec.metal_elem).index("Zn")])
    d = np.linalg.norm(rec.xyz - rec.xyz[zn], axis=1)
    his = [i for i in np.where(d < 2.4)[0] if rec.resname[i] == "HIS" and rec.elem[i] == "N"]
    assert len(his) == 2
    assert np.all(rec.ptype[his] == ACCEPTOR) and np.all(rec.n_h[his] == 0)
    assert len(rec.ignored_h) >= 2
    kept_h = rec.donor_h[:, 0]
    for m in rec.metals:
        assert np.all(np.linalg.norm(rec.xyz[kept_h] - rec.xyz[m], axis=1) >= METAL_H_CUTOFF)
    asp = [i for i in np.where(d < 2.4)[0] if rec.resname[i] == "ASP"]
    assert asp and np.all(rec.ptype[asp] == ACCEPTOR)


def test_his_ch_donor_geometry(rec):
    assert len(rec.cho_c) > 0
    for hxyz, c in zip(rec.cho_h_xyz, rec.cho_c):
        assert rec.resname[c] == "HIS" and rec.name[c] in ("CE1", "CD2")
        assert np.linalg.norm(hxyz - rec.xyz[c]) == pytest.approx(1.08, abs=1e-9)
        ring = [n for n in rec.neighbors[c] if rec.elem[n] in ("C", "N")]
        assert len(ring) == 2 and any(rec.elem[n] == "N" and rec.ptype[n] == ACCEPTOR for n in ring)
        normal = np.cross(rec.xyz[ring[0]] - rec.xyz[c], rec.xyz[ring[1]] - rec.xyz[c])
        assert abs((hxyz - rec.xyz[c]) @ normal / np.linalg.norm(normal)) < 1e-9


@pytest.mark.slow
def test_all_dev_cases_type():
    for ident in evalkit.load_ids("dev"):
        c = evalkit.load_case(ident)
        Receptor.from_pdbqt(c["receptor"])
        with c["query_sdf"].open("rb") as f:
            mol = next(Chem.ForwardSDMolSupplier(f, removeHs=False))
        ligand_types(mol)
