"""Görev 4: PLP, ligand çakışması, torsiyon tablosu ve c_site (Korb 2009 denklem 4 ila 9 ve 18)."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit, params as P, terms, torsion
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor
from kitedock.reference import PAIR, ReferenceScorer, clash_rc
from kitedock.typing import ACCEPTOR, DONACC, DONOR, METAL, NONPOLAR

TERM_KEYS = {"plp", "hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch", "clash", "tors", "site"}


def test_plp_hbond_values():
    A, B, C, D = P.PLP["hbond"]
    E = -0.5
    assert terms.plp(2.0, A, B, C, D, E, 20) == pytest.approx(20 * 0.3 / 2.3)
    assert terms.plp(2.8, A, B, C, D, E, 20) == -0.5
    assert terms.plp(3.25, A, B, C, D, E, 20) == pytest.approx(-0.25)
    assert terms.plp(3.5, A, B, C, D, E, 20) == 0.0


def test_rep_values():
    assert terms.rep(0.0, 3.2, 5.0, 0.1, 20.0) == 20.0
    assert terms.rep(1.6, 3.2, 5.0, 0.1, 20.0) == pytest.approx(10.05)
    assert terms.rep(4.1, 3.2, 5.0, 0.1, 20.0) == pytest.approx(0.05)
    assert terms.rep(5.1, 3.2, 5.0, 0.1, 20.0) == 0.0


def test_ramp():
    assert (terms.ramp(0.1, .25, .65), terms.ramp(0.45, .25, .65), terms.ramp(0.7, .25, .65)) == (1.0, pytest.approx(0.5), 0.0)


def test_clash():
    assert terms.clash(2.0, 2.5) == pytest.approx(18.0) and terms.clash(2.6, 2.5) == 0.0


def test_site_penalty():
    lo, hi = np.zeros(3), np.full(3, 10.0)
    inside = np.array([[1.0, 1.0, 1.0], [9.0, 9.0, 9.0]])
    assert terms.site_penalty(np.array([5.0, 5.0, 5.0]), inside, lo, hi) == 0.0
    out = np.array([[11.0, 5.0, 5.0], [13.0, 5.0, 5.0]])
    assert terms.site_penalty(np.array([12.0, 5.0, 5.0]), out, lo, hi) == pytest.approx(4.0 + 50.0)


def test_plp_pair_matrix():
    # Korb 2009 Tablo 2: satır ligand tipi, sütun protein tipi.
    assert PAIR[DONOR][DONOR] == "rep" and PAIR[DONOR][ACCEPTOR] == "hbond" and PAIR[DONOR][METAL] == "rep"
    assert PAIR[ACCEPTOR][ACCEPTOR] == "rep" and PAIR[ACCEPTOR][METAL] == "metal" and PAIR[ACCEPTOR][DONACC] == "hbond"
    assert PAIR[DONACC][DONACC] == "hbond" and PAIR[DONACC][METAL] == "metal" and PAIR[DONACC][NONPOLAR] == "buried"
    assert PAIR[NONPOLAR][NONPOLAR] == "nonpolar" and PAIR[NONPOLAR][METAL] == "buried" and PAIR[NONPOLAR][DONOR] == "buried"


def test_clash_classes_and_cutoffs():
    # class1: O, N, F, Cl, Br; class2: class1 içinden H taşımayanlar; class3: diğer ağır atomlar (Tablo 4).
    assert clash_rc("O", False, "O", True, 3) == 2.50          # class1-class1
    assert clash_rc("O", False, "C", False, 3) == 2.50         # class2-class3, 1-4
    assert clash_rc("O", False, "C", False, 4) == 2.75         # class2-class3, >1-4
    assert clash_rc("N", True, "C", False, 3) == 2.75          # other, 1-4
    assert clash_rc("C", False, "S", False, 5) == 3.00         # other, >1-4
    assert clash_rc("F", False, "Cl", False, 4) == 2.50        # class1-class1


def test_butane_torsion_table():
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCC"))
    assert len(lig.rot_bonds) == 1
    table = torsion.build_table(lig)
    assert table.shape == (1, 360)
    e = table[0]
    minima = [d for d in range(360) if e[d] < e[d - 1] and e[d] < e[(d + 1) % 360]]
    assert len(minima) == 3
    quad = torsion.reference_quads(lig)[0]
    assert sorted(lig.mol.GetAtomWithIdx(int(a)).GetAtomicNum() for a in quad[[1, 2]]) == [6, 6]
    # Üç yerel minimum çapraz (staggered) konumlarda: C-C-C-C dihedrali 180, +60, -60 derece (±10).
    # Küresel minimumun anti olması beklenmez: yalnız torsiyon terimleri (MMFF94 H-C-C-H dahil) gauche'u
    # anti'ye yakın veya daha düşük verir; anti tercihi kuvvet alanında van der Waals teriminden gelir.
    phi0 = np.degrees(lig.dihedrals(lig.xyz0)[0])
    at = [((phi0 + d + 180.0) % 360.0) - 180.0 for d in minima]

    def label(a):
        if abs(abs(a) - 180.0) < 10.0:
            return "anti"
        if abs(a - 60.0) < 10.0:
            return "g+"
        if abs(a + 60.0) < 10.0:
            return "g-"
        return f"other({a:.1f})"

    assert sorted(label(a) for a in at) == ["anti", "g+", "g-"]


def test_terminal_polar_h_torsion_has_no_energy():
    # Korb denklem 9: terminal H-bağı donör grupları hariç (kullanıcı kararı 03.10.2026).
    c = evalkit.load_case("6X8D_ARA")
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    assert np.all(torsion.build_table(lig) == 0.0)


def test_missing_mmff_params_raise():
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCB(O)O"))
    assert len(lig.rot_bonds) >= 1
    with pytest.raises(ValueError, match="MMFF"):
        torsion.build_table(lig)


def test_clash_pairs_hexane(make_receptor):
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCCCC"))
    rec = make_receptor([("C1", "XYZ", 1, (30.0, 30.0, 30.0), "C")])
    sc = ReferenceScorer(rec, lig, {"center_A": [0.0, 0.0, 0.0], "size_A": [20.0, 20.0, 20.0]})
    pairs = {tuple(sorted(p)): rc for p, rc in zip(sc.clash_pairs.tolist(), sc.clash_rc.tolist())}
    assert set(pairs) == {(0, 3), (0, 4), (0, 5), (1, 4), (1, 5), (2, 5)}
    assert pairs[(0, 3)] == 2.75 and pairs[(0, 4)] == 3.00


def test_reference_plp_two_atoms(make_receptor):
    lig = Ligand.from_mol(Chem.MolFromSmiles("C"))
    rec = make_receptor([("C1", "XYZ", 1, (0.0, 0.0, 0.0), "C")])
    box = {"center_A": [0.0, 0.0, 0.0], "size_A": [12.0, 12.0, 12.0]}
    sc = ReferenceScorer(rec, lig, box)
    xyz = lig.xyz0 - lig.xyz0[lig.heavy[0]] + np.array([4.0, 0.0, 0.0])
    t = sc.terms(xyz)
    assert set(t) == TERM_KEYS
    assert t["plp"] == pytest.approx(-0.4)
    assert sc.score(xyz) == pytest.approx(sum(t.values()))
    # Izgara kapsamı (kutu + GRID_PAD) dışındaki ligand atomunun PLP katkısı 0.
    far = make_receptor([("C1", "XYZ", 1, (13.0, 0.0, 0.0), "C")])
    xyz_far = lig.xyz0 - lig.xyz0[lig.heavy[0]] + np.array([9.0, 0.0, 0.0])
    t_far = ReferenceScorer(far, lig, box).terms(xyz_far)
    assert t_far["plp"] == 0.0 and t_far["site"] > 50.0


def test_reference_terms_finite_on_dev_case(case):
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    rec = Receptor.from_pdbqt(case["receptor"])
    sc = ReferenceScorer(rec, lig, case["box"])
    xyz = lig.xyz0 - lig.center + np.asarray(case["box"]["center_A"])
    t = sc.terms(xyz)
    assert set(t) == TERM_KEYS and all(np.isfinite(v) for v in t.values())
    # Görev 5 sonrası H-bağı ve metal terimleri dolu; ağırlıklar negatif olduğundan pozitif olamaz.
    assert all(t[k] <= 0.0 for k in ("hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch"))
    # xyz0 torsiyonlarında fark sıfır: f_tors = w_tors * tablonun 0° sütunu (ham MMFF94 enerjisi, kaydırma yok)
    assert t["tors"] == pytest.approx(P.M5["w_tors"] * torsion.build_table(lig)[:, 0].sum())


def _mmff_torsion_only_ff(mol):
    from rdkit.Chem import AllChem
    m = Chem.Mol(mol)
    props = AllChem.MMFFGetMoleculeProperties(m, mmffVariant="MMFF94")
    for setter in ("SetMMFFBondTerm", "SetMMFFAngleTerm", "SetMMFFStretchBendTerm", "SetMMFFOopTerm",
                   "SetMMFFVdWTerm", "SetMMFFEleTerm"):
        getattr(props, setter)(False)
    return AllChem.MMFFGetMoleculeForceField(m, props)


@pytest.mark.parametrize("smi", ["CCCC", "c1ccccc1Cn1ccnc1", "CCn1cncn1"])
def test_torsion_table_matches_mmff_and_missing_terms_are_zero(smi):
    # İnceleme bulgusu 1: RDKit, MMFF'in terim içermediği dörtlüler için None döndürür (enerji katkısı 0);
    # MMFFHasAllMoleculeParams True iken bu bir parametre eksikliği değildir.
    lig = Ligand.from_mol(Chem.MolFromSmiles(smi))
    table = torsion.build_table(lig)
    ff = _mmff_torsion_only_ff(lig.mol)
    e0 = ff.CalcEnergy(lig.xyz0.ravel().tolist())
    for t in np.where(lig.tors_heavy)[0]:
        for d in (60, 137, 250):
            tors = np.zeros(len(lig.rot_bonds))
            tors[t] = np.radians(d)
            e = ff.CalcEnergy(lig.build(np.zeros(3), np.zeros(3), tors).ravel().tolist())
            assert e - e0 == pytest.approx(table[t, d] - table[t, 0], abs=1e-6)


def test_build_table_does_not_mutate_ligand():
    # İnceleme bulgusu 4: MMFF kurulumu aromatiklik bayraklarını yerinde değiştirir; tipleme etkilenmemeli.
    from kitedock.typing import ligand_types
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCN1C=NC2=C(C=NN2C)C1=O"))
    arom = [a.GetIsAromatic() for a in lig.mol.GetAtoms()]
    before = ligand_types(lig.mol)
    torsion.build_table(lig)
    after = ligand_types(lig.mol)
    assert arom == [a.GetIsAromatic() for a in lig.mol.GetAtoms()]
    assert np.array_equal(before["ptype"], after["ptype"]) and np.array_equal(before["cho_h"], after["cho_h"])
