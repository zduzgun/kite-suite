"""Görev 5: H-bağı, CH···O ve metal terimleri (Korb 2009 denklem 11 ila 17)."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import metal
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor
from kitedock.reference import ReferenceScorer
from kitedock.typing import ligand_types

BOX = {"center_A": [0.0, 0.0, 0.0], "size_A": [20.0, 20.0, 20.0]}
HB_KEYS = ("hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch")
TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) / np.sqrt(3.0)


def lig_of(smi):
    return Ligand.from_mol(Chem.MolFromSmiles(smi))


def place(lig, assign):
    """Belirtilmeyen atomlar reseptörden ve birbirinden uzağa konur; belirtilenler verilen koordinatlara."""
    xyz = np.array([[60.0 + 3.0 * i, 60.0, 60.0] for i in range(lig.mol.GetNumAtoms())])
    for i, p in assign.items():
        xyz[i] = p
    return xyz


def hb_terms(rec, lig, xyz, box=BOX):
    t = ReferenceScorer(rec, lig, box).terms(xyz)
    # İnceleme bulgusu (Görev 6): her H-bağı ve metal dalı ızgaralı skorerde de sıfırdan farklı değerle sınanır.
    from kitedock.fastscore import GridScorer
    tg = GridScorer(rec, lig, box).terms(xyz)
    for k in (*HB_KEYS, "clash", "tors", "site"):
        assert abs(tg[k] - t[k]) < 1e-9, (k, tg[k], t[k])
    return {k: t[k] for k in HB_KEYS}


def only(t, **expected):
    """Beklenen anahtarlar dışındaki H-bağı/metal terimleri 0 olmalı."""
    for k in HB_KEYS:
        assert t[k] == pytest.approx(expected.get(k, 0.0), abs=1e-9), (k, t)


def charged_donor(x=0.0):
    """Lys benzeri yüklü donör: H1 (x,0,0), N (x+1,0,0), iki ek H ve bir C (+x yönünde, etkileşimsiz)."""
    n = np.array([x + 1.0, 0.0, 0.0])
    return [("H1", "XYZ", 1, (x, 0.0, 0.0), "HD"), ("NZ", "XYZ", 1, tuple(n), "N"),
            ("H2", "XYZ", 1, tuple(n + [0.33, 0.94, 0.0]), "HD"), ("H3", "XYZ", 1, tuple(n + [0.33, -0.47, 0.82]), "HD"),
            ("CE", "XYZ", 1, tuple(n + [0.47, -0.67, -1.17]), "C")]


def test_ideal_hbond(make_receptor):
    rec = make_receptor([("N1", "XYZ", 1, (2.85, 0.0, 0.0), "N"), ("H1", "XYZ", 1, (1.85, 0.0, 0.0), "HD"),
                         ("C1", "XYZ", 1, (3.6, 1.2, 0.0), "C")])
    lig = lig_of("C=O")
    only(hb_terms(rec, lig, place(lig, {1: (0.0, 0.0, 0.0), 0: (-1.2, 0.0, 0.0)})), hb=-3.0)


def test_ideal_hbond_ligand_donor(make_receptor):
    rec = make_receptor([("O1", "XYZ", 1, (0.0, 0.0, 0.0), "OA"), ("C1", "XYZ", 1, (-1.23, 0.0, 0.0), "C")])
    lig = lig_of("CO")
    h, d = ligand_types(lig.mol)["donor_h"][0]
    only(hb_terms(rec, lig, place(lig, {int(h): (1.85, 0.0, 0.0), int(d): (2.85, 0.0, 0.0), 0: (3.3, 1.35, 0.0)})), hb=-3.0)


def test_hbond_angle_cutoff(make_receptor):
    # ∠DHA = 100° tam sınırdadır (f = 0). Donör ligand tarafında kurulur: PDBQT 3 ondalık yuvarlaması
    # (protein tarafında açı 100,018° olur, f = 0,0004) sınırı bozmasın.
    rec = make_receptor([("O1", "XYZ", 1, (0.0, 0.0, 0.0), "OA"), ("C1", "XYZ", 1, (-1.23, 0.0, 0.0), "C")])
    lig = lig_of("CO")
    h, d = ligand_types(lig.mol)["donor_h"][0]
    hx = np.array([1.85, 0.0, 0.0])
    u = np.array([np.cos(np.radians(80.0)), np.sin(np.radians(80.0)), 0.0])
    xyz = place(lig, {int(h): tuple(hx), int(d): tuple(hx + u), 0: tuple(hx + 2.4 * u)})
    only(hb_terms(rec, lig, xyz))


def test_charged_pair_goes_to_hb_ch(make_receptor):
    rec = make_receptor(charged_donor())
    assert rec.charge[1] == 1
    lig = lig_of("CC(=O)[O-]")
    only(hb_terms(rec, lig, place(lig, {3: (-1.85, 0.0, 0.0), 1: (-3.1, 0.0, 0.0), 2: (-3.7, 1.1, 0.0)})), hb_ch=-6.0)


def test_one_donor_h_one_bond(make_receptor):
    rec = make_receptor([("H1", "XYZ", 1, (0.0, 0.0, 0.0), "HD"), ("N1", "XYZ", 1, (1.0, 0.0, 0.0), "N"),
                         ("C1", "XYZ", 1, (1.5, 1.33, 0.0), "C")])
    lig = lig_of("O=CC=O")
    a2 = 1.85 * np.array([np.cos(np.radians(155.0)), np.sin(np.radians(155.0)), 0.0])
    c2 = a2 + 1.2 * a2 / np.linalg.norm(a2)
    xyz = place(lig, {0: (-1.85, 0.0, 0.0), 1: (-3.05, 0.0, 0.0), 3: tuple(a2), 2: tuple(c2)})
    only(hb_terms(rec, lig, xyz), hb=-3.0)  # iki ideal akseptör, tek etkileşim


def test_hb_and_hb_ch_compete_for_one_h(make_receptor):
    # Yüklü H: yüklü O3 ile f_r = 0,75 (-6 x 0,75 = -4,5), nötr O0 ile ideal (-3). En iyi tek etkileşim -4,5 (hb_ch).
    # 04.10.2026: eski sürüm asetatın iki O'sundan birini nötr sayan tek atomlu yük tiplemesine dayanıyordu; yük
    # paylaştırmadan sonra iki karboksilat O'su da yüklü. Nötr ve yüklü akseptör ayrı gruplardan kurulur: karbonil O0
    # (C1'e bağlı) ve alkoksit O3 (C2'ye bağlı, tek uç O, yük paylaşılmaz). Açılar eski testle aynı (C2, z'de 0,3 Å
    # kaydırıldı; ∠qAH 123,7° yerine 122,9°, tam puan aralığında).
    rec = make_receptor(charged_donor())
    lig = lig_of("O=CC[O-]")
    t = ligand_types(lig.mol)
    assert t["charge"][0] == 0 and t["charge"][3] == -1
    xyz = place(lig, {3: (-2.2, 0.0, 0.0), 0: (-1.602, 0.925, 0.0), 1: (-3.0, 1.2, 0.0), 2: (-3.0, 1.2, 0.3)})
    only(hb_terms(rec, lig, xyz), hb_ch=-4.5)


def test_cho_bond(make_receptor):
    lig = lig_of("c1ccncc1")
    h, c = ligand_types(lig.mol)["cho_h"][0]
    xyz = lig.xyz0.copy()
    u = (xyz[h] - xyz[c]) / np.linalg.norm(xyz[h] - xyz[c])
    o = xyz[h] + 2.35 * u
    rec = make_receptor([("O1", "XYZ", 1, tuple(o), "OA"), ("C1", "XYZ", 1, tuple(o + 1.23 * u), "C")])
    box = {"center_A": list(xyz.mean(axis=0)), "size_A": [20.0, 20.0, 20.0]}
    only(hb_terms(rec, lig, xyz, box), hb_cho=-3.0)


@pytest.mark.parametrize("r,expected", [(2.4, -6.0), (2.8, -3.0)])
def test_mg_eq14(make_receptor, r, expected):
    rec = make_receptor([("MG", "MG", 1, (0.0, 0.0, 0.0), "Mg")])
    assert metal.mode(rec, int(rec.metals[0])) == "eq14"
    lig = lig_of("C=O")
    only(hb_terms(rec, lig, place(lig, {1: (r, 0.0, 0.0), 0: (r + 1.2, 0.0, 0.0)})), met=expected)


def zn_site(n_coord, vertices):
    atoms = [("ZN", "ZN", 1, (0.0, 0.0, 0.0), "Zn")]
    for i in range(n_coord):
        atoms.append((f"O{i}", "XYZ", 10 + i, tuple(2.0 * vertices[i]), "OA"))
        atoms.append((f"C{i}", "XYZ", 10 + i, tuple(3.3 * vertices[i]), "C"))
    return atoms


def test_zn_tetrahedral_free_vertex(make_receptor):
    rec = make_receptor(zn_site(3, TETRA))
    zn = int(rec.metals[0])
    assert metal.mode(rec, zn) == "poly"
    pts = metal.coord_points(rec)
    assert len(pts) == 1 and pts[0][0] == zn
    assert np.linalg.norm(pts[0][1] - 2.2 * TETRA[3]) < 5e-3
    lig = lig_of("C=O")
    only(hb_terms(rec, lig, place(lig, {1: tuple(2.2 * TETRA[3]), 0: tuple(3.4 * TETRA[3])})), met_coord=-6.0)
    lig = lig_of("CC(=O)[O-]")
    only(hb_terms(rec, lig, place(lig, {3: tuple(2.2 * TETRA[3]), 1: tuple(3.45 * TETRA[3])})), met_coord_ch=-12.0)


def test_octahedral_free_vertex(make_receptor):
    octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    rec = make_receptor(zn_site(5, octa))
    pts = metal.coord_points(rec)
    assert len(pts) == 1 and np.linalg.norm(pts[0][1] - 2.2 * octa[5]) < 5e-3


def test_metal_with_one_ligand_uses_eq14(make_receptor):
    rec = make_receptor(zn_site(1, TETRA))
    zn = int(rec.metals[0])
    assert metal.mode(rec, zn) == "eq14" and metal.coord_points(rec) == []
    lig = lig_of("C=O")
    only(hb_terms(rec, lig, place(lig, {1: tuple(2.4 * TETRA[3]), 0: tuple(3.6 * TETRA[3])})), met=-6.0)


def test_dev_case_terms_finite(case):
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    rec = Receptor.from_pdbqt(case["receptor"])
    xyz = lig.xyz0 - lig.center + np.asarray(case["box"]["center_A"])
    t = ReferenceScorer(rec, lig, case["box"]).terms(xyz)
    assert all(np.isfinite(v) for v in t.values())
    assert all(t[k] <= 0.0 for k in HB_KEYS)


def test_hbond_and_metal_outside_coverage_are_zero(make_receptor):
    # İnceleme bulgusu 3 (Korb 2009: bölge dışında etkileşim potansiyeli hesaplanmaz): ligand tarafındaki atom
    # ızgara kapsamı (kutu ± GRID_PAD) dışındaysa H-bağı ve metal katkısı 0, PLP ile aynı kural.
    rec = make_receptor([("O1", "XYZ", 1, (13.0, 0.0, 0.0), "OA"), ("C1", "XYZ", 1, (11.77, 0.0, 0.0), "C"),
                         ("MG", "MG", 2, (13.0, 6.0, 0.0), "Mg")])
    lig = lig_of("CO")
    h, d = ligand_types(lig.mol)["donor_h"][0]
    xyz = place(lig, {int(h): (14.85, 0.0, 0.0), int(d): (15.85, 0.0, 0.0), 0: (16.3, 1.35, 0.0)})
    only(hb_terms(rec, lig, xyz))
    lig = lig_of("C=O")
    only(hb_terms(rec, lig, place(lig, {1: (15.4, 6.0, 0.0), 0: (16.6, 6.0, 0.0)})))
    # Aynı geometri kapsam içine kaydırılınca katkılar geri gelir (kural yalnız kapsamı etkiler).
    box = {"center_A": [6.0, 0.0, 0.0], "size_A": [20.0, 20.0, 20.0]}
    only(hb_terms(rec, lig, place(lig, {1: (15.4, 6.0, 0.0), 0: (16.6, 6.0, 0.0)}), box), met=-6.0)


@pytest.mark.slow
def test_all_dev_cases_score():
    # İnceleme bulgusu 2: Görev 8 öncesi tüm dev vakalarında ligand modeli ve referans skorer kurulabilmeli.
    from kitedock import evalkit
    for ident in evalkit.load_ids("dev"):
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        sc = ReferenceScorer(Receptor.from_pdbqt(c["receptor"]), lig, c["box"])
        t = sc.terms(lig.xyz0 - lig.center + np.asarray(c["box"]["center_A"]))
        assert all(np.isfinite(v) for v in t.values()), ident
