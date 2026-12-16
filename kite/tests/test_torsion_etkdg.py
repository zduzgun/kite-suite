"""Plan 4 Görev 3b: ETKDG CSD torsiyon terimi (Riniker ve Landrum 2015, Wang ve ark. 2020).

Kaynak biçim (Riniker 2015 denklem 2, s. 5): V(φ) = Σ_{i=1..6} K_i (1 + cos(d_i) cos(iφ)), d_i 0 ya da π; RDKit'te
signs = cos(d_i) = ±1. Parametreler RDKit'in ETKDGv3 deneysel torsiyon tercihleridir (rdDistGeom.GetExperimentalTorsions).
"""
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdMolTransforms

from kitedock import evalkit
from kitedock.ligand import Ligand


def test_etkdg_formula():
    """Elle: V = (1, 2, 3, 0, 0, 0,5), s = (-1, +1, +1, +1, +1, -1), φ = 90°:
    k=1: 1 (1 - cos 90°) = 1; k=2: 2 (1 + cos 180°) = 0; k=3: 3 (1 + cos 270°) = 3; k=6: 0,5 (1 - cos 540°) = 1.
    φ = 60°: 1 (1 - 0,5) + 2 (1 - 0,5) + 3 (1 - 1) + 0,5 (1 - 1) = 1,5."""
    from kitedock import torsion
    v = [1.0, 2.0, 3.0, 0.0, 0.0, 0.5]
    s = [-1, 1, 1, 1, 1, -1]
    assert torsion.etkdg_energy(v, s, np.radians(90.0)) == pytest.approx(5.0, abs=1e-12)
    assert torsion.etkdg_energy(v, s, np.radians(60.0)) == pytest.approx(1.5, abs=1e-12)
    # φ = 0°: 1 (1 - 1) + 2 (1 + 1) + 3 (1 + 1) + 0,5 (1 - 1) = 10; φ = 180°: 1 (1 + 1) + 2 (1 + 1) + 3 (1 - 1) + 0,5 (1 - 1) = 6
    ang = np.radians([0.0, 60.0, 90.0, 180.0])                 # dizi girdisi
    assert torsion.etkdg_energy(v, s, ang) == pytest.approx([10.0, 1.5, 5.0, 6.0], abs=1e-12)
    # Tek terimli desen (bütan, V3 = 4, tüm s = +1): E = 4 (1 + cos 3φ)
    assert torsion.etkdg_energy([0, 0, 4.0, 0, 0, 0], [1] * 6, np.radians(60.0)) == pytest.approx(0.0, abs=1e-12)
    assert torsion.etkdg_energy([0, 0, 4.0, 0, 0, 0], [1] * 6, np.radians(180.0)) == pytest.approx(0.0, abs=1e-12)
    assert torsion.etkdg_energy([0, 0, 4.0, 0, 0, 0], [1] * 6, 0.0) == pytest.approx(8.0, abs=1e-12)


def _rdkit_terms(mol):
    return rdDistGeom.GetExperimentalTorsions(Chem.Mol(mol), rdDistGeom.ETKDGv3())


@pytest.mark.parametrize("smi", ["CCCC", "CCOC(=O)c1ccccc1", "CS(=O)(=O)NC"])
def test_etkdg_matches_rdkit(smi):
    """RDKit'in ETKDG deneysel torsiyon enerjisi Python'da dışa açık değildir (yalnız terim parametreleri:
    V, signs, atomIndices). Bu yüzden tablo girdisi, ligandın o kadar döndürülmüş geometrisinde RDKit'in kendi
    dihedral ölçümüyle (rdMolTransforms) ve RDKit'in bildirdiği parametrelerle formülün doğrudan hesabına 1e-9
    içinde eşit olmalıdır (tablo indeksi d, xyz0'a göre d derecelik döndürme: yön de sınanır). Eşleşmeyen dönebilen
    bağ satırı sıfırdır."""
    from kitedock import torsion
    lig = Ligand.from_mol(Chem.MolFromSmiles(smi))
    tab = torsion.build_table(lig, source="etkdg")
    assert tab.shape == (len(lig.rot_bonds), 360) and np.all(np.isfinite(tab))
    by_bond = {}
    for r in _rdkit_terms(lig.mol):
        by_bond.setdefault(r["bondIndex"], []).append(r)
    deltas = list(range(0, 360, 7)) + [1, 90, 180, 359]
    conf = Chem.Conformer(lig.mol.GetConformer())
    n_matched = 0
    for t, (j, k) in enumerate(lig.rot_bonds):
        terms = by_bond.get(lig.mol.GetBondBetweenAtoms(j, k).GetIdx(), [])
        if not terms:
            assert not np.any(tab[t])
            continue
        n_matched += 1
        for d in deltas:
            tors = np.zeros(len(lig.rot_bonds))
            tors[t] = np.radians(d)
            xyz = lig.build(np.zeros(3), np.zeros(3), tors)              # t. bağ d derece döndürülmüş geometri
            for i, p in enumerate(xyz):
                conf.SetAtomPosition(i, p.tolist())
            direct = 0.0
            for r in terms:
                a = [int(x) for x in r["atomIndices"]]
                phi = rdMolTransforms.GetDihedralRad(conf, *a)              # RDKit'in ölçümü
                v, sg = list(r["V"]), list(r["signs"])
                direct += sum(v[m - 1] * (1.0 + sg[m - 1] * np.cos(m * phi)) for m in range(1, 7))
            assert tab[t, d] == pytest.approx(direct, abs=1e-9), (smi, t, d)
    assert n_matched > 0


def test_etkdg_terms_api():
    """RDKit ETKDGv3 terimleri: bağ başına en çok bir girdi, dörtlünün orta atomları bağın uçları, 6 V ve 6 işaret."""
    from kitedock import torsion
    mol = Chem.AddHs(Chem.MolFromSmiles("CCOC(=O)c1ccccc1"))
    terms = torsion.etkdg_terms(mol)
    assert terms and len({t["bond"] for t in terms}) == len(terms)
    for t in terms:
        b = mol.GetBondWithIdx(t["bond"])
        assert {t["atoms"][1], t["atoms"][2]} == {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}
        assert len(t["v"]) == 6 and len(t["signs"]) == 6 and set(t["signs"]) <= {-1, 1}
    assert terms == torsion.etkdg_terms(mol)                  # belirlenimci


def test_etkdg_table_dev():
    """5 tune vakası: sonlu tablo, tors_heavy False satırlar sıfır, eşleşen ve eşleşmeyen bağ sayısı kayıtta
    (eşleşmeyen satır sıfırdır; kaynakta terim yok demektir, SOURCE_GAP değil)."""
    from kitedock import torsion
    tot = dict(matched=0, unmatched=0)
    for ident in evalkit.load_ids("tune")[:5]:
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        counts = {}
        tab = torsion.build_table(lig, source="etkdg", match_counts=counts)
        assert tab.shape == (len(lig.rot_bonds), 360), ident
        assert np.all(np.isfinite(tab)), ident
        assert not np.any(tab[~lig.tors_heavy]), ident          # Korb denklem 9: terminal H donörleri hariç
        assert counts.get("matched", 0) + counts.get("unmatched", 0) == int(lig.tors_heavy.sum()), ident
        zero_rows = int(np.sum(lig.tors_heavy & ~tab.any(axis=1)))
        assert counts.get("unmatched", 0) <= zero_rows           # eşleşmeyen bağ satırı sıfır (V sıfır olan eşleşme de olabilir)
        tot["matched"] += counts.get("matched", 0)
        tot["unmatched"] += counts.get("unmatched", 0)
    n = tot["matched"] + tot["unmatched"]
    assert n > 0 and tot["matched"] > 0
    print("etkdg_eslesmeyen_oran", tot["unmatched"] / n, tot)


def test_etkdg_match_counts_rules():
    from kitedock import torsion
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCC"))
    counts = {}
    torsion.build_table(lig, source="etkdg", match_counts=counts)
    assert counts == {"matched": 1}                           # yalnız görülen anahtarlar yazılır
    with pytest.raises(ValueError):
        torsion.build_table(lig, source="mmff", match_counts={})
    rigid = Ligand.from_mol(Chem.MolFromSmiles("c1ccccc1"))
    counts = {}
    assert torsion.build_table(rigid, source="etkdg", match_counts=counts).shape == (0, 360)
    assert counts == {}


@pytest.fixture(scope="module")
def objs(tune_ids):
    c = evalkit.load_case(tune_ids[0])
    return dict(case=c)


def test_dock_etkdg_workers(objs):
    """Çok işçili yol (işçi başlatıcısı initargs içindeki tors_source): 2 işçi 1 işçiyle aynı, motor A'dan farklı;
    dock artık etkdg için NotImplementedError vermez."""
    from kitedock.dock import dock
    from kitedock.ga_core import GAConfig
    from kitedock.scoreconfig import ScoreConfig
    small = GAConfig(pop=20, n_ops=3000)
    cfg = ScoreConfig(torsion="etkdg", polish_evals=300)
    kw = dict(seed=3, n_runs=2, polish_evals=300, cfg=small)
    r1 = dock(objs["case"], workers=1, score_cfg=cfg, **kw)
    r2 = dock(objs["case"], workers=2, score_cfg=cfg, **kw)
    ra = dock(objs["case"], workers=1, **kw)
    assert not r1["errors"] and r1["poses"]

    def sig(r):
        return [(np.ascontiguousarray(p["xyz"]).tobytes(), p["exact"], p["grid"], p["run"]) for p in r["poses"]]
    assert sig(r1) == sig(r2)
    assert sig(r1) != sig(ra)
