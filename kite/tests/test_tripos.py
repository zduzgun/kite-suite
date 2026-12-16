"""Plan 4 Görev 3: Tripos 5.2 torsiyon terimi (Clark, Cramer, Van Opdenbosch 1989; Tablo I s. 984, Tablo V s. 991
ile 992 ve dipnotu) ve Sybyl tiplemesi."""
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.errors import KiteError
from kitedock.ligand import Ligand, _dihedral

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "src/kitedock/data/tripos52_torsions.json"


def _mol(smi):
    return Chem.AddHs(Chem.MolFromSmiles(smi))


def test_tripos_formula():
    from kitedock import tripos
    # E = k (1 + (s/|s|) cos(|s| θ)); s = -2, k = 12,5: θ = 0 için 0, θ = 90° için 25
    assert np.allclose(tripos.torsion_energy(12.5, -2, np.radians([0.0, 90.0])), [0.0, 25.0], atol=1e-12)
    assert tripos.torsion_energy(0.2, 3, 0.0) == pytest.approx(0.4)
    assert tripos.torsion_energy(0.2, 3, np.radians(60.0)) == pytest.approx(0.0, abs=1e-12)


def test_tripos_lookup_exact_wild_default():
    from kitedock import tripos
    assert tripos.torsion_params("C.2", "C.3", "C.3", "C.2", "1") == (0.04, 3, "exact")        # s. 991 satır 14
    assert tripos.torsion_params("H", "C.ar", "C.ar", "C.3", "ar") == (2.0, -2, "wild")       # s. 991 satır 21
    assert tripos.torsion_params("C.3", "S.O2", "S.3", "C.3", "1") == (0.2, 3, "default")    # iç çift tabloda yok
    # ters yön (l-k-j-i): s. 992 satır 12 "C.2 C.2 C.3 C.3"
    assert tripos.torsion_params("C.3", "C.3", "C.2", "C.2", "1") == (0.126, -3, "exact")
    # tek joker satırı tam joker satırına üstündür (s. 991 satır 17 ve 13)
    assert tripos.torsion_params("O.3", "C.3", "C.3", "H", "1") == (0.32, 3, "wild")
    assert tripos.torsion_params("H", "C.3", "C.3", "O.3", "1") == (0.32, 3, "wild")
    assert tripos.torsion_params("O.3", "C.3", "C.3", "O.3", "1") == (0.2, 3, "wild")
    # bağ türü anahtarın parçasıdır: iç çift var, bu bağ türüyle satır yok
    assert tripos.torsion_params("H", "C.ar", "C.ar", "H", "2") == (0.2, 3, "default")
    with pytest.raises(ValueError):
        tripos.torsion_params("X", "C.3", "C.3", "H", "1")
    with pytest.raises(ValueError):
        tripos.torsion_params("H", "C.3", "C.3", "H", "4")


@pytest.mark.parametrize("smi,heavy", [
    ("CC(=O)N", ["C.3", "C.2", "O.2", "N.am"]),                          # asetamid
    ("Nc1ccccc1", ["N.pl3"] + ["C.ar"] * 6),                             # anilin
    ("c1ccncc1", ["C.ar", "C.ar", "C.ar", "N.ar", "C.ar", "C.ar"]),      # piridin
    ("CCO", ["C.3", "C.3", "O.3"]),                                      # etanol
    ("C[NH3+]", ["C.3", "N.4"]),                                         # metilamonyum
    ("CS(C)(=O)=O", ["C.3", "S.O2", "C.3", "O.2", "O.2"]),               # dimetil sülfon
    # düzeltme turu 1 (Sybyl mol2 kuralı): +1 yüklü azot ve nitro O
    ("c1ccccc1[N+](=O)[O-]", ["C.ar"] * 6 + ["N.pl3", "O.2", "O.2"]),     # nitrobenzen
    ("C[n+]1ccsc1", ["C.3", "N.ar", "C.ar", "C.ar", "S.3", "C.ar"]),     # N-metiltiyazolyum
    ("CC=[N+](C)C", ["C.3", "C.2", "N.pl3", "C.3", "C.3"]),              # iminyum
])
def test_sybyl_small_molecules(smi, heavy):
    from kitedock import tripos
    mol = _mol(smi)
    types = tripos.sybyl_types(mol)
    assert [t for a, t in zip(mol.GetAtoms(), types) if a.GetAtomicNum() > 1] == heavy
    assert all(t == "H" for a, t in zip(mol.GetAtoms(), types) if a.GetAtomicNum() == 1)
    assert set(types) <= set(tripos.SYBYL_TYPES)


def test_bond_types():
    from kitedock import tripos
    m = _mol("CC(=O)N")                                   # 0 C, 1 C, 2 O, 3 N
    assert [tripos.bond_type(m, *p) for p in ((0, 1), (1, 2), (1, 3), (3, 1))] == ["1", "2", "am", "am"]
    assert tripos.bond_type(_mol("c1ccncc1"), 0, 1) == "ar"
    assert tripos.bond_type(_mol("CC#N"), 1, 2) == "3"
    with pytest.raises(ValueError):
        tripos.bond_type(m, 0, 3)


@pytest.mark.parametrize("smi", ["CB(C)C", "C[Se]C", "CC(=O)[O-]", "c1ccccc1[N+]#N", "[O-][n+]1ccccc1"])
def test_sybyl_unknown_raises(smi):
    from kitedock import tripos
    with pytest.raises(KiteError) as e:
        tripos.sybyl_types(_mol(smi))
    assert e.value.code == "E_SYBYL_TYPE"
    with pytest.raises(KiteError) as e:                   # örtük H: varsayılan tip yok
        tripos.sybyl_types(Chem.MolFromSmiles("CCO"))
    assert e.value.code == "E_SYBYL_TYPE"


def test_tripos_table_matches_json():
    from kitedock import tripos
    doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rows = doc["rows"]
    assert len(rows) == 76
    for page, n in ((991, 64), (992, 12)):
        assert [r["row"] for r in rows if r["page"] == page] == list(range(1, n + 1))
    first, last = rows[0], rows[-1]
    assert (first["i"], first["j"], first["k"], first["l"], first["bond_type"], first["k_kcal"], first["s"]) == \
        ("*", "C.1", "C.1", "*", "3", 0.0, 1)
    assert (last["page"], last["i"], last["j"], last["k"], last["l"], last["bond_type"], last["k_kcal"], last["s"]) == \
        (992, "C.2", "C.2", "C.3", "C.3", "1", 0.126, -3)
    assert (doc["default"]["k_kcal"], doc["default"]["s"]) == (tripos.DEFAULT_K, tripos.DEFAULT_S) == (0.2, 3)
    assert tripos.load_table()[0] == rows
    assert {r["bond_type"] for r in rows} == set(tripos.BOND_TYPES)


def test_build_table_tripos_butane():
    """Elle: bütan C1-C2 bağı; C-C-C-C tam eşleşme 0,5/3, H içeren dörtlüler "* C.3 C.3 H" 0,32/3."""
    from kitedock import torsion
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCC"))
    counts = {}
    tab = torsion.build_table(lig, source="tripos", match_counts=counts)
    assert counts == {"exact": 1, "wild": 8}                     # C-C-C-C ve sekiz H içeren dörtlü
    with pytest.raises(ValueError):
        torsion.build_table(lig, source="mmff", match_counts={})
    assert tab.shape == (len(lig.rot_bonds), 360) and lig.tors_heavy.all()
    x0, mol = lig.xyz0, lig.mol
    d = np.radians(np.arange(360.0))
    for t, (j, k) in enumerate(lig.rot_bonds):
        e = np.zeros(360)
        for a in mol.GetAtomWithIdx(j).GetNeighbors():
            for b in mol.GetAtomWithIdx(k).GetNeighbors():
                i, l = a.GetIdx(), b.GetIdx()
                if i == k or l == j:
                    continue
                kk = 0.5 if a.GetAtomicNum() == 6 and b.GetAtomicNum() == 6 else 0.32
                e += kk * (1 + np.cos(3 * (_dihedral(x0[i], x0[j], x0[k], x0[l]) + d)))
        assert np.allclose(tab[t], e, atol=1e-12)


def test_build_table_tripos_types_rigid_too():
    """Düzeltme turu 1: tripos tiplemesi koşulsuz; dönebilen bağı olmayan ligandda da tanınmayan atom hata verir."""
    from kitedock import torsion
    lig = Ligand.from_mol(Chem.MolFromSmiles("C[Se]C"))
    assert lig.rot_bonds == []
    assert torsion.build_table(lig, source="mmff").shape == (0, 360)
    with pytest.raises(KiteError) as e:
        torsion.build_table(lig, source="tripos")
    assert e.value.code == "E_SYBYL_TYPE"


def test_build_table_tripos_dev():
    from kitedock import torsion
    ids = evalkit.load_ids("tune")[:5]
    nonzero = 0
    for ident in ids:
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        tab = torsion.build_table(lig, source="tripos")
        assert tab.shape == (len(lig.rot_bonds), 360), ident
        assert np.all(np.isfinite(tab)), ident
        assert not np.any(tab[~lig.tors_heavy]), ident          # Korb denklem 9: terminal H donörleri hariç
        nonzero += int(np.any(tab[lig.tors_heavy]))
    assert nonzero > 0


@pytest.fixture(scope="module")
def objs(tune_ids):
    from kitedock.receptor import Receptor
    c = evalkit.load_case(tune_ids[0])
    return dict(case=c, lig=Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"])),
                rec=Receptor.from_pdbqt(c["receptor"]))


def test_grid_cache_key_ignores_tripos(objs, tmp_path):
    """Gerçek ikinci kaynakla: tripos ızgarası motor A önbellek dosyasını yeniden kullanır, tablo farklıdır."""
    from kitedock import torsion
    from kitedock.fastscore import GridScorer
    lig, rec, box = objs["lig"], objs["rec"], objs["case"]["box"]
    g1 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    g2 = GridScorer(rec, lig, box, cache_dir=tmp_path, torsion="tripos")
    assert not g1.from_cache and g2.from_cache and len(list(tmp_path.glob("*.npz"))) == 1
    assert np.array_equal(g1.grids, g2.grids)
    assert np.array_equal(g2.ref.tors_table, torsion.build_table(lig, source="tripos"))
    assert not np.array_equal(g1.ref.tors_table, g2.ref.tors_table)


def test_dock_tripos_workers(objs):
    """Çok işçili yol (işçi başlatıcısı initargs içindeki tors_source): 2 işçi 1 işçiyle aynı, motor A'dan farklı."""
    from kitedock.dock import dock
    from kitedock.ga_core import GAConfig
    from kitedock.scoreconfig import ScoreConfig
    small = GAConfig(pop=20, n_ops=3000)
    cfg = ScoreConfig(torsion="tripos", polish_evals=300)
    kw = dict(seed=3, n_runs=2, polish_evals=300, cfg=small)
    r1 = dock(objs["case"], workers=1, score_cfg=cfg, **kw)
    r2 = dock(objs["case"], workers=2, score_cfg=cfg, **kw)
    ra = dock(objs["case"], workers=1, **kw)
    assert not r1["errors"] and r1["poses"]

    def sig(r):
        return [(np.ascontiguousarray(p["xyz"]).tobytes(), p["exact"], p["grid"], p["run"]) for p in r["poses"]]
    assert sig(r1) == sig(r2)
    assert sig(r1) != sig(ra)
