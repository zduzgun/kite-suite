"""Görev 6: ızgaralı Numba skorer, referans skorerle eşdeğerlik (K1'in birim düzeyi)."""
import numpy as np
import pytest

from kitedock import evalkit
from kitedock.fastscore import GridScorer
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor
from kitedock.reference import TERM_KEYS, ReferenceScorer

# İlk dev vakası, Zn polihedron kolu (7A1P_QW2: ligand O, Zn'ye 2,07 Å) ve Mg denklem 14 kolu (6XAF_GDP).
# 6ZR8_QOZ kullanılmaz: Zn'yi nötr sülfonamid NH2 koordine eder; Tablo 1'e göre DONOR, metal terimi yok (STATE).
CASES = ["5SIS_JSM", "7A1P_QW2", "6XAF_GDP"]
NON_PLP = [k for k in TERM_KEYS if k != "plp"]
POLAR = ("hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch")


@pytest.fixture(scope="module", params=CASES)
def case_objs(request):
    c = evalkit.load_case(request.param)
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    rec = Receptor.from_pdbqt(c["receptor"])
    ref = ReferenceScorer(rec, lig, c["box"])
    grid = GridScorer(rec, lig, c["box"])
    rotvec, trans, tors, _ = lig.fit(evalkit.Context(c).targets[0])  # K0'daki etiketli kristal aday ile aynı
    return dict(id=request.param, case=c, lig=lig, rec=rec, ref=ref, grid=grid, params=(rotvec, trans, tors))


def near_crystal_poses(o, n, seed):
    rng = np.random.default_rng(seed)
    rotvec, trans, tors = o["params"]
    out = []
    for _ in range(n):
        out.append(o["lig"].build(rotvec + rng.normal(0.0, 0.1, 3), trans + rng.normal(0.0, 0.5, 3),
                                  tors + rng.normal(0.0, 0.3, len(tors))))
    return out


def test_grid_equals_reference_on_atoms_at_nodes(case_objs):
    g = case_objs["grid"]
    xyz = case_objs["lig"].build(*case_objs["params"])
    snapped = g.origin + np.round((xyz - g.origin) / g.spacing) * g.spacing
    assert abs(g.terms(snapped)["plp"] - case_objs["ref"].terms(snapped)["plp"]) < 1e-9


def test_nonplp_terms_exact(case_objs):
    polar_seen = 0.0
    for xyz in near_crystal_poses(case_objs, 50, 20261003):
        tg, tr = case_objs["grid"].terms(xyz), case_objs["ref"].terms(xyz)
        assert set(tg) == set(TERM_KEYS)
        for k in NON_PLP:
            assert abs(tg[k] - tr[k]) < 1e-9, (case_objs["id"], k, tg[k], tr[k])
        polar_seen += sum(abs(tr[k]) for k in POLAR)
    assert polar_seen > 0.0  # eşitlik boş (hep sıfır) terimler üzerinden sağlanmamalı


def test_metal_terms_exercised():
    # 7A1P_QW2 (Zn, polihedron) ve 6XAF_GDP (Mg, denklem 14) kristal yakınında metal terimi üretmeli.
    for ident, keys in (("7A1P_QW2", ("met_coord", "met_coord_ch")), ("6XAF_GDP", ("met", "met_ch"))):
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        ref = ReferenceScorer(Receptor.from_pdbqt(c["receptor"]), lig, c["box"])
        rotvec, trans, tors, _ = lig.fit(evalkit.Context(c).targets[0])
        t = ref.terms(lig.build(rotvec, trans, tors))
        assert sum(t[k] for k in keys) < 0.0, (ident, {k: t[k] for k in keys})


def test_grid_matches_reference_near_and_outside_edge(case_objs):
    # Kutu yüzü ve 3 Å dışı: IndexError yok, PLP dışı terimler birebir aynı (kural eşitliği). PLP farkı yalnız
    # trilineer enterpolasyondur; bu pozlar ağır çakışmalıdır (ligand atomu proteine 0,2 ile 0,5 Å), PLP konisi
    # diktir. Eşik max(1,0; |ref PLP| x %1): ilk koşudaki farklar (en büyük 3,9 / 585) görüldükten sonra konmuştur
    # (STATE). Bilimsel K1 eşikleri ayrıdır ve iyileştirilmiş pozlarda ölçülür.
    lig, box = case_objs["lig"], case_objs["case"]["box"]
    base = lig.build(*case_objs["params"])
    half = np.asarray(box["size_A"]) / 2.0
    for axis, shift in ((0, half[0]), (0, half[0] + 3.0), (1, -half[1] - 3.0)):
        delta = np.zeros(3)
        delta[axis] = shift
        xyz = base + np.asarray(box["center_A"]) + delta - base[case_objs["ref"].root_heavy].mean(axis=0)
        tg, tr = case_objs["grid"].terms(xyz), case_objs["ref"].terms(xyz)
        assert all(np.isfinite(v) for v in tg.values())
        for k in NON_PLP:
            assert abs(tg[k] - tr[k]) < 1e-9, (k, tg[k], tr[k])
        assert abs(tg["plp"] - tr["plp"]) <= max(1.0, 0.01 * abs(tr["plp"])), (axis, shift, tg["plp"], tr["plp"])


def test_ligand_fully_outside_coverage_has_zero_plp(case_objs):
    lig, box, ref = case_objs["lig"], case_objs["case"]["box"], case_objs["ref"]
    base = lig.build(*case_objs["params"])
    far = ref.cov_hi[0] + (base[:, 0].max() - base[:, 0].min()) + 5.0
    xyz = base + np.array([far - base[:, 0].min(), 0.0, 0.0])
    tg, tr = case_objs["grid"].terms(xyz), ref.terms(xyz)
    assert tg["plp"] == 0.0 and tr["plp"] == 0.0
    assert tg["site"] == pytest.approx(tr["site"], abs=1e-9) and tr["site"] > 50.0


def test_cache_roundtrip(tmp_path, case_objs):
    lig, rec, box = case_objs["lig"], case_objs["rec"], case_objs["case"]["box"]
    g1 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    g2 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    assert not g1.from_cache and g2.from_cache
    assert np.array_equal(g1.grids, g2.grids)
    xyz = lig.build(*case_objs["params"])
    assert g1.score(xyz) == g2.score(xyz)


def test_eval_counter(case_objs):
    g = GridScorer(case_objs["rec"], case_objs["lig"], case_objs["case"]["box"])
    xyz = case_objs["lig"].build(*case_objs["params"])
    for _ in range(10):
        g.score(xyz)
    assert g.n_evals == 10
    assert g.score(xyz) == pytest.approx(sum(g.terms(xyz).values()), abs=1e-12)


def test_cache_key_covers_plp_parameters(tmp_path, case_objs, monkeypatch):
    # İnceleme bulgusu (Görev 6): önbellek anahtarı PLP parametrelerini ve eşleme tablosunu kapsamalı; aksi halde
    # parametre değişince eski ızgara sessizce kullanılır.
    from kitedock import params as P
    lig, rec, box = case_objs["lig"], case_objs["rec"], case_objs["case"]["box"]
    g1 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    w = dict(P.M5, w_plp_bur=-0.15)
    assert not GridScorer(rec, lig, box, weights=w, cache_dir=tmp_path).from_cache
    monkeypatch.setitem(P.PLP, "buried", (3.4, 3.6, 4.5, 5.4))
    g2 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    assert not g2.from_cache and not np.array_equal(g1.grids, g2.grids)


def test_grid_interpolation_matches_reference_nodes(case_objs):
    # Düğüm dışı noktada ızgara PLP = referans PLP'nin 8 komşu düğümdeki değerlerinin trilineer enterpolasyonu.
    g, lig = case_objs["grid"], case_objs["lig"]
    ref = ReferenceScorer(case_objs["rec"], lig, case_objs["case"]["box"])
    ref.cov_hi = ref.cov_hi + 1.0   # son düğüm kapsamın üst köşesini aşabilir; düğüm değerleri kapsam kesilmeden alınır
    a = int(lig.heavy[0])
    # Diğer atomlar kapsam dışında ve birbirinden ayrık (aynı noktada olsalar dihedral NaN olur, referans hata verir).
    far = 1e4 + np.random.default_rng(1).uniform(0.0, 50.0, (lig.mol.GetNumAtoms(), 3))

    def plp_single(p, scorer):
        xyz = far.copy()
        xyz[a] = p
        return scorer.terms(xyz)["plp"]

    rng = np.random.default_rng(20261003)
    pts = [rng.uniform(g.ref.cov_lo, g.ref.cov_hi) for _ in range(25)] + [g.ref.cov_hi.copy(), g.ref.cov_lo.copy()]
    for p in pts:
        u = (p - g.origin) / g.spacing
        i0 = np.clip(np.floor(u).astype(int), 0, g.shape - 2)
        f = u - i0
        expect = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    wgt = (f[0] if dx else 1 - f[0]) * (f[1] if dy else 1 - f[1]) * (f[2] if dz else 1 - f[2])
                    node = g.origin + (i0 + np.array([dx, dy, dz])) * g.spacing
                    expect += wgt * plp_single(node, ref)
        assert abs(plp_single(p, g) - expect) < 1e-9


def test_prefilter_does_not_change_terms(case_objs, monkeypatch):
    import kitedock.fastscore as fs
    monkeypatch.setattr(fs, "PREFILTER_MARGIN", 1e9)
    g_all = fs.GridScorer(case_objs["rec"], case_objs["lig"], case_objs["case"]["box"])
    for xyz in near_crystal_poses(case_objs, 20, 7):
        ta, tf = g_all.terms(xyz), case_objs["grid"].terms(xyz)
        for k in TERM_KEYS:
            assert abs(ta[k] - tf[k]) < 1e-12, k
