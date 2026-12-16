"""Plan 2 Görev 4: Numba GA çekirdeği (Jones 1997 ada modeli; sapmalar PLAN2 1, 5, 6, 7 ve inceleme kararları)."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor


@pytest.fixture(scope="module")
def rec_box(case):
    return Receptor.from_pdbqt(case["receptor"]), case["box"]


@pytest.fixture(scope="module")
def problem(case, rec_box):
    from kitedock.ga_core import GAProblem
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    return GAProblem.build(lig, rec_box[0], rec_box[1], cache_dir=evalkit.CACHE / "grids")


def small(**kw):
    from kitedock.ga_core import GAConfig
    return GAConfig(**({"n_islands": 5, "pop": 20, "n_ops": 3000} | kw))


def test_config_defaults_are_jones_1997():
    from kitedock.ga_core import GAConfig
    c = GAConfig()
    assert (c.n_islands, c.pop, c.n_ops) == (5, 100, 100_000)
    assert (c.p_cross, c.p_mut, c.p_migr) == (0.475, 0.475, 0.05) and c.sel_pressure == 1.1 and c.niche_rmsd == 1.0


def test_rank_weights():
    from kitedock.ga_core import rank_weights
    w = rank_weights(100, 1.1)
    assert w.sum() == pytest.approx(100.0) and w[0] == pytest.approx(1.1) and w[-1] == pytest.approx(0.9)
    assert np.allclose(np.diff(w), np.diff(w)[0]) and w[0] / w.mean() == pytest.approx(1.1)


def test_niche_replacement_rule():
    from kitedock.ga_core import insert_nb
    def island():
        chroms = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5]], dtype=np.int64)
        scores = np.array([1.0, 2.0, 3.0, 4.0])
        niche = np.array([[[0.0, 0, 0]], [[0.5, 0, 0]], [[10.0, 0, 0]], [[20.0, 0, 0]]])
        return chroms, scores, niche, np.zeros((4, 4, 3))
    child, crt = np.array([9, 9, 9], dtype=np.int64), np.ones((4, 3))
    c, s, n, r = island()                                    # nişte 2 birey: nişin en kötüsü (indeks 1)
    assert insert_nb(c, s, n, r, child, 0.5, np.array([[0.2, 0, 0]]), crt, 1.0) == 1
    assert np.array_equal(c[1], child) and s[1] == 0.5 and np.array_equal(r[1], crt)
    c, s, n, r = island()                                    # nişte 1 birey: adanın en kötüsü (indeks 3)
    assert insert_nb(c, s, n, r, child, 0.5, np.array([[10.3, 0, 0]]), crt, 1.0) == 0
    assert np.array_equal(c[3], child) and np.array_equal(c[2], [2, 3, 4])
    c, s, n, r = island()                                    # kopya: alınmaz (Jones 1997 Şekil 9)
    assert insert_nb(c, s, n, r, np.array([0, 1, 2], dtype=np.int64), -5.0, np.array([[30.0, 0, 0]]), crt, 1.0) == 2
    assert np.array_equal(s, [1.0, 2.0, 3.0, 4.0])


def test_ga_deterministic(problem):
    from kitedock.ga_core import run_ga
    r1 = run_ga(problem, np.random.SeedSequence(1), small())
    r2 = run_ga(problem, np.random.SeedSequence(1), small())
    r3 = run_ga(problem, np.random.SeedSequence(2), small())
    assert np.array_equal(r1.chroms, r2.chroms) and np.array_equal(r1.grid_scores, r2.grid_scores)
    assert np.array_equal(r1.rts, r2.rts) and not np.array_equal(r1.chroms, r3.chroms)


def test_budget_counts(problem):
    from kitedock.ga_core import run_ga
    r = run_ga(problem, np.random.SeedSequence(3), small(n_ops=5000))
    k = r.ops_by_kind
    assert r.n_ops == 5000 and k.sum() == 5000
    assert abs(k[0] / 5000 - 0.475) < 0.025 and abs(k[1] / 5000 - 0.475) < 0.025 and abs(k[2] / 5000 - 0.05) < 0.012
    assert r.n_children == 2 * k[0] + k[1] and r.n_evals == r.n_init_evals + r.n_children - r.n_dup and r.n_dup >= 0 and r.n_init_evals >= 100
    assert r.chroms.shape == (100, problem.spec.length) and r.rts.shape == (100, 4, 3)


def test_best_never_lost_and_improves(problem):
    from kitedock.ga_core import run_ga
    r = run_ga(problem, np.random.SeedSequence(4), small(n_ops=5000))
    assert r.best_violations == 0
    assert np.isfinite(r.grid_scores).all() and r.grid_scores.min() < r.init_best


def test_rigid_ligand_ga_runs(rec_box):
    from kitedock.ga_core import GAProblem, run_ga
    lig = Ligand.from_mol(Chem.MolFromSmiles("c1ccncc1"))
    assert len(lig.rot_bonds) == 0
    pr = GAProblem.build(lig, rec_box[0], rec_box[1], cache_dir=evalkit.CACHE / "grids")
    assert pr.spec.n_tors == 0 and pr.spec.use_hyd
    r = run_ga(pr, np.random.SeedSequence(5), small(n_ops=1000))
    assert r.n_ops == 1000 and np.isfinite(r.grid_scores).all()


def test_niche_atoms(problem, rec_box):
    from kitedock.ga_core import GAProblem
    polar = set(problem.ls.acc_idx.tolist()) | set(problem.ls.don_h[:, 1].tolist())
    assert set(problem.niche_idx.tolist()) == polar and len(polar) >= 3
    lig = Ligand.from_mol(Chem.MolFromSmiles("c1ccncc1"))          # 1 polar atom: tüm ağır atomlar (SOURCE_GAP)
    pr = GAProblem.build(lig, rec_box[0], rec_box[1], cache_dir=evalkit.CACHE / "grids")
    assert np.array_equal(np.sort(pr.niche_idx), np.sort(lig.heavy))


def test_repair_nb_distinct_rule():
    """Numba onarımı Python kuralıyla aynı: en az 3 farklı (sınıf, hedef), torsiyonlar değişmez, dolu sınıfa dokunmaz."""
    from types import SimpleNamespace
    from kitedock.chromosome import ChromSpec
    from kitedock.ga_core import repair_nb, seed_nb
    from kitedock.site import LigandSites
    lig = Ligand.from_mol(Chem.MolFromSmiles("OC(=O)CC(=O)N"))
    e3 = np.zeros((0, 3))
    spec = ChromSpec(len(lig.rot_bonds), LigandSites(lig), SimpleNamespace(don_pts=np.eye(3)[:2], acc_pts=np.eye(3) * 2, hyd_pts=e3))
    rng = np.random.default_rng(13)
    seed_nb(13)
    for i in range(300):
        c = np.empty(spec.length, dtype=np.int64)
        c[:spec.n_tors] = rng.integers(0, 256, size=spec.n_tors)
        c[spec.n_tors:] = rng.integers(-1, spec.alpha) if i % 2 else np.arange(len(spec.alpha)) % 2
        t0 = c[:spec.n_tors].copy()
        repair_nb(c, spec.n_tors, spec.alpha, spec.gene_class)
        m = c[spec.n_tors:]
        assert np.array_equal(c[:spec.n_tors], t0) and np.all(m >= -1) and np.all(m < np.maximum(spec.alpha, 1))
        assert len({(int(k), int(v)) for k, v in zip(spec.gene_class, m) if v >= 0}) >= 3


def test_ga_scores_match_python_scorer(problem):
    """Çekirdeğin skorladığı poz ve skor, Python yolundan (GridScorer.score) aynı; GA'dan sonra Python çağrısı çalışır
    (Görev 5'te bayat Numba önbelleği bu yolu kırmıştı)."""
    from kitedock.ga_core import run_ga
    r = run_ga(problem, np.random.SeedSequence(6), small(n_ops=500))
    for i in np.argsort(r.grid_scores)[:5]:
        assert problem.scorer.score(r.xyz[i]) == pytest.approx(r.grid_scores[i], abs=1e-9)


def _bits(c, n_tors):
    return "".join(format(int(b), "08b") for b in c[:n_tors])


def test_crossover_one_point_per_segment(problem):
    """İnceleme 04.10.2026: torsiyon bit dizisi MSB önce tek kesim; her eşleme parçası ayrı tek kesim; c2 tümleyen."""
    from kitedock.ga_core import _crossover, seed_nb
    sp = problem.spec
    L = sp.length
    p1 = np.full(L, 1, dtype=np.int64)
    p2 = np.zeros(L, dtype=np.int64)
    p1[:sp.n_tors] = 0xFF
    segs = [(sp.n_tors, sp.o_don), (sp.o_don, sp.o_hyd), (sp.o_hyd, L)]
    seed_nb(21)
    cuts = set()
    for _ in range(200):
        c1, c2 = np.empty(L, dtype=np.int64), np.empty(L, dtype=np.int64)
        _crossover(p1, p2, c1, c2, sp.n_tors, sp.o_don, sp.o_hyd, L)
        b1, b2 = _bits(c1, sp.n_tors), _bits(c2, sp.n_tors)
        k = b1.count("1")
        assert b1 == "1" * k + "0" * (8 * sp.n_tors - k) and 1 <= k <= 8 * sp.n_tors - 1
        assert b2 == "0" * k + "1" * (8 * sp.n_tors - k)
        cuts.add(k)
        for a, b in segs:
            m1, m2 = c1[a:b], c2[a:b]
            j = int(m1.sum())
            assert np.array_equal(m1, [1] * j + [0] * (b - a - j)) and np.array_equal(m2, 1 - m1)
            if b - a > 1:
                assert 1 <= j <= b - a - 1
    assert len(cuts) > 10


def test_mutation_single_gene(problem):
    from kitedock.ga_core import _mutate, seed_nb
    sp = problem.spec
    rng = np.random.default_rng(3)
    from kitedock.chromosome import random_chromosome
    seed_nb(22)
    for _ in range(300):
        c0 = random_chromosome(sp, rng)
        c = c0.copy()
        _mutate(c, sp.n_tors, sp.alpha, problem.mut_genes)
        diff = np.nonzero(c != c0)[0]
        assert len(diff) <= 1
        if len(diff) and diff[0] < sp.n_tors:
            x = int(c[diff[0]] ^ c0[diff[0]])
            assert x & (x - 1) == 0 and 0 <= c[diff[0]] < 256
        m = c[sp.n_tors:]
        assert np.all(m >= -1) and np.all(m < np.maximum(sp.alpha, 1))


def test_run_ga_invariants(problem):
    """Ada içinde kopya yok; niş koordinatları pozdan; kromozom yeniden çözülünce aynı R, t ve poz."""
    from kitedock.chromosome import decode_nb
    from kitedock.ga_core import run_ga
    cfg = small(n_ops=2000)
    r = run_ga(problem, np.random.SeedSequence(8), cfg)
    for isl in range(cfg.n_islands):
        block = r.chroms[isl * cfg.pop:(isl + 1) * cfg.pop]
        assert len({tuple(x) for x in block}) == cfg.pop
    assert np.array_equal(r.niche, r.xyz[:, problem.niche_idx])
    out, rt = np.empty_like(r.xyz[0]), np.empty((4, 3))
    for i in range(0, len(r.chroms), 7):
        assert decode_nb(r.chroms[i], *problem.dargs, out, rt) > 0
        assert np.array_equal(rt, r.rts[i]) and np.array_equal(out, r.xyz[i])


def test_ga_improves_over_random(problem):
    """PLAN2 Görev 4: 5000 operasyonluk GA'nın en iyisi, bağımsız 500 rastgele bireyin en iyisinden düşük."""
    from kitedock.chromosome import decode_nb, random_chromosome
    from kitedock.ga_core import run_ga
    rng = np.random.default_rng(9)
    out, rt = np.empty((len(problem.dargs[0]), 3)), np.empty((4, 3))
    best = np.inf
    for _ in range(500):
        if decode_nb(random_chromosome(problem.spec, rng), *problem.dargs, out, rt) > 0:
            best = min(best, problem.scorer.score(out))
    r = run_ga(problem, np.random.SeedSequence(10), small(n_ops=5000))
    assert r.grid_scores.min() < best
