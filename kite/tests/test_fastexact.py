"""Plan 4 Görev 4b: Numba ile hızlandırılmış kesin (ızgarasız) ChemPLP skoru (fastexact.ExactFastScorer) ve kesin
skorda Numba Nelder-Mead cilası (fastlocal.refine_pose_exact).

Doğruluk ölçütü saf Python ReferenceScorer: her terim ve toplam mutlak 1e-8 içinde (yalnız toplama sırası farkı).
Pozlar: K3 dondurmasının KITE pozları (artifacts/20261004T202817Z_k3/runs/<id>/s*/poses.sdf; ligand atom sırası) ve
kütüphane dışı pozlar (K3 pozlarına 0,3 Å gürültü, rastgele dönme/öteleme/torsiyon; bazıları kutu dışında)."""
import time

import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.errors import KiteError
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor
from kitedock.reference import TERM_KEYS, ReferenceScorer

TOL = 1e-8
K3_RUNS = evalkit.ROOT / "artifacts/20261004T202817Z_k3/runs"
SOURCES = ("mmff", "tripos", "etkdg")


def _load(ident):
    c = evalkit.load_case(ident)
    return c, Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"])), Receptor.from_pdbqt(c["receptor"])


def _k3_poses(ident, lig):
    """K3'ün bu vakadaki tüm KITE pozları (3 tohum x en çok 9), ligand atom sırasında."""
    out = []
    z = [a.GetAtomicNum() for a in lig.mol.GetAtoms()]
    for sd in sorted((K3_RUNS / ident).glob("s*/poses.sdf")):
        for m in Chem.SDMolSupplier(str(sd), removeHs=False, sanitize=False):
            assert [a.GetAtomicNum() for a in m.GetAtoms()] == z
            out.append(np.ascontiguousarray(m.GetConformer().GetPositions(), dtype=np.float64))
    return out


def _poses(ident, c, lig, seed):
    """K3 pozları + gürültülü kopyaları (eşik çevresi) + 20 rastgele poz (her beşinciden biri kutudan uzakta)."""
    rng = np.random.default_rng(seed)
    k3 = _k3_poses(ident, lig)
    out = list(k3) + [np.ascontiguousarray(x + rng.normal(scale=0.3, size=x.shape)) for x in k3]
    ctr = np.asarray(c["box"]["center_A"], dtype=np.float64) - lig.center
    half = np.asarray(c["box"]["size_A"], dtype=np.float64) / 2.0
    for k in range(20):
        tr = ctr + rng.uniform(-1.0, 1.0, 3) * half * (3.0 if k % 5 == 0 else 1.0)
        out.append(np.ascontiguousarray(lig.build(rng.normal(size=3), tr,
                                                  rng.uniform(-np.pi, np.pi, len(lig.rot_bonds)))))
    return k3, out


def _compare(fast, ref, poses):
    """Terim başına en büyük mutlak fark ve referans terim dizisi."""
    diffs = dict.fromkeys(TERM_KEYS + ("total",), 0.0)
    rows = []
    for x in poses:
        tf, tr = fast.terms(x), ref.terms(x)
        assert set(tf) == set(TERM_KEYS) == set(tr)
        for k in TERM_KEYS:
            diffs[k] = max(diffs[k], abs(tf[k] - tr[k]))
        diffs["total"] = max(diffs["total"], abs(fast.score(x) - ref.score(x)))
        rows.append([tr[k] for k in TERM_KEYS])
    return diffs, np.array(rows)


def test_fastexact_matches_reference(record_property):
    """5 tune vakası, vaka başına en az 50 poz, üç torsiyon kaynağı: her terim ve toplam 1e-8 içinde. Izgaralı skorerle
    aynı hazırlık verisi (PLP dışı çekirdek argümanları GridScorer ile özdeş)."""
    from kitedock.fastexact import ExactFastScorer
    from kitedock.fastscore import GridScorer
    worst = dict.fromkeys(TERM_KEYS + ("total",), 0.0)
    seen = np.zeros(len(TERM_KEYS))
    n_poses = 0
    for n, ident in enumerate(evalkit.load_ids("tune")[:5]):
        c, lig, rec = _load(ident)
        k3, poses = _poses(ident, c, lig, 100 + n)
        assert len(k3) >= 9 and len(poses) >= 50
        g = GridScorer(rec, lig, c["box"], cache_dir=evalkit.CACHE / "grids")
        for source in SOURCES:
            try:
                ref = ReferenceScorer(rec, lig, c["box"], torsion=source)
            except KiteError as e:                                       # ör. E_SYBYL_TYPE: iki yol aynı hatayı verir
                with pytest.raises(KiteError) as e2:
                    ExactFastScorer(rec, lig, c["box"], torsion=source)
                assert e2.value.code == e.code
                continue
            fast = ExactFastScorer(rec, lig, c["box"], torsion=source)
            if source == "mmff":
                e_args, s_args = fast._args
                assert len(s_args) == len(g._args) == 36
                for i, (a, b) in enumerate(zip(s_args, g._args)):
                    if i not in (2, 3, 4, 5):                            # ızgara, başlangıç, aralık, boyut
                        assert np.array_equal(np.asarray(a), np.asarray(b)), i
            diffs, rows = _compare(fast, ref, poses)
            for k, v in diffs.items():
                worst[k] = max(worst[k], v)
                assert v <= TOL, (ident, source, k, v)
            seen += np.any(rows != 0.0, axis=0)
            n_poses += len(poses)
            assert fast.n_evals == len(poses)
    print("\nen büyük mutlak fark:", {k: f"{v:.2e}" for k, v in worst.items()}, "poz:", n_poses)
    record_property("max_abs_diff", {k: float(v) for k, v in worst.items()})
    record_property("n_pose_evals", n_poses)
    nz = dict(zip(TERM_KEYS, seen))
    for k in ("plp", "hb", "clash", "tors", "site"):                    # eşitlik boş terimler üzerinden sağlanmamalı
        assert nz[k] > 0, k


def test_fastexact_outside_box():
    """Kutu dışı atomlar: kısmen kutu dışında, kapsam (kutu ± GRID_PAD) sınırında ve tamamen uzakta pozlar; c_site ve
    PLP kapsam kuralı referansla aynı. Uzak pozda PLP 0 ve c_site sabiti eklenir; hücre listesi dışına taşan atom güvenli."""
    from kitedock import params as P
    from kitedock.fastexact import ExactFastScorer
    ident = evalkit.load_ids("tune")[0]
    c, lig, rec = _load(ident)
    ref, fast = ReferenceScorer(rec, lig, c["box"]), ExactFastScorer(rec, lig, c["box"])
    x0 = _k3_poses(ident, lig)[0]
    half = np.asarray(c["box"]["size_A"], dtype=np.float64) / 2.0
    poses = [x0]
    for axis in range(3):
        for sign in (-1.0, 1.0):
            for shift in (half[axis] * 0.5, half[axis], half[axis] + P.GRID_PAD * 0.5, half[axis] + P.GRID_PAD + 1.0,
                          30.0, 1e4):
                d = np.zeros(3)
                d[axis] = sign * shift
                poses.append(np.ascontiguousarray(x0 + d))
    diffs, rows = _compare(fast, ref, poses)
    assert all(v <= TOL for v in diffs.values()), diffs
    site = rows[:, TERM_KEYS.index("site")]
    assert (site >= P.SITE_CONST).sum() > 0 and (site < P.SITE_CONST).sum() > 0
    far = fast.terms(np.ascontiguousarray(x0 + 1e4))
    assert far["plp"] == 0.0 and far["site"] > P.SITE_CONST
    assert abs(rows[:, 0]).max() > 0.0


def _starts(ident, n):
    """(DockProblem, [(rotvec, trans, tors)]): küçük GA koşusunun nişleri farklı en iyi n adayı (test_exact_polish ile aynı)."""
    from kitedock.chromosome import byte_to_delta, rt_to_params
    from kitedock.dock import DockProblem, select_candidates
    from kitedock.ga_core import GAConfig, run_ga
    pr = DockProblem.from_case(evalkit.load_case(ident))
    cfg = GAConfig(pop=20, n_ops=3000)
    res = run_ga(pr.ga, np.random.SeedSequence(11), cfg)
    center, nt = pr.ga.builder.arrays["center"], pr.ga.spec.n_tors
    out = []
    for i in select_candidates(res, cfg.n_keep, cfg.niche_rmsd)[:n]:
        rv, tr = rt_to_params(res.rts[i], center)
        out.append((rv, tr, byte_to_delta(res.chroms[i, :nt])))
    return pr, out


def test_refine_pose_exact_matches_python(record_property):
    """Aynı başlangıçtan Python local.refine_pose + ReferenceScorer ile aynı son skor (1e-8), aynı değerlendirme
    sayısı, yeniden başlatma ve bütçe durumu. Kayan nokta toplama sırası farkı Nelder-Mead yolunu ayırırsa (sıralamada
    eşitliğe çok yakın bir karşılaştırma) yalnız son skorun Python yolundan kötü olmadığı denetlenir ve fark kayda geçer."""
    from kitedock.fastexact import ExactFastScorer
    from kitedock.fastlocal import refine_pose_exact
    from kitedock.local import refine_pose
    pr, starts = _starts(evalkit.load_ids("tune")[0], 2)
    rv, tr, to = starts[0]
    starts.append((rv, tr + np.array([25.0, 0.0, 0.0]), to))           # kutu dışı başlangıç
    fast = ExactFastScorer(pr.rec, pr.lig, pr.case["box"])
    rows, same = [], 0
    for k, (rv, tr, to) in enumerate(starts):
        for budget in ((60, 2000) if k < 2 else (300,)):
            a = refine_pose(pr.ga.builder, pr.exact, rv, tr, to, max_evals=budget)
            n0 = fast.n_evals
            b = refine_pose_exact(pr.ga.builder, fast, rv, tr, to, max_evals=budget)
            assert set(a) == set(b) and fast.n_evals - n0 == b["n_evals"] <= budget
            assert np.array_equal(b["xyz"], pr.ga.builder.build(b["rotvec"], b["trans"], b["tors"]))
            assert abs(b["score"] - pr.exact.score(b["xyz"])) <= TOL
            ident = (a["n_evals"], a["restarts"], a["hit_budget"]) == (b["n_evals"], b["restarts"], b["hit_budget"]) \
                and abs(a["score"] - b["score"]) <= TOL and np.allclose(a["xyz"], b["xyz"], rtol=0.0, atol=1e-6)
            if not ident:
                assert b["score"] <= a["score"] + TOL, (k, budget, a["score"], b["score"])
            same += int(ident)
            rows.append(dict(start=k, budget=budget, same_path=bool(ident), py_score=a["score"], nb_score=b["score"],
                             diff=b["score"] - a["score"], py_evals=a["n_evals"], nb_evals=b["n_evals"],
                             hit_budget=b["hit_budget"]))
    print(f"\naynı yol: {same}/{len(rows)}")
    for r in rows:
        print("  ", r)
    record_property("nm_same_path", f"{same}/{len(rows)}")
    record_property("nm_rows", rows)


def test_fastexact_speed(record_property):
    """Ölçüm, kapı değil: değerlendirme başına süre (sıcak). Numba kesin skor (Python çağrısıyla ve Nelder-Mead içinde),
    ızgaralı skor ve saf Python referans."""
    from kitedock.fastexact import ExactFastScorer
    from kitedock.fastlocal import refine_pose_exact
    from kitedock.fastscore import GridScorer
    from kitedock.fastpose import PoseBuilder
    ident = evalkit.load_ids("tune")[0]
    c, lig, rec = _load(ident)
    poses = _k3_poses(ident, lig)
    ref = ReferenceScorer(rec, lig, c["box"])
    fast = ExactFastScorer(rec, lig, c["box"])
    grid = GridScorer(rec, lig, c["box"], cache_dir=evalkit.CACHE / "grids")

    def per_eval(f, reps):
        f(poses[0])                                                       # ısıtma (derleme ya da önbellek yükü)
        t0 = time.perf_counter()
        for _ in range(reps):
            for x in poses:
                f(x)
        return (time.perf_counter() - t0) / (reps * len(poses))

    us = dict(exact_numba=per_eval(fast.score, 200) * 1e6, grid_numba=per_eval(grid.score, 200) * 1e6,
              reference_python=per_eval(ref.score, 2) * 1e6)
    b = PoseBuilder(lig)
    rv, tr, to = np.zeros(3), poses[0][lig.heavy].mean(axis=0) - lig.center, np.zeros(len(lig.rot_bonds))
    refine_pose_exact(b, fast, rv, tr, to, max_evals=50)
    t0 = time.perf_counter()
    p = refine_pose_exact(b, fast, rv, tr, to, max_evals=5000)
    us["exact_numba_in_nm"] = (time.perf_counter() - t0) / p["n_evals"] * 1e6
    print("\nµs/değerlendirme:", {k: round(v, 2) for k, v in us.items()},
          f"hızlanma (referans/kesin Numba): {us['reference_python'] / us['exact_numba']:.0f}x")
    record_property("us_per_eval", us)
    assert all(np.isfinite(v) and v > 0 for v in us.values())
