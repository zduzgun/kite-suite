"""Görev 7: Nelder-Mead yerel iyileştirici (Korb 2009: NMS, ref-nmstol 0,0001; Ek Bilgi Tablo 1, M5)."""
import numpy as np
import pytest

from kitedock import evalkit
from kitedock.fastscore import GridScorer
from kitedock.ligand import Ligand
from kitedock.local import nelder_mead, refine_pose
from kitedock.receptor import Receptor


def test_nm_quadratic():
    target = np.arange(6, dtype=float)
    x, fx, n = nelder_mead(lambda x: float(np.sum((x - target) ** 2)), np.zeros(6), np.full(6, 0.5),
                           tol=1e-12, max_evals=2000)
    assert np.allclose(x, target, atol=1e-3) and n <= 2000 and fx < 1e-5


def test_nm_respects_budget():
    calls = []

    def f(x):
        calls.append(1)
        return float(np.sum(x ** 2))

    x, fx, n = nelder_mead(f, np.full(4, 3.0), np.full(4, 0.1), tol=1e-12, max_evals=50)
    assert n <= 50 and n == len(calls)


def test_nm_stops_on_tolerance():
    # Kesirsel aralık 2|fh - fl| / (|fh| + |fl| + 1e-10) < tol olunca bütçe dolmadan durur.
    x, fx, n = nelder_mead(lambda x: float(np.sum(x ** 2)) + 1.0, np.full(3, 2.0), np.full(3, 0.5),
                           tol=1e-4, max_evals=100000)
    assert n < 100000 and fx < 1.01


def test_nm_nonfinite_is_worse_than_any_finite():
    # Görev 6 incelemesi (NaN): sonlu olmayan değer en kötü kabul edilir, sonuç sonlu kalır.
    def f(x):
        return float("nan") if x[0] > 1.0 else float((x[0] - 2.0) ** 2 + x[1] ** 2)

    x, fx, n = nelder_mead(f, np.array([0.0, 1.0]), np.array([0.5, 0.5]), tol=1e-10, max_evals=500)
    assert np.isfinite(fx) and x[0] <= 1.0 and fx <= f(np.array([0.0, 1.0]))


@pytest.fixture(scope="module")
def case_objs(case):
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    rec = Receptor.from_pdbqt(case["receptor"])
    params = lig.fit(evalkit.Context(case).targets[0])[:3]
    return dict(lig=lig, scorer=GridScorer(rec, lig, case["box"]), params=params)


def test_refine_never_worsens(case_objs):
    lig, sc = case_objs["lig"], case_objs["scorer"]
    rotvec0, trans0, tors0 = case_objs["params"]
    rng = np.random.default_rng(20261003)
    for _ in range(5):
        rotvec = rotvec0 + rng.normal(0.0, 0.3, 3)
        trans = trans0 + rng.normal(0.0, 1.0, 3)
        tors = tors0 + rng.normal(0.0, 0.5, len(tors0))
        start = sc.score(lig.build(rotvec, trans, tors))
        before = sc.n_evals
        out = refine_pose(lig, sc, rotvec, trans, tors, max_evals=2000)
        assert out["score"] <= start
        assert out["n_evals"] == sc.n_evals - before and out["n_evals"] <= 2000
        assert np.allclose(out["xyz"], lig.build(out["rotvec"], out["trans"], out["tors"]))
        assert out["score"] == pytest.approx(sc.score(out["xyz"]), abs=1e-12)


def _rosen(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


@pytest.mark.parametrize("n", [2, 3, 5])
def test_nm_matches_scipy_sequence_without_restarts(n):
    # Görev 7-8 incelemesi: yeniden başlatma kapalıyken değerlendirme dizisi SciPy Nelder-Mead (adaptive=False,
    # aynı başlangıç simpleksi) ile birebir aynı; yansıma, genişleme, iç/dış daralma ve küçültme yolları sınanır.
    from scipy.optimize import minimize
    rng = np.random.default_rng(3 + n)
    x0 = rng.normal(size=n)
    step = np.full(n, 0.3)
    ours, theirs = [], []
    nelder_mead(lambda x: (ours.append(np.array(x, float)), _rosen(x))[1], x0, step, tol=0.0, max_evals=300,
                restarts=False)
    sim = np.vstack([x0] + [x0 + step[i] * np.eye(n)[i] for i in range(n)])
    minimize(lambda x: (theirs.append(np.array(x, float)), _rosen(x))[1], x0, method="Nelder-Mead",
             options=dict(initial_simplex=sim, maxfev=300, xatol=0.0, fatol=0.0, adaptive=False))
    m = min(len(ours), len(theirs), 200)
    assert m >= 150
    assert np.allclose(np.array(ours[:m]), np.array(theirs[:m]), atol=1e-9)


def test_nm_restart_never_worse_and_used():
    # Kullanıcı kararı (03.10.2026): aynı bütçe içinde en iyi noktadan yeniden başlatma.
    rng = np.random.default_rng(5)
    # Ön koşul: ilk çalışma bütçe dolmadan yakınsamalı (n=20 seçimi bütçeyi tüketiyordu, yeniden başlatmaya
    # yer kalmıyordu; bu fikstür 04.10.2026'da düzeltildi). n=10 ve 100 ötelemesiyle kesirsel ölçüt erken durur.
    n = 10
    scales = np.logspace(0.0, 3.0, n)
    target = rng.normal(size=n)

    def f(x):
        return 100.0 + float(np.sum(scales * (x - target) ** 2))

    x0, step = np.zeros(n), np.full(n, 0.5)
    _, f_no, n_no, info_no = nelder_mead(f, x0, step, tol=1e-4, max_evals=2000, restarts=False, return_info=True)
    assert info_no["hit_budget"] is False and info_no["restarts"] == 0 and n_no < 2000
    _, f_re, n_re, info = nelder_mead(f, x0, step, tol=1e-4, max_evals=2000, restarts=True, return_info=True)
    assert n_re <= 2000 and f_re < f_no and info["restarts"] >= 1 and info["hit_budget"] is False
    assert set(info) >= {"restarts", "hit_budget"}


def test_refine_reports_budget_flag(case_objs):
    lig, sc = case_objs["lig"], case_objs["scorer"]
    out = refine_pose(lig, sc, *case_objs["params"], max_evals=30)
    assert out["hit_budget"] is True and out["n_evals"] == 30
    out = refine_pose(lig, sc, *case_objs["params"], max_evals=2000)
    assert isinstance(out["hit_budget"], bool) and "restarts" in out
