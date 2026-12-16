"""Sonucu koruyan hızlandırma 2: Numba Nelder-Mead cilası, local.refine_pose + PoseBuilder + GridScorer yoluyla bit
düzeyinde aynı sonucu verir (x, skor, değerlendirme sayısı, yeniden başlatma, bütçe durumu, poz)."""
import numpy as np
import pytest

from kitedock import evalkit
from kitedock.chromosome import byte_to_delta, rt_to_params
from kitedock.fastlocal import np_sum, refine_pose_fast
from kitedock.ga_core import GAConfig, GAProblem, run_ga
from kitedock.ligand import Ligand
from kitedock.local import refine_pose
from kitedock.receptor import Receptor


def test_np_sum_matches_numpy():
    rng = np.random.default_rng(1)
    for n in list(range(0, 40)) + [11] * 200:
        a = rng.normal(scale=10.0 ** rng.integers(-3, 4), size=n) * (rng.random(n) < 0.7)
        assert np_sum(a) == a.sum()


@pytest.mark.parametrize("ident", ["5SIS_JSM", "7RPZ_6IC", "8E77_ULP"])
def test_refine_pose_fast_bit_identical(ident):
    c = evalkit.load_case(ident)
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    pr = GAProblem.build(lig, Receptor.from_pdbqt(c["receptor"]), c["box"], cache_dir=evalkit.CACHE / "grids")
    r = run_ga(pr, np.random.SeedSequence(3), GAConfig(pop=20, n_ops=2000))
    center = pr.builder.arrays["center"]
    starts = []
    for i in np.argsort(r.grid_scores)[:4]:
        rv, tr = rt_to_params(r.rts[i], center)
        starts.append((rv, tr, byte_to_delta(r.chroms[i, :pr.spec.n_tors])))
    rv, tr, to = starts[0]
    starts.append((rv, tr + np.array([25.0, 0.0, 0.0]), to))       # kutu dışı başlangıç
    for k, (rv, tr, to) in enumerate(starts):
        for budget in (1, 2, 9, 60, 400, 3000):
            rs = bool(k % 2 == 0 or budget != 400)
            a = refine_pose(pr.builder, pr.scorer, rv, tr, to, max_evals=budget, restarts=rs)
            b = refine_pose_fast(pr.builder, pr.scorer, rv, tr, to, max_evals=budget, restarts=rs)
            for key in ("rotvec", "trans", "tors", "xyz"):
                assert np.array_equal(a[key], b[key]), (ident, k, budget, key)
            assert (a["score"], a["n_evals"], a["hit_budget"], a["restarts"]) == \
                   (b["score"], b["n_evals"], b["hit_budget"], b["restarts"]), (ident, k, budget)
