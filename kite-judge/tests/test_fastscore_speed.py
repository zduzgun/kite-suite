"""Hızlandırma eşdeğerliği (kullanıcı kararı 04.10.2026): yeni Numba skor çekirdeği, donmuş eski kopyayla
(fastscore_ref_v1, commit 42cc6fa) aynı girdilerde bit düzeyinde aynı 11 terimi verir."""
import numpy as np
import pytest

import fastscore_ref_v1 as REF
from kitedock import evalkit
from kitedock.fastpose import PoseBuilder
from kitedock.fastscore import _all_terms, _dihedral, _trilinear
from kitedock.ga_core import GAConfig, GAProblem, run_ga
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor

CASES = ("5SIS_JSM", "7RPZ_6IC", "8E77_ULP")


def poses_for(ident):
    c = evalkit.load_case(ident)
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    pr = GAProblem.build(lig, Receptor.from_pdbqt(c["receptor"]), c["box"], cache_dir=evalkit.CACHE / "grids")
    r = run_ga(pr, np.random.SeedSequence(1), GAConfig(pop=20, n_ops=2000))
    rng = np.random.default_rng(2)
    out = [np.ascontiguousarray(x) for x in r.xyz]
    out += [np.ascontiguousarray(x + rng.normal(scale=0.3, size=x.shape)) for x in r.xyz]   # eşik çevresi
    ctr = np.array(c["box"]["center_A"]) - pr.builder.arrays["center"]
    half = np.array(c["box"]["size_A"]) / 2
    for k in range(200):
        tr = ctr + rng.uniform(-1.5, 1.5, 3) * half * (3.0 if k % 10 == 0 else 1.0)   # bazıları kutu dışında
        out.append(pr.builder.build(rng.normal(size=3), tr, rng.uniform(-np.pi, np.pi, pr.spec.n_tors)))
    return pr, out


@pytest.mark.parametrize("ident", CASES)
def test_all_terms_bit_identical(ident):
    pr, poses = poses_for(ident)
    args = pr.scorer._args
    t_new = np.array([_all_terms(x, *args) for x in poses])
    t_ref = np.array([REF._all_terms(x, *args) for x in poses])
    assert np.array_equal(t_new, t_ref)
    assert (t_ref[:, 1] < 0).any() and (t_ref[:, 8] > 0).any() and (t_ref[:, 9] != 0).any()   # yollar sınandı


def test_kernels_bit_identical():
    rng = np.random.default_rng(4)
    for _ in range(2000):
        p = [rng.normal(scale=3.0, size=3) for _ in range(4)]
        assert _dihedral(*p) == REF._dihedral(*p)
    g = rng.normal(size=(7, 6, 5))
    o, h, shape = np.array([1.0, -2.0, 0.5]), 0.3, np.array([7, 6, 5], dtype=np.int64)
    for _ in range(2000):
        p = o + rng.uniform(-0.5, 2.5, 3)
        assert _trilinear(g, p, o, h, shape) == REF._trilinear(g, p, o, h, shape)
