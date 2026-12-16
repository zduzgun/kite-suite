"""Plan 8 Görev 4: Rust kromozom çözme ve GA döngüsü (PCG64)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
from test_package_rust_core import need_core  # noqa: E402
from test_package_rust_t1 import need_data  # noqa: E402


def _small():
    from kitedock.ga_core import GAConfig
    return GAConfig(n_ops=3000)


@need_core
@need_data
def test_rust_decode_codes_match():
    import b_t1
    for ident in b_t1.cases():
        r = b_t1.decode_diff(ident)
        assert r["code_match"] >= 0.999 and r["n_both_valid"] > 1000 and r["max_abs"] <= 1e-6, r


@need_core
@need_data
def test_rust_ga_deterministic():
    import b_t1
    from kite_judge.rust_engine import run_ga_rust
    prob = b_t1.problem(b_t1.cases()[0]).ga
    ss = np.random.SeedSequence(20260926).spawn(2)
    a, b = run_ga_rust(prob, ss[0], _small()), run_ga_rust(prob, ss[0], _small())
    c = run_ga_rust(prob, ss[1], _small())
    for k in ("chroms", "grid_scores", "rts", "niche", "xyz"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert not np.array_equal(a.chroms, c.chroms)


@need_core
@need_data
def test_rust_ga_counters():
    import b_t1
    from kite_judge.rust_engine import load_core, run_ga_rust
    prob = b_t1.problem(b_t1.cases()[0]).ga
    cfg = _small()
    r = run_ga_rust(prob, np.random.SeedSequence(20260926), cfg)
    assert r.n_ops == cfg.n_ops and int(r.ops_by_kind.sum()) == cfg.n_ops
    assert r.n_evals == r.n_init_evals + r.n_children - r.n_dup
    assert r.chroms.shape == (cfg.n_islands * cfg.pop, prob.spec.length) and np.all(np.isfinite(r.grid_scores))
    sc = load_core().Scorer(prob.sargs)
    assert all(r.grid_scores[i] == sc.score(r.xyz[i]) for i in range(len(r.grid_scores)))
    assert r.init_best >= r.grid_scores.min()


@need_core
@need_data
def test_rust_no_fit_is_run_error():
    import b_t1
    from kite_judge.rust_engine import run_ga_rust
    from kitedock.chromosome import FitError
    prob = b_t1.problem(b_t1.cases()[0]).ga
    d = list(prob.dargs)
    for i in (17, 18, 19):
        d[i] = np.zeros_like(d[i])
    fake = SimpleNamespace(spec=prob.spec, dargs=tuple(d), sargs=prob.sargs, niche_idx=prob.niche_idx,
                           mut_genes=prob.mut_genes, scorer=prob.scorer)
    with pytest.raises(FitError) as e:
        run_ga_rust(fake, np.random.SeedSequence(1), _small())
    assert e.value.code == "E_NO_FIT"


@need_core
@need_data
def test_rust_ga_quality_smoke():
    import b_t1
    import kite_judge_pool as KP
    from kite_judge.rust_engine import run_ga_rust
    from kitedock.ga_core import GAConfig, run_ga
    prob = b_t1.problem(b_t1.cases()[0]).ga
    cfg = GAConfig(**KP.motor_a_config()["cfg"])
    seeds = np.random.SeedSequence(20260926).spawn(10)
    nb = np.median([run_ga(prob, s, cfg).grid_scores.min() for s in seeds])
    rs = np.median([run_ga_rust(prob, s, cfg).grid_scores.min() for s in seeds])
    assert rs <= nb + 1.0, (rs, nb)
