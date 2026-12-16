"""Plan 8 Görev 3: T1 (a) ızgara skoru ve (b) poz kurma, Rust ile Numba (DESIGN_E 3)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
from test_package_rust_core import need_core  # noqa: E402

need_data = pytest.mark.skipif(not (ROOT / "data/prepared_pb1/cases").is_dir(), reason="yerel veri yok")


@need_core
@need_data
def test_rust_terms_match_numba():
    import b_t1
    for ident in b_t1.cases():
        r = b_t1.terms_diff(ident)
        assert r["n"] == 2000 and r["max_abs"] <= 1e-6, r


@need_core
@need_data
def test_rust_build_xyz_match():
    import b_t1
    for ident in b_t1.cases():
        r = b_t1.build_diff(ident)
        assert r["max_abs"] <= 1e-9, r


@need_core
@need_data
def test_rust_nonfinite_is_inf():
    import b_t1
    from kite_judge.rust_engine import load_core
    from kitedock.fastscore import _all_terms
    prob = b_t1.problem(b_t1.cases()[0])
    x = b_t1.poses(prob, 2)[0].copy()
    x[prob.lig.heavy[0], 0] = np.nan
    a = _all_terms(x, *prob.ga.sargs).sum()
    b = load_core().Scorer(prob.ga.sargs).score(x)
    assert not np.isfinite(a) and not np.isfinite(b)
