from collections import Counter
from pathlib import Path

import pytest

from kite2.eval.baselines import BaselineRow, load_rows, success_pb

ROOT = Path(__file__).resolve().parents[2]
TSV = ROOT / "baselines/bench_f/results/tum_gorevler.tsv"


@pytest.fixture(scope="module")
def rows():
    return load_rows(TSV)


def test_row_counts(rows):
    assert len(rows) == 36288
    assert Counter(k[1] for k in rows) == {a: 4536 for a in
                                           ("h0", "h1", "h2", "vina", "gnina", "gnina_pool", "ceiling", "boltz2")}
    assert len({k[0] for k in rows}) == 1512


def test_known_row(rows):
    r = rows[("10GW", "h0", 20261201)]
    assert isinstance(r, BaselineRow)
    assert (r.status, r.rmsd, r.success_2a, r.pb_valid) == ("ok", 1.7605, True, True)
    assert (r.stratum, r.primary_1478) == ("known_target_new_ligand", True)
    assert success_pb(r) is True


def test_failed_row_has_no_rmsd(rows):
    failed = [r for r in rows.values() if r.status != "ok"]
    assert failed and all(r.rmsd is None and not success_pb(r) for r in failed)
