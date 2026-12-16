import pytest

from e1e2_equivalence import classify_e1, e2_sample, parse_name
from kite2.eval.baselines import BaselineRow


def test_e1_classifies_non_ok_rows():
    assert classify_e1("ok", 1.0, 1.0005, None) == "match"
    assert classify_e1("ok", 1.0, 1.001, None) == "match"  # sınır: |fark| = 1e-3 dahil
    assert classify_e1("ok", 1.0, 1.0011, None) == "MISMATCH"
    assert classify_e1("ok", 1.0, None, "Different chemistry") == "MAPPING_LOST"
    assert classify_e1("E_MAPPING", None, None, "Atom signatures differ") == "mapping_failed_same"
    assert classify_e1("E_MAPPING", None, 1.2, None) == "MAPPING_GAINED"
    assert classify_e1("E_STEREO", None, None, "x") == "other_status"
    assert classify_e1("E_STEREO", None, 3.0, None) == "other_status"


def test_e1_ok_without_frozen_rmsd_is_an_error():
    with pytest.raises(ValueError, match="E_FROZEN_RMSD"):
        classify_e1("ok", None, 1.0, None)


def test_parse_name():
    assert parse_name("10GW_gnina_20261203.sdf") == ("10GW", "gnina", 20261203)
    assert parse_name("9AB1_h2_20261201.sdf") == ("9AB1", "h2", 20261201)


def row(pdb, arm, seed, status):
    return BaselineRow(pdb, arm, seed, status, 1.0 if status == "ok" else None, True, True, "new_target", True, "")


def test_e2_sample_is_deterministic_and_only_ok_docking_rows():
    rows = {}
    for i in range(400):
        for arm in ("h2", "vina", "gnina", "boltz2", "h0"):
            status = "ok" if i % 7 else "E_MAPPING"
            rows[(f"P{i:03d}", arm, 20261201)] = row(f"P{i:03d}", arm, 20261201, status)
    sample = e2_sample(rows)
    assert sample == e2_sample(dict(reversed(list(rows.items()))))
    assert len(sample) == 300 and sample == sorted(sample) and len(set(sample)) == 300
    assert all(k[1] in ("h2", "vina", "gnina") and rows[k].status == "ok" for k in sample)
