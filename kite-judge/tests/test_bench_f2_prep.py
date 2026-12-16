"""Tiny strict-determinism fixtures, independent of benchmark molecules."""
import json
from pathlib import Path
import pytest
from bench_f import f2_prep as f2


def test_tree_hashes_identical_bytes(tmp_path):
    a,b=tmp_path/"a",tmp_path/"b"
    a.mkdir();b.mkdir()
    for root in (a,b):
        (root/"nested").mkdir()
        (root/"nested/query.sdf").write_bytes(b"fixture\n")
        (root/"prep.json").write_text('{"seconds":1.0}')
    assert f2.tree_hashes(a)==f2.tree_hashes(b)


def test_timing_difference_is_not_normalized(tmp_path):
    a,b=tmp_path/"a",tmp_path/"b"
    a.mkdir();b.mkdir()
    (a/"prep.json").write_text('{"seconds":1.0}')
    (b/"prep.json").write_text('{"seconds":2.0}')
    assert [r["file"] for r in f2.hash_differences(f2.tree_hashes(a),f2.tree_hashes(b))]==["prep.json"]


def test_missing_and_extra_files_fail():
    assert [r["file"] for r in f2.hash_differences({"a":"x"},{"b":"x"})]==["a","b"]


def test_symlink_rejected(tmp_path):
    (tmp_path/"original").write_bytes(b"x")
    (tmp_path/"link").symlink_to(tmp_path/"original")
    with pytest.raises(RuntimeError,match="E_PREPARED_SYMLINK"):
        f2.tree_hashes(tmp_path)


def test_eligible_filter_ignores_G2():
    rows=[dict(pdb_id="B",status="OK",G1=True,G2=False),dict(pdb_id="A",status="OK",G1=True,G2=True),
          dict(pdb_id="C",status="E_PDB_FORMAT",G1=True),dict(pdb_id="D",status="OK",G1=False)]
    assert f2.eligible_ids(rows)==["A","B"]


def test_gate_failures_stay_in_denominator():
    rows=[dict(pdb_id=str(i),status="OK" if i<9 else "failed") for i in range(10)]
    assert f2.success_gate(rows,10)["passed"]
    rows[8]["status"]="engine_rejected"
    assert not f2.success_gate(rows,10)["passed"]
    with pytest.raises(RuntimeError,match="DENOMINATOR"):
        f2.success_gate(rows[:-1],10)


def test_duplicate_ids_rejected():
    with pytest.raises(RuntimeError,match="DENOMINATOR"):
        f2.success_gate([dict(pdb_id="same",status="OK")]*10,10)


def test_macrocycle_and_engine_rejection_classification():
    assert f2.error_details(dict(stage="query",reason="Macrocycles >8"),3)[0]=="E_QUERY_MACROCYCLE_SCOPE"
    assert f2.error_details(dict(status="engine_rejected"),3)[0]=="E_ENGINE_REJECTED"
    assert f2.error_details({},124)[0]=="E_TIMEOUT"


def test_approved_scope_excludes_only_top_level_seconds_and_trace():
    before=dict(status="prepared",seconds=1,trace="old/path",box=dict(seconds=5),reason="same")
    after=dict(status="prepared",seconds=2,trace="new/path",box=dict(seconds=5),reason="same")
    assert f2.json_equal(f2.prep_comparison(before),f2.prep_comparison(after))
    after["box"]["seconds"]=6
    assert not f2.json_equal(f2.prep_comparison(before),f2.prep_comparison(after))


@pytest.mark.parametrize("key",["status","reason","stage","box","input_sha256"])
def test_every_other_prep_field_is_checked(key):
    a={key:"old", "seconds":1}
    b={key:"new", "seconds":2}
    assert not f2.json_equal(f2.prep_comparison(a),f2.prep_comparison(b))


def test_parsed_json_order_and_whitespace_do_not_matter():
    a=json.loads('{"a": 1, "status": "OK", "seconds": 1}')
    b=json.loads('{"seconds":2,"status":"OK","a":1}')
    assert f2.json_equal(f2.prep_comparison(a),f2.prep_comparison(b))


def test_boolean_is_not_a_numeric_field_change():
    assert not f2.json_equal({"accepted":True},{"accepted":1})
