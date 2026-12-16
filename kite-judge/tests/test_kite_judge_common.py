"""Plan 5 Görev 1: havuz hakemi ortak yardımcıları (sabitler, jsonl, vaka yükleme, SHA listesi, PDBbind açma)."""
import json
from pathlib import Path

import pytest

import kite_judge_common as C
from kitedock.errors import KiteError


def test_constants():
    assert C.POOL_SEED == 20260926 and C.SAMPLE_SEED == 20261007
    assert C.FOLD_SEED == 20261010 and C.LGB_SEED == 20261011
    assert (C.N_KITE, C.N_VINA, C.SUCCESS_A) == (9, 5, 2.0)
    assert C.TUNE_SEEDS == (20260926, 20260927, 20260928)
    assert C.JUDGE_ROOT == Path.home() / "kite_wsl" / "judge"
    assert C.PDBBIND == C.JUDGE_ROOT / "pdbbind"
    assert C.PDBBIND_SRC.name == "PDBbind v2020.R1" and C.PDBBIND_SRC.parent == C.ROOT.parent
    assert C.PL_SHA == "715e50e697356105f6b6dfaffc6ea4034ebadf574b3c06741757d78320d0016b"
    assert C.INDEX_SHA == "6b7a661354190a6f1458c479c2655ad64d0b791693cb5df607aceb8dbc52467b"
    assert C.N_COMPLEXES == 19037


def test_write_jsonl_refuses_overwrite(tmp_path):
    p = tmp_path / "a.jsonl"
    C.write_jsonl(p, [dict(a=1), dict(b="ş")])
    assert C.read_jsonl(p) == [dict(a=1), dict(b="ş")]
    with pytest.raises(FileExistsError):
        C.write_jsonl(p, [])


def test_append_jsonl_and_done_ids(tmp_path):
    p = tmp_path / "a.jsonl"
    C.append_jsonl(p, dict(id="1abc", x=1))
    C.append_jsonl(p, dict(id="2def", x=2))
    assert C.done_ids(p) == {"1abc", "2def"}
    assert C.done_ids(tmp_path / "yok.jsonl") == set()


def _case_dir(tmp_path, status):
    d = tmp_path / "cases" / "1abc"
    d.mkdir(parents=True)
    for n in ("query.sdf", "query.pdbqt", "receptor.pdbqt", "reference_ligand.sdf"):
        (d / n).write_text("", encoding="utf-8")
    (d / "result.json").write_text(json.dumps(dict(id="1abc", status=status,
                                                   box=dict(center_A=[1, 2, 3], size_A=[10, 11, 12]))), encoding="utf-8")
    return tmp_path / "cases"


def test_load_judge_case_not_prepared_raises(tmp_path):
    cases = _case_dir(tmp_path, "failed")
    with pytest.raises(KiteError) as e:
        C.load_judge_case(cases, "1abc")
    assert e.value.code == "E_NOT_PREPARED"


def test_load_judge_case_keys(tmp_path):
    cases = _case_dir(tmp_path, "prepared_0.2.1")
    case = C.load_judge_case(cases, "1abc")
    assert set(case) == {"id", "dir", "query_sdf", "query_pdbqt", "receptor", "reference", "box"}
    assert case["box"] == dict(center_A=[1.0, 2.0, 3.0], size_A=[10.0, 11.0, 12.0])
    assert case["receptor"] == cases / "1abc" / "receptor.pdbqt" and case["id"] == "1abc"


def test_sha_list(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    out = tmp_path / "sha.txt"
    assert C.sha_list(tmp_path, out) == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split()[1] == "a.txt" and lines[1].split()[1] == "x/b.txt"
    assert lines[0].split()[0] == "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"  # sha256("a")


def test_sha256_file(tmp_path):
    p = tmp_path / "a"
    p.write_bytes(b"a")
    assert C.sha256_file(p) == "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"


def test_new_study_requires_artifacts(tmp_path):
    with pytest.raises(ValueError):
        C.new_study("x", out=tmp_path)


def test_judge_dir_name(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path)
    study = tmp_path / "20261007T000000Z_judge_x"
    d = C.judge_dir(study)
    assert d == tmp_path / "20261007T000000Z_judge_x" and d.is_dir()


def test_extract_pdbbind_sha_mismatch(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "P-L.tar.gz").write_bytes(b"x")
    (src / "index.tar.gz").write_bytes(b"y")
    monkeypatch.setattr(C, "PDBBIND_SRC", src)
    monkeypatch.setattr(C, "PDBBIND", tmp_path / "dst")
    with pytest.raises(KiteError) as e:
        C.extract_pdbbind()
    assert e.value.code == "E_SHA"


def test_rehome(monkeypatch):
    home = str(Path.home())
    assert C.rehome("/home/user/kite_wsl/judge/x/cases", "/home/user") == Path(home) / "kite_wsl/judge/x/cases"
    assert C.rehome(home + "/a", home) == Path(home) / "a"
    assert C.rehome("/mnt/c/other/path", "/home/user") == Path("/mnt/c/other/path")
    assert C.rehome("/home/userx/a", "/home/user") == Path("/home/userx/a")


def test_merge_jsonl_dedup(tmp_path):
    C.write_jsonl(tmp_path / "p.1.jsonl", [dict(id="a", seed=1, x=1), dict(id="b", seed=1, x=1)])
    C.write_jsonl(tmp_path / "p.0.jsonl", [dict(id="b", seed=1, x=2), dict(id="c", seed=1, x=2)])
    n = C.merge_jsonl(sorted(tmp_path.glob("p.*.jsonl")), tmp_path / "p.jsonl")
    rows = C.read_jsonl(tmp_path / "p.jsonl")
    assert n == 3 and [r["id"] for r in rows] == ["b", "c", "a"] and rows[0]["x"] == 2
    with pytest.raises(FileExistsError):
        C.merge_jsonl([], tmp_path / "p.jsonl")
