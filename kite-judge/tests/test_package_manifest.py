"""Plan 6 Görev 1: paket manifesti, kilit dosyaları ve algoritma dondurma koruması."""
import json
from pathlib import Path

import pytest

from kite_judge import manifest

ROOT = Path(__file__).resolve().parents[1]


def _lines(path):
    return [l.strip() for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("#")]


def test_verify_detects_mismatch_and_missing(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    entries = [dict(path="a.txt", sha256=manifest.sha256_file(tmp_path / "a.txt")),
               dict(path="b.txt", sha256="0" * 64), dict(path="c.txt", sha256="0" * 64)]
    assert manifest.verify(entries, tmp_path) == ["b.txt", "c.txt"]


def test_write_sorted_refuses_overwrite(tmp_path):
    out = tmp_path / "m.json"
    manifest.write(out, [dict(path="z", sha256="1"), dict(path="a", sha256="2")])
    assert [e["path"] for e in manifest.load(out)["files"]] == ["a", "z"]
    with pytest.raises(FileExistsError):
        manifest.write(out, [])


def test_algo_files_unchanged():
    fz = json.loads((ROOT / "package/ALGO_FREEZE.json").read_text(encoding="utf-8"))
    assert fz["commit"] == "496b3b6"
    assert len(fz["files"]) > 40
    assert manifest.verify(fz["files"], ROOT) == []


def test_kite_lock_matches_truba_requirements():
    assert set(_lines(ROOT / "package/envs/kite.lock")) == set(_lines(ROOT / "tools/truba/requirements-truba.txt"))


@pytest.mark.parametrize("lock", ["kite.lock", "prep.lock"])
def test_locks_pinned(lock):
    lines = _lines(ROOT / "package/envs" / lock)
    assert lines
    for l in lines:
        name, sep, ver = l.partition("==")
        assert sep and name and ver and " " not in l, l
