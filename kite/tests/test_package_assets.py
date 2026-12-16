"""Plan 6 Görev 3: gömülü varlıklar (modeller, dondurmalar, referans seçimler, hazırlık SHA listesi) ve blob'lar."""
import io
import json
import tarfile
from pathlib import Path

import pytest

from kite_judge import blobs, manifest, picks
from kite_judge.errors import PackageError
from conftest import package_runtime  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "package/assets"
ARMS = ("h2", "h1", "h0", "vina", "oracle")


def _m():
    return manifest.load(ASSETS / "MANIFEST.json")


def test_assets_manifest_verifies():
    entries = [e for e in _m()["files"] if e["store"] == "assets"]
    assert {e["path"] for e in entries} == {"model_h1.txt", "model_h2.txt", "train_cv.json", "train_importance.json",
                                            "k3_protocol_freeze.json", "pb2_analysis_runs.json", "test_gate_freeze.json",
                                            "test_analysis.json", "test_reference_picks.jsonl", "prep_reference.json",
                                            "test_gate_approval.json"}
    assert manifest.verify(entries, ASSETS) == []


@pytest.mark.skipif(package_runtime() is None, reason="kite-judge çalışma zamanı yok")
def test_blobs_manifest_verifies():
    entries = [e for e in _m()["files"] if e["store"] == "blobs"]
    assert {e["path"] for e in entries} == {"vina", "mmseqs", "ccd_cache.tar"}
    assert manifest.verify(entries, package_runtime().blobs_dir) == []


def test_model_sha_matches_design():
    sha = {e["path"]: e["sha256"] for e in _m()["files"]}
    assert sha["model_h1.txt"] == "c6ef593f3e0833c4775b18c8648e8ee1774addfd4d1ce0025e22f9374c8eace4"
    assert sha["model_h2.txt"] == "f157546cb5773f1f2deab28f9843022564cdf6c0a2e37ef43a5e2c6b6df7e1d1"
    assert sha["vina"] == "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"
    assert sha["mmseqs"] == "b7ef6e0e33df5dd4fa9cf988cbd8b4988c11a3a1255d2c377f13e1bb40c157fb"


def test_places():
    place = {e["path"]: e["place"] for e in _m()["files"]}
    assert place["model_h2.txt"] == "artifacts/20261008T133348Z_judge_train_full/model_h2.txt"
    assert place["k3_protocol_freeze.json"] == "artifacts/20261004T202817Z_k3/protocol_freeze.json"
    assert place["pb2_analysis_runs.json"] == "baselines/pb2_compare/analysis_runs.json"
    assert place["vina"] == "home:lipdock_wsl/bin/vina"
    assert place["ccd_cache.tar"] == "home:kite_wsl/judge/ccd_cache"
    assert place["test_reference_picks.jsonl"] is None


def test_reference_picks_consistent():
    rows = [json.loads(l) for l in (ASSETS / "test_reference_picks.jsonl").read_text(encoding="utf-8").splitlines()]
    ref = json.loads((ASSETS / "test_analysis.json").read_text(encoding="utf-8"))
    assert len(rows) == 666

    def ok(r, a):
        v = r[a]["rmsd"] if isinstance(r[a], dict) else r[a]
        return v is not None and v <= 2.0
    for a in ARMS:
        assert round(sum(ok(r, a) for r in rows) / len(rows), 5) == ref["top1"][a], a
    for r in rows:
        for a in ("h1", "h2"):
            assert r[a] is None or set(r[a]) == {"src", "rank", "rmsd"}


def test_prep_reference_covers_dev_and_test():
    ref = json.loads((ASSETS / "prep_reference.json").read_text(encoding="utf-8"))
    assert len(ref["cases"]) == 408
    c = next(iter(ref["cases"].values()))
    assert set(c["files"]) == {"receptor.pdbqt", "query.sdf", "query.pdbqt", "reference_ligand.sdf"}
    assert set(c["box"]) == {"center_A", "size_A"}


def test_test_gate_approval():
    a = json.loads((ASSETS / "test_gate_approval.json").read_text(encoding="utf-8"))
    assert a["kind"] == "judge_test_gate_reproduction" and a["user_approval"].strip()


def test_pick_index_tie_first():
    assert picks.pick_index([0.2, 0.5, 0.5]) == 1


def test_reference_picks_rows():
    class B:
        def __init__(self, s):
            self.s = s

        def predict(self, X):
            return self.s[: len(X)]
    row = dict(id="X", seed=1, status="ok", poses=[dict(src="kite", rank=1, rmsd=3.0, features=[0.0]),
                                                    dict(src="vina", rank=1, rmsd=1.0, features=[0.0])])
    out = picks.reference_picks([row, dict(id="Y", seed=1, status="error", poses=[])], {"h1": B([0.1, 0.9]), "h2": B([0.7, 0.7])})
    assert out[0]["h1"] == dict(src="vina", rank=1, rmsd=1.0) and out[0]["h2"] == dict(src="kite", rank=1, rmsd=3.0)
    assert out[0]["h0"] == 3.0 and out[0]["vina"] == 1.0 and out[0]["oracle"] == 1.0
    assert out[1]["error"] and out[1]["h2"] is None and out[1]["vina"] is None


def test_ccd_tar_deterministic(tmp_path):
    d = tmp_path / "c"
    d.mkdir()
    (d / "B.cif").write_text("b", encoding="utf-8")
    (d / "A.cif").write_text("a", encoding="utf-8")
    t1, t2 = tmp_path / "1.tar", tmp_path / "2.tar"
    blobs.pack_union([d], t1)
    blobs.pack_union([d], t2)
    assert manifest.sha256_file(t1) == manifest.sha256_file(t2)
    with tarfile.open(t1) as t:
        assert [m.name for m in t.getmembers()] == ["A.cif", "B.cif"]
        assert all(m.mtime == 0 and m.uid == 0 and m.mode == 0o644 for m in t.getmembers())
    blobs.unpack(t1, tmp_path / "out")
    assert (tmp_path / "out/A.cif").read_text(encoding="utf-8") == "a"


def test_ccd_union_conflict_raises(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "X.cif").write_text("1", encoding="utf-8")
    (b / "X.cif").write_text("2", encoding="utf-8")
    with pytest.raises(PackageError) as e:
        blobs.pack_union([a, b], tmp_path / "u.tar")
    assert e.value.code == "E_CCD_CONFLICT"


def test_assets_no_coordinates():
    for p in sorted(ASSETS.iterdir()):
        for l in p.read_text(encoding="utf-8", errors="replace").splitlines():
            assert not l.startswith(("ATOM  ", "HETATM", "M  END")), p.name
