"""Plan 6 Görev 9: R1 karşılaştırması (konteyner içi ve dışı dock çıktıları)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import r1  # noqa: E402


def _out(base, ident, kite="K\n", vina="V\n", feats=(1.0, float("nan")), order=(0, 1), code=0):
    d = base / ident
    (d / "_ws/run/kite").mkdir(parents=True)
    (d / "_ws/run/vina").mkdir(parents=True)
    (d / "_ws/run/kite/poses.pdbqt").write_text(kite, encoding="utf-8")
    (d / "_ws/run/vina/poses.pdbqt").write_text(vina, encoding="utf-8")
    poses = [dict(src="kite", rank=1, features=list(feats)), dict(src="vina", rank=1, features=list(feats))]
    (d / "dock_result.json").write_text(json.dumps(dict(exit_code=code, order=list(order), poses=poses)), encoding="utf-8")


def test_r1_compare_identical(tmp_path):
    _out(tmp_path / "a", "X")
    _out(tmp_path / "b", "X")
    out = r1.compare(tmp_path / "a", tmp_path / "b", ["X"])
    assert out["passed"] and out["per_case"][0]["feature_max_abs"] == 0.0 and out["n_pick_equal"] == 1


def test_r1_compare_detects_difference(tmp_path):
    _out(tmp_path / "a", "X")
    _out(tmp_path / "b", "X", feats=(1.0 + 2e-6, float("nan")))
    _out(tmp_path / "a", "Y")
    _out(tmp_path / "b", "Y", vina="W\n", order=(1, 0))
    _out(tmp_path / "a", "Z")
    _out(tmp_path / "b", "Z", feats=(1.0, 0.0))                                 # NaN ile sayı farklı
    out = r1.compare(tmp_path / "a", tmp_path / "b", ["X", "Y", "Z"])
    c = {r["id"]: r for r in out["per_case"]}
    assert not out["passed"]
    assert c["X"]["feature_max_abs"] > 1e-6 and c["X"]["kite_poses_equal"]
    assert not c["Y"]["vina_poses_equal"] and not c["Y"]["pick_equal"]
    assert c["Z"]["feature_max_abs"] == float("inf")


def test_r1_compare_missing_case_fails(tmp_path):
    _out(tmp_path / "a", "X")
    out = r1.compare(tmp_path / "a", tmp_path / "b", ["X"])
    assert not out["passed"] and out["per_case"][0]["error"]
