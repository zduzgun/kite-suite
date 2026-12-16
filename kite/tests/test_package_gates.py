"""Plan 7 Görev 4: A1 kapısı aracı (DESIGN_E 2.1) ve R1 imaj kaydı seçimi."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import a1_gate  # noqa: E402
import r1  # noqa: E402

have_records = pytest.mark.skipif(not (r1.IMAGE_DIR_1_0.exists() and list((ROOT / "artifacts").glob("*_kite_judge_image_1.1.0"))
                                       and (ROOT / "data/posebusters_v1").is_dir()), reason="imaj kayıtları ya da veri yok")


def _dock_dir(base, ident, order, kite=b"K", feats=(1.0, float("nan"))):
    d = Path(base) / ident
    (d / "_ws/run/kite").mkdir(parents=True)
    (d / "_ws/run/vina").mkdir(parents=True)
    (d / "_ws/run/kite/poses.pdbqt").write_bytes(kite)
    (d / "_ws/run/vina/poses.pdbqt").write_bytes(b"V")
    poses = [dict(src=s, rank=r, features=list(feats)) for s, r in (("kite", 1), ("vina", 1))]
    (d / "dock_result.json").write_text(json.dumps(dict(exit_code=0, poses=poses, order=order)), encoding="utf-8")


def _study(tmp, rows, identity_passed=True, r0=True, r1_ok=True):
    s = tmp / "study"
    s.mkdir()
    fz = dict(case_seeds=[["A", 1], ["B", 1]], cpus=[8, 16], identity_ids=["A", "B"], thresholds={})
    (s / "protocol_freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    (s / "invariance.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    per = [dict(id=i, identical=identity_passed) for i in ("A", "B")]
    (s / "identity.json").write_text(json.dumps(dict(passed=identity_passed, n=2, n_identical=2 * identity_passed, per_case=per)), encoding="utf-8")
    for name, ok, f in (("r0", r0, "selftest.json"), ("r1", r1_ok, "analysis.json")):
        (tmp / name).mkdir()
        (tmp / name / f).write_text(json.dumps(dict(passed=ok)), encoding="utf-8")
    return s


def _rows(bad=None):
    return [dict(id=i, seed=1, cpu=c, rc=0, equal=(i, c) != bad) for i in ("A", "B") for c in (8, 16)]


def test_a1_analyze_requires_all(tmp_path):
    for sub, kw, rows, expect in (("ok", {}, _rows(), True), ("one_unequal", {}, _rows(bad=("B", 16)), False),
                                  ("missing_row", {}, _rows()[:-1], False), ("identity", dict(identity_passed=False), _rows(), False),
                                  ("r0", dict(r0=False), _rows(), False), ("r1", dict(r1_ok=False), _rows(), False)):
        t = tmp_path / sub
        t.mkdir()
        s = _study(t, rows, **kw)
        out = a1_gate.analyze(s, t / "r0", t / "r1")
        assert out["passed"] is expect, sub
        with pytest.raises(SystemExit):
            a1_gate.analyze(s, t / "r0", t / "r1")


def test_a1_identity_requires_order(tmp_path):
    for ident, (oa, ob) in (("A", ([0, 1], [0, 1])), ("B", ([0, 1], [0, 2]))):
        _dock_dir(tmp_path / "old", ident, oa)
        _dock_dir(tmp_path / "new", ident, ob)
    out = a1_gate.judge_identity(tmp_path / "old", tmp_path / "new", ["A", "B"])
    rows = {r["id"]: r for r in out["per_case"]}
    assert rows["A"]["identical"] and rows["B"]["pick_equal"] and not rows["B"]["identical"]
    assert out["passed"] is False and out["n_identical"] == 1
    assert a1_gate.judge_identity(tmp_path / "old", tmp_path / "old", ["A", "B"])["passed"] is True


def test_a1_identity_requires_zero_feature_diff(tmp_path):
    _dock_dir(tmp_path / "old", "A", [0, 1], feats=(1.0, 2.0))
    _dock_dir(tmp_path / "new", "A", [0, 1], feats=(1.0, 2.0 + 1e-9))
    out = a1_gate.judge_identity(tmp_path / "old", tmp_path / "new", ["A"])
    assert out["per_case"][0]["feature_max_abs"] <= r1.FEATURE_TOL and out["passed"] is False


@have_records
def test_a1_freeze_lists_372(tmp_path):
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    fz = json.loads((a1_gate.freeze(out_root=tmp_path) / "protocol_freeze.json").read_text(encoding="utf-8"))
    ids = sorted(evalkit.load_ids("tune"))
    assert len(ids) == 124 and fz["identity_ids"] == ids and fz["seed"] == 20260926 and fz["cpus"] == [8, 16]
    assert len(fz["case_seeds"]) == 372 and {s for _, s in fz["case_seeds"]} == set(TUNE_SEEDS)
    assert fz["threads"] == {"1.0.0": 1, "1.1.0": 16} and set(fz["images"]) == {"1.0.0", "1.1.0"}
    assert fz["images"]["1.0.0"]["image_id"].startswith("sha256:eeef1ccd") and set(fz["thresholds"]) == {"a", "b", "c"}


@pytest.mark.skipif(not r1.IMAGE_DIR_1_0.exists(), reason="imaj kaydı yok")
def test_r1_image_dir_by_version():
    assert r1.image_dir("1.0.0") == r1.IMAGE_DIR_1_0
    with pytest.raises(SystemExit):
        r1.image_dir("0.0.0-yok")


# ---------------- Plan 8 Görev 7: B kapısı ----------------
def _b_study(tmp, rust, t1_ok=True):
    import b_gate
    th = dict(b_gate.T, h0_ref=0.5, h2_ref=0.5, oracle_ref=0.75)
    t1 = dict(passed_ab=t1_ok, terms=[dict(max_abs=0.0)], build=[dict(max_abs=0.0)], decode=[dict(code_match=1.0)],
              refine=[dict(n=1, n_evals_equal=1, hit_equal=1, max_abs_score=0.0, max_abs_x=0.0)])
    s = tmp / "study"
    s.mkdir(parents=True)
    (s / "protocol_freeze.json").write_text(json.dumps(dict(ids=["A", "B", "C", "D"], seeds=[1], thresholds=th, t1=t1,
                                                            boot=dict(n=200, seed=1))), encoding="utf-8")
    rows = [dict(id=i, seed=1, rc=0, h0=h0, h2=h2, oracle=orc, rust_best=rb) for i, h0, h2, orc, rb in rust]
    (s / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return s


_B_REF = [("A", 1.0, 1.0, 1.0), ("B", 1.0, 1.0, 1.0), ("C", 5.0, 5.0, 1.0), ("D", 5.0, 5.0, 5.0)]


def test_b_analyze_thresholds(tmp_path, monkeypatch):
    import b_gate
    ref = {(i, 1): dict(h0=h0, h2=h2, oracle=o, best_exact=-50.0) for i, h0, h2, o in _B_REF}
    monkeypatch.setattr(b_gate, "reference", lambda ids, seeds: ref)
    same = [(i, h0, h2, o, -50.0) for i, h0, h2, o in _B_REF]
    cases = dict(ok=(same, True, True),
                 h2_drop=([("A", 1.0, 1.0, 1.0, -50.0), ("B", 1.0, 5.0, 1.0, -50.0)] + same[2:], True, False),
                 t1=(same, False, False),
                 worse_score=([(i, h0, h2, o, -40.0) for i, h0, h2, o in _B_REF], True, False),
                 missing=(same[1:], True, False))
    for name, (rust, t1_ok, expect) in cases.items():
        s = _b_study(tmp_path / name, rust, t1_ok)
        assert b_gate.analyze(s)["passed"] is expect, name
        with pytest.raises(SystemExit):
            b_gate.analyze(s)


@pytest.mark.skipif(not (ROOT / "artifacts/20261008T133725Z_judge_eval_full/picks.jsonl").exists()
                    or not (ROOT / "data/posebusters_v1").is_dir(), reason="başvuru dosyaları yok")
def test_b_reference_reproduces():
    import b_gate
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    ref = b_gate.reference(ids, TUNE_SEEDS)
    _, r = b_gate.rates(ref, ids, TUNE_SEEDS)
    assert abs(r["h0"] - 0.446) < 5e-4 and abs(r["h2"] - 0.613) < 5e-4 and abs(r["oracle"] - 0.825) < 5e-4
    assert sum(v["best_exact"] is not None for v in ref.values()) == 372


@pytest.mark.skipif(not (ROOT / "data/posebusters_v1").is_dir(), reason="veri yok")
def test_b_freeze_counts(tmp_path):
    import b_gate
    (tmp_path / "t1").mkdir()
    (tmp_path / "t1/t1.json").write_text(json.dumps(dict(passed_ab=True)), encoding="utf-8")
    fz = json.loads((b_gate.freeze(tmp_path / "t1", out_root=tmp_path) / "protocol_freeze.json").read_text(encoding="utf-8"))
    assert fz["n_case_seeds"] == 372 and len(fz["ids"]) == 124 and fz["run"]["engine"] == "rust"
    assert fz["thresholds"]["h2_ref"] == 0.613 and fz["boot"] == dict(n=10000, seed=20261004)
