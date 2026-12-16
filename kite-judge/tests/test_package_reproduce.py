"""Plan 6 Görev 7: reproduce-test düzenleyicisi ve R2 karar karşılaştırmaları."""
import json
import zipfile
from pathlib import Path

import pytest

from kite_judge import cli, compare, reproduce
from kite_judge.errors import PackageError

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "package/assets"


def test_zip_sha_mismatch_exit4(tmp_path):
    z = tmp_path / "pb.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("x.txt", "x")
    with pytest.raises(PackageError) as e:
        reproduce.extract_cases(z, ["A"], tmp_path / "src")
    assert e.value.code == "E_SHA"
    assert cli.main(["reproduce-test", "--posebusters-zip", str(z), "--out", str(tmp_path / "o")]) == 4
    assert not (tmp_path / "o/_ws").exists()


def _case(d, ident, files, box):
    c = d / ident
    c.mkdir(parents=True)
    for n, text in files.items():
        (c / n).write_text(text, encoding="utf-8")
    (c / "result.json").write_text(json.dumps(dict(status="prepared_0.2.1", box=box)), encoding="utf-8")


def test_prep_match_reports_file(tmp_path):
    from kite_judge import manifest
    box = dict(center_A=[1.0, 2.0, 3.0], size_A=[10.0, 10.0, 10.0])
    files = {n: n for n in compare.PREP_FILES}
    _case(tmp_path, "A", files, box)
    _case(tmp_path, "B", dict(files, **{"query.sdf": "farklı"}), dict(box, center_A=[1.0, 2.0, 3.5]))
    sha = {n: manifest.sha256_file(tmp_path / "A" / n) for n in compare.PREP_FILES}
    ref = {i: dict(files=sha, box=box, status="prepared_0.2.1") for i in ("A", "B", "C")}
    out = compare.prep_match(tmp_path, ref, ["A", "B", "C"])
    assert out["n"] == 3 and out["n_match"] == 1
    assert [(m["id"], m["file"]) for m in out["mismatches"]] == [("B", "query.sdf"), ("C", "result.json")]
    assert out["box_mismatches"] == ["B"]


def _analysis(top1, beats=True):
    return dict(top1=top1, h2_beats_vina=beats)


REF_TOP1 = dict(h2=0.59459, h1=0.58709, h0=0.47748, vina=0.54505, oracle=0.81081)


@pytest.mark.parametrize("agree,ok", [(0.99, True), (0.9899, False)])
def test_r2_verdict_pick_threshold(agree, ok):
    v = compare.r2_verdict(dict(n=222, n_match=222, box_mismatches=[]), dict(h2=dict(agree=agree)), _analysis(REF_TOP1), _analysis(REF_TOP1))
    assert v["passed"] is ok and v["checks"]["h2_pick_agree"] is ok


@pytest.mark.parametrize("delta,ok", [(0.005, True), (0.00501, False)])
def test_r2_verdict_top1_tolerance(delta, ok):
    new = dict(REF_TOP1, vina=round(REF_TOP1["vina"] + delta, 5))
    v = compare.r2_verdict(dict(n=222, n_match=222, box_mismatches=[]), dict(h2=dict(agree=1.0)), _analysis(new), _analysis(REF_TOP1))
    assert v["passed"] is ok and v["checks"]["top1_within_tol"]["vina"] is ok


def test_r2_verdict_prep_and_decision():
    good = dict(h2=dict(agree=1.0))
    assert not compare.r2_verdict(dict(n=222, n_match=221, box_mismatches=[]), good, _analysis(REF_TOP1), _analysis(REF_TOP1))["passed"]
    assert not compare.r2_verdict(dict(n=222, n_match=222, box_mismatches=["X"]), good, _analysis(REF_TOP1), _analysis(REF_TOP1))["passed"]
    assert not compare.r2_verdict(dict(n=222, n_match=222, box_mismatches=[]), good, _analysis(REF_TOP1, beats=False), _analysis(REF_TOP1))["passed"]
    assert compare.r2_verdict(dict(n=222, n_match=222, box_mismatches=[]), good, _analysis(REF_TOP1), _analysis(REF_TOP1))["passed"]


def test_picks_match_counts():
    ref = [dict(id="A", seed=1, h1=dict(src="kite", rank=1, rmsd=1.0), h2=dict(src="vina", rank=2, rmsd=0.5)),
           dict(id="B", seed=1, h1=None, h2=None),
           dict(id="C", seed=1, h1=dict(src="kite", rank=3, rmsd=4.0), h2=dict(src="kite", rank=3, rmsd=4.0))]
    new = [dict(id="A", seed=1, h1=dict(src="kite", rank=1, rmsd=1.0), h2=dict(src="vina", rank=2, rmsd=0.5)),
           dict(id="B", seed=1, h1=None, h2=None),
           dict(id="C", seed=1, h1=dict(src="kite", rank=3, rmsd=4.0), h2=dict(src="vina", rank=1, rmsd=1.0))]
    out = compare.picks_match(new, ref)
    assert out["h1"]["n"] == 3 and out["h1"]["n_agree"] == 3
    assert out["h2"]["n_agree"] == 2 and out["h2"]["mismatches"] == [dict(id="C", seed=1, ref=["kite", 3], new=["vina", 1])]
    assert abs(out["h2"]["agree"] - 2 / 3) < 1e-12
    assert compare.picks_match(new[:2], ref)["h1"]["n_agree"] == 2              # eksik satır uyumsuz sayılır


class FakeWS:
    def __init__(self, tmp):
        self.out, self.root, self.home = tmp, tmp / "_ws/kite", tmp / "_ws/home"
        self.kite_python, self.prep_python = Path("/k/python"), Path("/p/python")
        self.calls = []

    def run(self, python, args, *, log, timeout=None):
        self.calls.append([str(python), *map(str, args)])
        if "freeze" in args:
            (self.root / "artifacts/20261009T000000Z_judge_reproduce").mkdir(parents=True)
        return 0


def test_reproduce_opens_only_test(tmp_path):
    ws = FakeWS(tmp_path)
    approval = json.loads((ASSETS / "test_gate_approval.json").read_text(encoding="utf-8"))["user_approval"]
    study = reproduce.run_gate(ws, 6, approval, log=tmp_path / "g.log")
    assert study.name == "20261009T000000Z_judge_reproduce"
    assert [c[1:3] for c in ws.calls] == [["tools/kite_judge_test.py", "freeze"], ["tools/kite_judge_test.py", "run"], ["tools/kite_judge_test.py", "analyze"]]
    assert ws.calls[0][-2:] == ["--user-approval", approval] and ws.calls[1][-2:] == ["--workers", "6"]
    ids = reproduce.test_ids(ROOT)
    assert len(ids) == 222
    assert not set(ids) & set((ROOT / "splits/motorB/val_ids.txt").read_text(encoding="utf-8").split())
