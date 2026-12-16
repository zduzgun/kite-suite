"""DESIGN_F F3 analiz betiği: sentetik verilerle kurallar (gerçek F2 verisi yok)."""
import json

import numpy as np
import pytest

from bench_f import f3_analysis as F

S1, S2, S3 = F.SEEDS


def write_cases(tmp_path, ids, strata=None, aff=None):
    p = tmp_path / "cases.jsonl"
    rows = []
    for i in ids:
        rows.append(dict(pdb_id=i, component_id="LIG", stratum=(strata or {}).get(i, "new_target"),
                         binding_affinity=(aff or {}).get(i, [])))
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def row(i, arm, seed, rmsd, status="ok", pb=True, score=None):
    return dict(pdb_id=i, arm=arm, seed=seed, status=status, rmsd=rmsd, pb_valid=pb, score=score)


def test_boot_ci_matches_kite_dev():
    KD = pytest.importorskip("kite_dev")
    d = np.array([1, 0, 0.5, -1, 0, 1 / 3, 2 / 3, 0, 1, 0])
    assert F.boot_ci(d, 500, 7) == KD._boot_ci(d, 500, 7)


def test_statements():
    p1 = F.PRIMARY["A"][0][4]
    p2 = F.PRIMARY["A"][1][4]
    assert F.statement("two", 0.01, 0.1, p1) == "Vina'yı geçer"
    assert F.statement("two", 0.0, 0.1, p1) == "Vina'yı geçtiği gösterilemedi"
    assert F.statement("two", -0.2, -0.1, p1) == "Vina'yı geçtiği gösterilemedi"
    assert F.statement("three", 0.01, 0.1, p2) == "GNINA'yı geçer"
    assert F.statement("three", -0.1, -0.01, p2) == "GNINA'nın altında"
    assert F.statement("three", -0.1, 0.1, p2) == "ayırt edilemez"
    assert F.statement("three", -0.1, 0.0, p2) == "ayırt edilemez"


def test_success_rule_and_missing_in_denominator():
    ids = ["A", "B"]
    rows = {("A", "h2", S1): row("A", "h2", S1, 2.0), ("A", "h2", S2): row("A", "h2", S2, 2.0001),
            ("A", "h2", S3): row("A", "h2", S3, 0.5, status="E_TIMEOUT"),
            ("B", "h2", S1): row("B", "h2", S1, None), ("B", "h2", S2): row("B", "h2", S2, float("nan"))}
    M = F.success_matrix(rows, ids, "h2")
    assert M.tolist() == [[True, False, False], [False, False, False]]
    assert M.mean() == pytest.approx(1 / 6)


def test_g1_exclusion_and_unknown_exclusion(tmp_path):
    cases = write_cases(tmp_path, ["A", "B", "C"])
    ex = tmp_path / "ex.txt"
    ex.write_text("B\n", encoding="utf-8")
    ids, by_id, excl = F.load_cases(cases, ex)
    assert ids == ["A", "C"] and excl == ["B"]
    ex.write_text("Z\n", encoding="utf-8")
    with pytest.raises(ValueError):
        F.load_cases(cases, ex)


def test_load_rows_rejects_bad_input(tmp_path):
    p = tmp_path / "rows.jsonl"
    def put(rs):
        p.write_text("\n".join(json.dumps(r) for r in rs) + "\n", encoding="utf-8")
    put([row("A", "h2", S1, 1.0), row("A", "h2", S1, 1.0)])
    with pytest.raises(ValueError, match="yinelenen"):
        F.load_rows(p, ["A"], ("h2",))
    put([row("A", "xx", S1, 1.0)])
    with pytest.raises(ValueError, match="bilinmeyen kol"):
        F.load_rows(p, ["A"], ("h2",))
    put([row("Q", "h2", S1, 1.0)])
    with pytest.raises(ValueError, match="payda"):
        F.load_rows(p, ["A"], ("h2",))
    put([row("A", "h2", 1, 1.0)])
    with pytest.raises(ValueError, match="tohum"):
        F.load_rows(p, ["A"], ("h2",))
    put([row("A", "boltz2", S1, 1.0), row("A", "h2", S1, 1.0)])
    assert list(F.load_rows(p, ["A"], ("h2",))) == [("A", "h2", S1)]


def test_affinity_rules():
    case = dict(component_id="LIG", binding_affinity=[
        dict(type="Kd", comp_id="LIG", unit="nM", value=10.0), dict(type="Ki", comp_id="LIG", unit="nM", value=1000.0),
        dict(type="IC50", comp_id="LIG", unit="nM", value=1.0), dict(type="Kd", comp_id="OTH", unit="nM", value=1.0),
        dict(type="Kd", comp_id="LIG", unit="uM", value=1.0)])
    assert F.affinity_p(case) == pytest.approx(9 - np.log10(np.median([10.0, 1000.0])))
    assert F.affinity_p(dict(component_id="LIG", binding_affinity=[])) is None


def test_rank_and_spearman():
    assert F.rankdata([3, 1, 1, 2]).tolist() == [4.0, 1.5, 1.5, 3.0]
    assert F.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert F.spearman([1, 2, 3], [5, 5, 5]) is None


def make_study(tmp_path, n=30):
    ids = [f"C{k:03d}" for k in range(n)]
    strata = {i: ("new_target" if k % 2 else "similar") for k, i in enumerate(ids)}
    cases = write_cases(tmp_path, ids + ["XG1"], strata)
    ex = tmp_path / "ex.txt"
    ex.write_text("XG1\n", encoding="utf-8")
    sens = tmp_path / "sens.json"
    sens.write_text(json.dumps({i: "new_target" for i in ids}), encoding="utf-8")
    study = F.freeze(cases, ex, sens, study=tmp_path / "study")
    rows = []
    for k, i in enumerate(ids):
        for s in F.SEEDS:
            rows.append(row(i, "h2", s, 1.0 if k % 3 else 3.0))
            rows.append(row(i, "h1", s, 1.0))
            rows.append(row(i, "h0", s, 3.0))
            rows.append(row(i, "vina", s, 3.0 if k % 2 else 1.0))
            rows.append(row(i, "gnina", s, 1.0 if k % 5 else 3.0))
            rows.append(row(i, "gnina_pool", s, 1.0))
            rows.append(row(i, "ceiling", s, 0.5))
            if k != 0:  # bir vakada Boltz-2 eksik: paydada başarısız
                rows.append(row(i, "boltz2", s, 3.0, pb=False))
    rp = tmp_path / "rows.jsonl"
    rp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return study, rp, ids


def test_stage_a_then_b_once_each(tmp_path):
    study, rp, ids = make_study(tmp_path)
    a = F.analyze(study, "A", rp)
    assert a["n_cases"] == len(ids)
    assert set(a["primary"]) == {"P1", "P2"}
    assert a["rate"]["h2"] == pytest.approx(20 / 30, abs=1e-5)
    assert a["rate"]["vina"] == pytest.approx(15 / 30, abs=1e-5)
    assert a["primary"]["P1"]["diff"] == pytest.approx(5 / 30, abs=1e-5)
    assert "gnina_pool-gnina" in a["secondary"]
    assert set(a["secondary"]["strata"]) == {"primary_cov0.5", "sensitivity_cov0"}
    assert a["secondary"]["strata"]["sensitivity_cov0"]["new_target"]["n_cases"] == 30
    assert a["secondary"]["affinity"]["per_arm"]["h2"]["computed"] is False
    with pytest.raises(RuntimeError, match="tek seferlik"):
        F.analyze(study, "A", rp)
    b = F.analyze(study, "B", rp)
    assert set(b["primary"]) == {"P3"}
    assert b["rate"]["boltz2"] == 0.0 and b["n_missing"]["boltz2"] == 3
    assert b["primary"]["P3"]["statement"] == "Boltz-2'yi geçer"
    assert b["task_note"] and b["analysis_A_sha256"] == F.sha256_file(study / "analysis_A.json")
    with pytest.raises(RuntimeError, match="tek seferlik"):
        F.analyze(study, "B", rp)


def test_analyze_refuses_changed_inputs(tmp_path):
    study, rp, ids = make_study(tmp_path)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    p = tmp_path / "cases.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="vaka"):
        F.analyze(study, "A", rp)
    assert fz["constants"]["BOOT_SEED"] == 20261004 and fz["constants"]["SEEDS"] == [20261201, 20261202, 20261203]


def test_sensitivity_formats(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"X": "new_target"}), encoding="utf-8")
    b = tmp_path / "b.json"
    b.write_text(json.dumps([dict(pdb_id="X", stratum_c0="similar", stratum_c05="new_target", status="OK")]), encoding="utf-8")
    assert F.load_sensitivity(a) == {"X": "new_target"}
    assert F.load_sensitivity(b) == {"X": "similar"}
