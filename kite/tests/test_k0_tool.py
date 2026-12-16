"""Görev 8: K0/K1 ölçüm aracı (tools/kite_k0.py). Öz-sınamalar dev vakalarında ve geçici klasörde koşar; K0 ölçümü değildir."""
import json

import numpy as np
import pytest

import kite_k0
from kitedock import evalkit
from kitedock.ligand import Ligand


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def cand(src, kf, rf, kr, vs, vr, start_rmsd=None):
    return dict(source=src, kite_final=kf, ref_final=rf, kite_rmsd=kr, kite_start_rmsd=kr if start_rmsd is None else start_rmsd,
                hit_budget=False, vina_score=vs, vina_rmsd=vr)


def synth_study(tmp_path, cases, ids=None):
    study = tmp_path / "s"
    ids = ids if ids is not None else [c["id"] for c in cases]
    write_json(study / "protocol_freeze.json", kite_k0.gate_spec() | {"ids": ids, "source_sha256": kite_k0._source_hashes()})
    for c in cases:
        write_json(study / "cases" / f"{c['id']}.json", {"scale_check": {"ok": True}} | c)
    return study


CASE_A = dict(id="A", status="ok", candidates=[  # Vina yanılır, KITE havuzdan kurtarır
    cand("pool", -10.0, -10.2, 1.0, -5.0, 6.0), cand("pool", -8.0, -8.1, 5.0, -7.0, 5.0), cand("crystal", -6.0, -6.0, 0.5, -4.0, 0.5)])
CASE_B = dict(id="B", status="ok", candidates=[  # ikisi de doğru
    cand("pool", -9.0, -9.0, 1.5, -6.0, 1.5), cand("crystal", -7.0, -7.5, 0.4, -5.0, 0.4), cand("pool", -1.0, -1.0, 8.0, -2.0, 8.0)])
CASE_C = dict(id="C", status="ok", candidates=[  # Vina doğru; KITE eşitlikte ilk adayı (havuz, yanlış) seçer
    cand("pool", -3.0, -3.0, 4.0, -6.0, 1.0), cand("crystal", -3.0, -2.0, 0.5, -5.0, 0.5), cand("pool", -3.0, -4.5, 6.0, -1.0, 6.0)])
CASE_F = dict(id="F", status="ok", candidates=[  # Vina yanılır, KITE yalnız kristal seçimiyle doğru
    cand("pool", -5.0, -5.0, 3.0, -8.0, 3.0), cand("pool", -4.0, -4.0, 6.0, -7.0, 6.0), cand("crystal", -9.0, -9.0, 0.6, -6.0, 0.6)])


def test_k0_pass_integer_boundaries():
    assert kite_k0.k0_pass(nk=4, nv=5, n=10, rescued=1, missed=10) is True     # 40 >= 40, 10 >= 10
    assert kite_k0.k0_pass(nk=3, nv=5, n=10, rescued=1, missed=10) is False    # oran ölçütü
    assert kite_k0.k0_pass(nk=5, nv=5, n=10, rescued=0, missed=10) is False    # kurtarma ölçütü
    assert kite_k0.k0_pass(nk=5, nv=5, n=10, rescued=1, missed=11) is False    # 10 < 11
    assert kite_k0.k0_pass(nk=5, nv=5, n=10, rescued=0, missed=0) is False     # payda 0: kurtarma 0


def test_analyze_metrics_and_inconclusive_on_errors(tmp_path):
    study = synth_study(tmp_path, [CASE_A, CASE_B, CASE_C, dict(id="D", status="error", error="sentetik")])
    res = kite_k0.analyze(study)
    k0, k1 = res["K0"], res["K1"]
    assert res["n_cases"] == 4 and res["n_error"] == 1
    assert (k0["kite_ok"], k0["vina_ok"], k0["n_vina_missed"], k0["n_rescued"]) == (2, 2, 2, 1) and k0["pass"] is True
    assert k1["n_cases"] == 3 and k1["median_spearman"] == pytest.approx(1.0)
    errs = np.abs([0.2, 0.1, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.5])
    assert k1["p95_abs_err"] == pytest.approx(float(np.percentile(errs, 95))) and k1["pass"] is False
    assert res["validity"]["ok"] is False and res["verdict_K0"] == "INCONCLUSIVE"   # hata oranı %25 > %5


def test_analyze_pass_k0p_and_rescue_breakdown(tmp_path):
    study = synth_study(tmp_path, [CASE_A, CASE_B, CASE_C, CASE_F])
    res = kite_k0.analyze(study)
    k0, k0p = res["K0"], res["K0P"]
    assert (k0["kite_ok"], k0["vina_ok"], k0["n_vina_missed"], k0["n_rescued"]) == (3, 2, 2, 2) and k0["pass"] is True
    assert (k0p["kite_ok"], k0p["vina_ok"], k0p["n_vina_missed"], k0p["n_rescued"]) == (2, 2, 2, 1)
    assert res["descriptive"]["rescue_by_kite_pick_source"] == {"pool": 1, "crystal": 1}
    assert res["validity"]["ok"] is True and res["verdict_K0"] == "PASS"
    assert "bootstrap" in res["descriptive"] and res["descriptive"]["ties_top_pick"]["kite"] == 1


def test_analyze_kite_error_keeps_vina_arm(tmp_path):
    g = dict(id="G", status="kite_error", error="sentetik", candidates=[
        dict(source="pool", kite_final=None, ref_final=None, kite_rmsd=None, kite_start_rmsd=None, hit_budget=None,
             vina_score=-7.0, vina_rmsd=1.0)])
    res = kite_k0.analyze(synth_study(tmp_path, [CASE_A, g]))
    row = {r["id"]: r for r in res["rows"]}["G"]
    assert row["kite_ok"] is False and row["vina_ok"] is True and res["n_error"] == 1


def test_analyze_missing_case_is_inconclusive(tmp_path):
    res = kite_k0.analyze(synth_study(tmp_path, [CASE_A, CASE_B], ids=["A", "B", "H"]))
    assert res["complete"] is False and res["n_missing"] == 1 and res["verdict_K0"] == "INCONCLUSIVE"


def test_analyze_limited_pool_is_inconclusive(tmp_path):
    study = synth_study(tmp_path, [CASE_A, CASE_B, CASE_C, CASE_F])
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    fz["pool_per_seed"] = 2
    (study / "protocol_freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    res = kite_k0.analyze(study)
    assert res["K0"]["pass"] is True and res["verdict_K0"] == "INCONCLUSIVE"


def test_analyze_detects_changed_tool(tmp_path):
    study = synth_study(tmp_path, [CASE_A, CASE_B, CASE_C, CASE_F])
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    fz["source_sha256"]["tools/kite_k0.py"] = "0" * 64
    (study / "protocol_freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    res = kite_k0.analyze(study)
    assert res["validity"]["tool_verified"] is False and res["verdict_K0"] == "INCONCLUSIVE"


def test_vina_total_and_pool_checks():
    block = ["REMARK VINA RESULT:    -8.487      0.000      0.000", "REMARK INTER + INTRA:         -13.845",
             "REMARK INTER:                 -12.456", "REMARK INTRA:                  -1.390", "REMARK UNBOUND:                -1.390"]
    assert kite_k0.vina_total(block) == pytest.approx(-13.845)
    with pytest.raises(ValueError):
        kite_k0.vina_total(block[:1])
    m2 = ["REMARK VINA RESULT:    -8.171      2.914      5.567", "REMARK INTER + INTRA:         -13.383",
          "REMARK UNBOUND:                -1.390"]
    good = kite_k0.check_pool_models([block, m2])
    assert good == {"unbound_constant": True, "order_consistent": True}
    bad = kite_k0.check_pool_models([block, m2[:2] + ["REMARK UNBOUND:                -1.000"]])
    assert bad["unbound_constant"] is False


def test_best_crystal_fit_uses_best_mapping():
    for ident in evalkit.load_ids("dev")[:3]:
        c = evalkit.load_case(ident)
        ctx = evalkit.Context(c)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        params, k, fit_rmsd = kite_k0.best_crystal_fit(lig, ctx)
        fits = [lig.fit(t)[3] for t in ctx.targets]
        assert k == int(np.argmin(fits)) and fit_rmsd == pytest.approx(min(fits))
        assert ctx.rmsd(lig.build(*params)[lig.heavy]) <= fit_rmsd + 1e-9 and fit_rmsd < 0.5


def test_selftest_three_cases(tmp_path):
    ids = evalkit.load_ids("dev")[:3]
    # Hız için tohum başına 4 havuz pozu; sınırlı havuz geçerliliği bozmalı (yalnız öz-sınama).
    study = kite_k0.freeze(tmp_path, ids=ids, nm_max_evals=40, name="selftest", pool_per_seed=4)
    kite_k0.run(study, workers=1)
    res = kite_k0.analyze(study)
    assert res["n_cases"] == 3 and {"K0", "K0P", "K1", "validity", "verdict_K0"} <= set(res)
    assert res["verdict_K0"] == "INCONCLUSIVE" and any("havuz sınırlı" in r for r in res["validity"]["reasons"])
    assert res["validity"]["anchor_mismatch"] == 0 and res["descriptive"]["vina_local_vs_file"]["n"] > 0
    assert res["descriptive"]["kite_tors_median"]["crystal"]["final"] is not None
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    assert kite_k0.NM_MAX_EVALS == 20000 and fz["nm"]["max_evals"] == 40
    for ident in ids:
        rec = json.loads((study / "cases" / f"{ident}.json").read_text(encoding="utf-8"))
        assert rec["status"] == "ok", rec.get("error")
        srcs = [c["source"] for c in rec["candidates"]]
        assert srcs.count("crystal") == 1 and 0 < srcs.count("pool") <= 12
        for c in rec["candidates"]:
            assert c["kite_final"] <= c["kite_start"] and c["n_evals"] <= 40 and isinstance(c["hit_budget"], bool)
            assert np.isfinite([c["kite_start_tors"], c["kite_final_tors"]]).all()
            assert np.isfinite([c["kite_rmsd"], c["kite_start_rmsd"], c["vina_score"], c["vina_rmsd"], c["ref_final"]]).all()
        assert max(c["fit_rmsd"] for c in rec["candidates"] if c["source"] == "pool") < 0.05
        assert rec["crystal"]["start_rmsd"] < 0.5 and rec["pool_checks"]["unbound_constant_all"] in (True, False)
        assert rec["scale_check"]["ok"] is True and abs(rec["scale_check"]["score_only_diff"]) <= 0.05
        for c in rec["candidates"]:  # simetrik yerel küçültme: Vina değerleri her adayda ekrandan, dosya değeri ayrı
            assert np.isfinite([c["vina_inter"], c["vina_intra"]]).all()
            assert c["vina_score"] == pytest.approx(c["vina_inter"] + c["vina_intra"])
            if c["source"] == "pool":
                assert np.isfinite([c["vina_file_total"], c["vina_file_rmsd"], c["vina_result"]]).all()
            else:
                assert c["vina_file_total"] is None and c["vina_file_rmsd"] is None


def test_parallel_workers(tmp_path):
    ids = evalkit.load_ids("dev")[:2]
    study = kite_k0.freeze(tmp_path, ids=ids, nm_max_evals=10, name="parallel", pool_per_seed=2)
    kite_k0.run(study, workers=2)
    for ident in ids:
        assert json.loads((study / "cases" / f"{ident}.json").read_text(encoding="utf-8"))["status"] == "ok"


def test_resume_skips_done(tmp_path):
    ids = evalkit.load_ids("dev")[:1]
    study = kite_k0.freeze(tmp_path, ids=ids, nm_max_evals=10, name="resume", pool_per_seed=2)
    kite_k0.run(study, workers=1)
    f = study / "cases" / f"{ids[0]}.json"
    before = f.stat().st_mtime_ns
    kite_k0.run(study, workers=1)
    assert f.stat().st_mtime_ns == before


def test_kite_error_case_keeps_vina_pool_arm(tmp_path, monkeypatch):
    # Yalnız KITE kolunu boz (ızgaralı skorer kurulamıyor); Vina kolu reseptörü kullandığı için sağlam kalmalı.
    from kitedock import fastscore

    def boom(*a, **k):
        raise RuntimeError("sentetik skorer hatası")
    monkeypatch.setattr(fastscore.GridScorer, "__init__", boom)
    ids = evalkit.load_ids("dev")[:1]
    study = kite_k0.freeze(tmp_path, ids=ids, nm_max_evals=10, name="error", pool_per_seed=2)
    kite_k0.run(study, workers=1)
    rec = json.loads((study / "cases" / f"{ids[0]}.json").read_text(encoding="utf-8"))
    assert rec["status"] == "kite_error" and "sentetik" in rec["error"]
    cands = rec["candidates"]
    assert [c["source"] for c in cands].count("crystal") == 1 and all(c["kite_final"] is None for c in cands)
    assert all(np.isfinite(c["vina_score"]) and np.isfinite(c["vina_rmsd"]) for c in cands)
    res = kite_k0.analyze(study)
    row = res["rows"][0]
    assert row["kite_ok"] is False and isinstance(row["vina_ok"], bool) and res["n_error"] == 1


@pytest.mark.parametrize("what", ["source", "case_input", "versions"])
def test_run_refuses_changed_inputs(tmp_path, what):
    ids = evalkit.load_ids("dev")[:1]
    study = kite_k0.freeze(tmp_path, ids=ids, nm_max_evals=10, name="frozen")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if what == "source":
        fz["source_sha256"]["kitedock/local.py"] = "0" * 64
    elif what == "case_input":
        fz["case_inputs"][ids[0]]["receptor"] = "0" * 64
    else:
        fz["versions"]["rdkit"] = "0.0.0"
    (study / "protocol_freeze.json").write_text(json.dumps(fz), encoding="utf-8")
    with pytest.raises(RuntimeError, match="dondurma"):
        kite_k0.run(study, workers=1)
