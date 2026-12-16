"""Plan 2 Görev 6: kalibrasyon ve K2 kuralları (sentetik) ve küçük uçtan uca sınamalar."""
import json

import numpy as np
import pytest

import kite_dev as KD
from kitedock import evalkit


def small_cfg():
    from kitedock.ga_core import GAConfig
    return GAConfig(pop=20, n_ops=2000)


def test_vina_baseline_median():
    vb = KD.vina_baseline()
    assert len(vb["per_case"]) == 186 and set(vb["n_seeds"].values()) == {3}
    assert vb["median"] == pytest.approx(5.15, abs=0.005) and set(vb["per_case"]) == set(evalkit.load_ids("dev"))
    assert KD.K2_THRESHOLD == pytest.approx(3 * KD.VINA_MEDIAN)


def test_calibration_rule():
    assert KD.choose_budget({1000: 0.5, 2000: 0.3, 5000: 0.2, 20000: 0.05}) == (5000, False)   # eşitlik dahil
    assert KD.choose_budget({1000: 0.1, 2000: 0.0, 5000: 0.0, 20000: 0.0}) == (1000, False)
    assert KD.choose_budget({1000: 0.9, 2000: 0.8, 5000: 0.5, 20000: 0.21}) == (20000, True)
    assert KD.CALIB_BUDGETS == (1000, 2000, 5000, 20000) and KD.CALIB_MAX_HIT == 0.20


def test_k2_rule_order():
    assert KD.k2_next({}) == ("measure", 20)
    assert KD.k2_next({20: 15.45}) == ("pass", 20)
    assert KD.k2_next({20: 15.46}) == ("measure", 10)
    assert KD.k2_next({20: 30.0, 10: 15.0}) == ("pass", 10)
    assert KD.k2_next({20: 30.0, 10: 16.0}) == ("measure", 5)
    assert KD.k2_next({20: 30.0, 10: 16.0, 5: 15.4}) == ("pass", 5)
    assert KD.k2_next({20: 30.0, 10: 16.0, 5: 16.0}) == ("fail", None)


@pytest.fixture(scope="session")
def case(tune_ids):
    """Bu dosyada `case` kullanan testler docking yapar; val kilitli olduğundan tune vakası."""
    return evalkit.load_case(tune_ids[0])


def test_k2_records_no_rmsd(case, tmp_path):
    from kitedock.dock import dock
    res = dock(case, 3, 1, polish_evals=50, workers=1, cfg=small_cfg(), cache_dir=tmp_path)
    rec = KD.k2_record(res, loadavg=0.5)
    assert rec["grid_from_cache"] is False and rec["n_poses"] >= 1 and rec["wall_s"] > 0
    assert "rmsd" not in json.dumps(rec).lower()


def test_calibrate_case_consistent_with_dock(case):
    """Kalibrasyonun bütçe başına takılma sayısı, aynı bütçeli dock koşusunun n_hit_budget değeriyle aynı; işçi
    sayısından bağımsız."""
    from kitedock.dock import calibrate_case, dock
    r1 = calibrate_case(case, 4, 2, (5, 60), workers=1, cfg=small_cfg())
    r2 = calibrate_case(case, 4, 2, (5, 60), workers=2, cfg=small_cfg())
    assert r1["hits"] == r2["hits"] and r1["n_candidates"] == r2["n_candidates"] > 0
    assert r1["hits"]["5"] >= r1["hits"]["60"] and r1["hits"]["5"] == r1["n_candidates"]
    for b in (5, 60):
        d = dock(case, 4, 2, polish_evals=b, workers=1, cfg=small_cfg())
        assert d["n_hit_budget"] == r1["hits"][str(b)] and d["n_polish_evals"] == r1["polish_evals"][str(b)]


def test_study_dir_rules(tmp_path):
    with pytest.raises(ValueError, match="artifacts"):
        KD.new_study(str(tmp_path), "calib")
    with pytest.raises(ValueError):
        KD.main(["calibrate"])


# ---------------- Görev 7: K3 ----------------
def test_k3_integer_form():
    assert KD.k3_pass(245, 300, 186) and not KD.k3_pass(244, 300, 186)       # 10K >= 3000 - 558
    assert KD.k3_pass(2, 5, 10) and not KD.k3_pass(1, 5, 10)                  # eşitlik geçer
    assert KD.k3_pass(0, 0, 186) and KD.k3_pass(558, 558, 186)


def test_k3_analyze_synthetic():
    ids, seeds = ["a", "b", "c"], [1, 2]
    ok = lambda: dict(status="ok", wall_s=1.0, grid_first_is_exact_first=True, formal_charged=False)
    kite = {("a", 1): [1.0, 5.0], ("a", 2): [3.0, 1.5, 4.0],                  # a: top1 1/2, top5 2/2 (2 ve 3 pozla)
            ("b", 1): [3, 3, 3, 3, 3, 3, 1.9], ("b", 2): [2.0]}               # b: s1 yalnız en iyi-9, s2 top1 (eşitlik)
    vina = {(i, s): [1.0] + [9.0] * 19 for i in ids for s in seeds}
    vina[("c", 1)] = [5.0, 5.0, 5.0, 5.0, 1.0]                                # c: Vina top1 kaçırır, top5 bulur
    recs = {k: ok() for k in kite}
    recs[("c", 1)] = dict(status="error", wall_s=0.5)                         # c: hata ve eksik paydada
    out = KD.k3_summarize(ids, seeds, kite, vina, recs, boot_n=200)
    assert (out["K"], out["V"]) == (2, 5) and out["n_error"] == 2 and out["error_frac"] == pytest.approx(2 / 6)
    assert out["kite_top5"] == pytest.approx(3 / 6) and out["kite_best9"] == pytest.approx(4 / 6)
    assert out["vina_top5"] == pytest.approx(6 / 6) and out["vina_top1"] == pytest.approx(5 / 6)
    assert out["kite_on_vina_missed"] == dict(n=1, kite_success=0)
    # 2 tohum: oran farkı 0,10 <=> 10*K >= 10*V - 2*n (K3'teki 3 tohumda - 3*n)
    assert out["gate_pass"] == KD.k3_pass(2, 5, 3, 2) and (out["lhs"], out["rhs"]) == (20, 50 - 6)
    assert out["gate_form"] == "10*K >= 10*V - 2*n"
    assert "rmsd" not in " ".join(out.keys()).lower()


def _selftest_freeze(tmp_path, ids):
    from kitedock.ga_core import GAConfig
    return KD.k3_freeze(tmp_path, ids=ids, seeds=(20260926,), n_runs=1, polish_evals=50,
                        cfg=GAConfig(pop=20, n_ops=1000), selftest=True)


def test_k3_tamper(tmp_path, dev_ids):
    fz = _selftest_freeze(tmp_path, dev_ids[:1])
    KD.k3_verify(fz)
    for mutate in (lambda f: f["identity"].__setitem__("source_digest", "0" * 16),
                   lambda f: f["identity"]["versions"].__setitem__("numpy", "0.0"),
                   lambda f: f["case_inputs"][dev_ids[0]].__setitem__("receptor", "0" * 64),
                   lambda f: f.__setitem__("pool_archive_sha256", "0" * 64),
                   lambda f: f["identity"].__setitem__("tool_sha256", "0" * 64),
                   lambda f: f.__setitem__("dev_ids_sha256", "0" * 64),
                   lambda f: f.__setitem__("r05_analysis_sha256", "0" * 64)):
        g = json.loads(json.dumps(fz))
        mutate(g)
        with pytest.raises(RuntimeError, match="dondurma"):
            KD.k3_verify(g)


def test_k3_real_freeze_guards(tmp_path):
    with pytest.raises((ValueError, RuntimeError, TypeError)):
        KD.k3_freeze(tmp_path, None)
    with pytest.raises(ValueError, match="artifacts"):
        KD.new_study(str(tmp_path), "k3")


def test_k3_selftest_two_cases(tmp_path, tune_ids):
    """Küçük ayarla 2 dev vakası uçtan uca: dondurma, paralel koşu, sürdürme (iş kalmaz), analiz."""
    _selftest_freeze(tmp_path, tune_ids[:2])
    KD.k3_run(tmp_path, parallel_cases=2)
    recs = KD._read_jsonl(tmp_path / "results.jsonl")
    assert len(recs) == 2 and all(r["status"] == "ok" for r in recs)
    KD.k3_run(tmp_path, parallel_cases=2)                                     # sürdürme: yeni iş yok
    assert len(KD._read_jsonl(tmp_path / "results.jsonl")) == 2
    out = KD.k3_analyze(tmp_path)
    assert out["selftest"] and out["n_missing"] == 0 and out["anchor_mismatch"] == [] and out["n_error"] == 0
    assert out["verdict"] in ("GEÇTİ", "KALDI") and out["V"] >= 0 and 0 <= out["K"] <= 2
    assert (tmp_path / "analysis.json").exists()


def test_k3_freeze_guards_with_fake_k2(tmp_path):
    k2 = tmp_path / "k2"
    k2.mkdir()
    (k2 / "summary.json").write_text(json.dumps(dict(decision="fail", k3_runs=None, polish_evals=5000)))
    (k2 / "protocol_freeze.json").write_text(json.dumps(dict(identity=dict(source_digest=KD.SOURCE_DIGEST))))
    with pytest.raises(RuntimeError, match="geçmedi"):
        KD.k3_freeze_dict(k2)
    (k2 / "summary.json").write_text(json.dumps(dict(decision="pass", k3_runs=10, polish_evals=5000)))
    (k2 / "protocol_freeze.json").write_text(json.dumps(dict(identity=dict(source_digest="x"))))
    with pytest.raises(RuntimeError, match="kaynak özeti"):
        KD.k3_freeze_dict(k2)
    with pytest.raises(ValueError, match="Gerçek K3"):
        KD.k3_freeze_dict(k2, ids=evalkit.load_ids("dev")[:2])
    with pytest.raises(ValueError, match="Gerçek K3"):
        KD.k3_freeze_dict(k2, seeds=(1, 2, 3))
    assert KD.k3_pass(245, 300, 186, 3) == KD.k3_pass(245, 300, 186)


def test_pick_records_rules():
    r = lambda i, s, st, n=0: dict(id=i, seed=s, status=st, n_poses=n)
    final, conf = KD.pick_records([r("a", 1, "io_error"), r("a", 1, "ok", 9), r("b", 1, "io_error"),
                                   r("c", 1, "ok", 9), r("c", 1, "crash"), r("d", 1, "ok", 9), r("d", 1, "ok", 9)])
    assert final[("a", 1)]["status"] == "ok" and final[("b", 1)]["status"] == "io_error"
    assert conf == ["c s1"] and final[("d", 1)]["n_poses"] == 9


def test_k3_timeout_recorded(tmp_path, tune_ids):
    """Zaman sınırını aşan iş öldürülür, E_TIMEOUT olarak kaydedilir ve yeniden koşmaz (paydada başarısız)."""
    _selftest_freeze(tmp_path, tune_ids[:1])
    KD.k3_run(tmp_path, parallel_cases=1, timeout_s=0.5)
    recs = KD._read_jsonl(tmp_path / "results.jsonl")
    assert [r["status"] for r in recs] == ["timeout"] and recs[0]["errors"] == ["E_TIMEOUT"]
    KD.k3_run(tmp_path, parallel_cases=1, timeout_s=0.5)
    assert len(KD._read_jsonl(tmp_path / "results.jsonl")) == 1
    assert not (tmp_path / ".k3_run.lock").exists()
