"""Plan 4 Görev 4: kesin skorla cila (ScoreConfig.polish="exact") ve bütçe kalibrasyonu (tools/kite_b.py calibrate-exact).

Görev 4b: kesin cila Numba ExactFastScorer üzerinde yürür (ReferenceScorer ile 1e-8; tests/test_fastexact.py); bildirilen
kesin skor da onun değeridir ve burada ReferenceScorer'a karşı denetlenir. Sonlu olmayan skor, çekirdek argümanları
bozularak (_poison) üretilir."""
import dataclasses
import json
import math

import numpy as np
import pytest

from kitedock import evalkit
from kitedock.errors import KiteError

BUDGET = 300           # iyileşme testinde ızgara ve kesin cila bütçesi


def _poison(fast, value):
    """ExactFastScorer çekirdek argümanlarının, her değerlendirmede toplamı value (nan ya da inf) yapan kopyası. nan:
    çakışma ağırlığı W_CLASH nan (nan * toplam = nan). inf: c_site kutusu boş (lo = +inf, hi = -inf; kutuya uzaklık
    sonsuz). Diğer terimler değişmez; ızgaralı skor etkilenmez."""
    e, s = fast._args
    s = list(s)
    if np.isnan(value):
        w = s[35].copy()
        w[7] = np.nan
        s[35] = w
    else:
        s[8], s[9] = np.full(3, np.inf), np.full(3, -np.inf)
    return e, tuple(s)


def small_cfg():
    from kitedock.ga_core import GAConfig
    return GAConfig(pop=20, n_ops=3000)


def _starts(ident, n):
    """(DockProblem, [(rotvec, trans, tors)] ilk n aday): küçük GA koşusunun ızgara skoruna göre en iyi nişleri farklı adayları."""
    from kitedock.chromosome import byte_to_delta, rt_to_params
    from kitedock.dock import DockProblem, select_candidates
    from kitedock.ga_core import run_ga
    pr = DockProblem.from_case(evalkit.load_case(ident))
    cfg = small_cfg()
    res = run_ga(pr.ga, np.random.SeedSequence(11), cfg)
    center, nt = pr.ga.builder.arrays["center"], pr.ga.spec.n_tors
    out = []
    for i in select_candidates(res, cfg.n_keep, cfg.niche_rmsd)[:n]:
        rv, tr = rt_to_params(res.rts[i], center)
        out.append((rv, tr, byte_to_delta(res.chroms[i, :nt])))
    return pr, out


@pytest.fixture(scope="module")
def problems(tune_ids):
    return [_starts(i, 3) for i in tune_ids]


def test_exact_polish_improves_exact(problems, record_property):
    """Aynı başlangıçtan kesin cila sonrası kesin skor <= ızgara cilası sonrası kesin skor: en az çoğunlukta.
    Aday başına kesin eşitsizlik iddiası yok (Nelder-Mead iki yüzeyde farklı yerel en iyiye gidebilir); sayılar kayda geçer.
    Aday başına yalnız değişmez olan denetlenir: kesin cila başlangıç noktasını da skorlar, sonuç ondan kötü olamaz."""
    from kitedock.dock import finish_candidate
    better = total = 0
    rows = []
    for pr, starts in problems:
        for rv, tr, tors in starts:
            g = finish_candidate(pr, rv, tr, tors, BUDGET)
            e = finish_candidate(pr, rv, tr, tors, BUDGET, polish="exact")
            assert set(e) == set(g)
            assert np.isfinite(e["exact"]) and np.isfinite(e["grid"]) and e["polish_evals"] <= BUDGET
            assert e["exact"] <= pr.exact.score(pr.lig.build(rv, tr, tors)) + 1e-9
            assert abs(e["exact"] - pr.exact.score(e["xyz"])) <= 1e-8           # Görev 4b: hızlı kesin = referans
            better += int(e["exact"] <= g["exact"])
            total += 1
            rows.append((pr.case["id"], round(g["exact"], 3), round(e["exact"], 3), e["polish_evals"], e["hit_budget"]))
    print(f"\nkesin cila <= ızgara cilası (kesin skor): {better}/{total}")
    for r in rows:
        print("  ", r)
    record_property("exact_polish_le_grid_polish", f"{better}/{total}")
    assert total == 9 and 2 * better > total


def test_exact_polish_nonfinite(problems, monkeypatch):
    """Kesin cila sonucu sonlu değilse aday düşmez: anahtarlar aynı, hit_budget kayıtlı, kümeleme onu dışarıda bırakır."""
    from kitedock.dock import cluster_poses, finish_candidate, symmetry_maps
    pr, starts = problems[0]
    rv, tr, tors = starts[0]
    good = finish_candidate(pr, rv, tr, tors, 40, polish="exact")
    for bad_value in (float("nan"), float("inf")):
        monkeypatch.setattr(pr.exact_fast, "_args", _poison(pr.exact_fast, bad_value))
        bad = finish_candidate(pr, rv, tr, tors, 40, polish="exact")
        assert set(bad) == set(good)
        assert not math.isfinite(bad["exact"]) and math.isfinite(bad["grid"])
        assert bad["hit_budget"] is True and bad["polish_evals"] == 40       # sonlu nokta yok: bütçe dolana dek aranır
        assert np.allclose(bad["xyz"], pr.lig.build(rv, tr, tors))             # en iyi nokta başlangıç kalır
        kept = cluster_poses([dict(bad, run=0), dict(good, run=1)], pr.lig.heavy, symmetry_maps(pr.lig))
        assert [k["run"] for k in kept] == [1] and all(math.isfinite(k["exact"]) for k in kept)
        assert cluster_poses([dict(bad, run=0)], pr.lig.heavy, symmetry_maps(pr.lig)) == []


def test_exact_polish_nonfinite_dock(tune_ids, monkeypatch):
    """dock düzeyinde: her kesin skor sonsuzsa adaylar ve sayıları kaydedilir, poz üretilmez, hata sayılmaz."""
    from kitedock.dock import dock
    from kitedock.fastexact import ExactFastScorer
    from kitedock.scoreconfig import ScoreConfig
    init = ExactFastScorer.__init__

    def poisoned_init(self, *a, **k):
        init(self, *a, **k)
        self._args = _poison(self, float("inf"))

    monkeypatch.setattr(ExactFastScorer, "__init__", poisoned_init)
    cfg = ScoreConfig(polish="exact", polish_evals=20)
    res = dock(evalkit.load_case(tune_ids[0]), seed=1, n_runs=1, polish_evals=20, workers=1, cfg=small_cfg(),
               score_cfg=cfg)
    assert res["n_candidates"] > 0 and res["n_nonfinite"] == res["n_candidates"]
    assert res["n_hit_budget"] == res["n_candidates"] and res["poses"] == [] and res["errors"] == []


def test_polish_grid_unchanged(problems):
    """Izgara cilası (varsayılan ve açık polish="grid") aynı sonucu verir ve motor A parmak iziyle bit özdeştir."""
    from kitedock.dock import dock, finish_candidate
    from kitedock.fastlocal import refine_pose_fast
    from kitedock.scoreconfig import ScoreConfig
    pr, starts = problems[0]
    rv, tr, tors = starts[0]
    a = finish_candidate(pr, rv, tr, tors, 200)
    b = finish_candidate(pr, rv, tr, tors, 200, polish="grid")
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    p = refine_pose_fast(pr.ga.builder, pr.ga.scorer, rv, tr, tors, max_evals=200)
    assert a["grid"] == p["score"] and np.array_equal(a["xyz"], p["xyz"]) and a["exact"] == pr.exact.score(p["xyz"])
    with pytest.raises(ValueError, match="polish"):
        finish_candidate(pr, rv, tr, tors, 10, polish="fast")
    from test_scoreconfig import REF, _fingerprint
    cfg = ScoreConfig(polish="grid", polish_evals=REF["dock_args"]["polish_evals"])
    assert _fingerprint(REF["ids"][0], cfg) == REF["cases"][REF["ids"][0]]


def test_dock_exact_polish(tune_ids):
    """dock polish="exact": cila bütçesi uygulanır, ızgara yolundan farklı sonuç verir, 2 işçi 1 işçiyle bayt özdeş."""
    from kitedock.dock import dock
    from kitedock.scoreconfig import ScoreConfig
    case = evalkit.load_case(tune_ids[0])
    exact = ScoreConfig(polish="exact", polish_evals=40)
    kw = dict(seed=3, n_runs=2, polish_evals=40, cfg=small_cfg())
    r1 = dock(case, workers=1, score_cfg=exact, **kw)
    r2 = dock(case, workers=2, score_cfg=exact, **kw)
    rg = dock(case, workers=1, score_cfg=ScoreConfig(polish_evals=40), **kw)
    assert r1["poses"] and not r1["errors"] and r1["n_nonfinite"] == 0
    assert all(p["polish_evals"] <= 40 for p in r1["poses"])
    assert [p["exact"] for p in r1["poses"]] == [p["exact"] for p in r2["poses"]]
    assert all(np.array_equal(p["xyz"], q["xyz"]) for p, q in zip(r1["poses"], r2["poses"]))
    assert [p["exact"] for p in r1["poses"]] != [p["exact"] for p in rg["poses"]]


# ---------------- tools/kite_b.py calibrate-exact ----------------
class _StubLig:
    """local.refine_pose yalnız ligand.build ve scorer.score ister: sekiz parametreyi koordinat gibi döndürür."""
    def build(self, rotvec, trans, tors):
        return np.concatenate([trans, rotvec, tors])


class _StubScorer:
    W, T = np.linspace(1.0, 3.0, 8), np.arange(8) * 0.2

    def score(self, xyz):
        return 5.0 + float(np.sum(self.W * (xyz - self.T) ** 2)) + 0.05 * float(np.abs(np.sin(7 * xyz)).sum())


def _stub_polish(budget):
    from kitedock.local import refine_pose
    p = refine_pose(_StubLig(), _StubScorer(), np.zeros(3), np.zeros(3), np.zeros(2), max_evals=budget)
    return p["n_evals"], p["hit_budget"]


def test_derive_budget_stats_matches_separate_polish():
    """Tek (en büyük bütçeli) çalışmadan türetilen n_evals ve hit_budget, her bütçeyle ayrı cilalamaya eşit."""
    import kite_b
    n_full, hit_full = _stub_polish(5000)
    assert not hit_full and 100 < n_full < 5000
    budgets = sorted({5, n_full // 3, n_full - 1, n_full, n_full + 1, 5000})
    derived = kite_b.derive_budget_stats(n_full, hit_full, budgets)
    assert [derived[b][1] for b in budgets] == [b < n_full for b in budgets] and derived[n_full] == (n_full, False)
    for b in budgets:
        assert derived[b] == _stub_polish(b), b
    n_cut, hit_cut = _stub_polish(n_full // 2)                    # en büyük bütçede takılan aday
    assert hit_cut and n_cut == n_full // 2
    small = sorted({3, n_full // 4, n_full // 2})
    derived = kite_b.derive_budget_stats(n_cut, hit_cut, small)
    for b in small:
        assert derived[b] == _stub_polish(b) and derived[b][1] is True


def test_choose_budget():
    import kite_b
    assert kite_b.BUDGETS == (1000, 2000, 5000, 20000) and kite_b.MAX_HIT == 0.20
    assert kite_b.choose_budget({1000: 0.1, 2000: 0.05, 5000: 0.0, 20000: 0.0}) == (1000, False)
    assert kite_b.choose_budget({1000: 0.5, 2000: 0.20, 5000: 0.1, 20000: 0.0}) == (2000, False)      # 0,20 uygun
    assert kite_b.choose_budget({1000: 0.9, 2000: 0.5, 5000: 0.21, 20000: 0.2}) == (20000, False)
    assert kite_b.choose_budget({1000: 0.9, 2000: 0.5, 5000: 0.4, 20000: 0.3}) == (20000, True)


def test_calibration_ids(tmp_path):
    import kite_b
    ids = kite_b.calibration_ids()
    tune = evalkit.load_ids("tune")
    assert ids == tune[::4] and len(ids) == 31 and ids[0] == tune[0]
    assert not set(ids) & (set(evalkit.load_ids("val")) | set(evalkit.load_ids("test")))
    with pytest.raises(ValueError, match="kilitli bölme"):
        kite_b.calibration_ids(str(tmp_path))


def _fake_case(ident, n, hits, base_t):
    """summarize girdisi: n aday; hits[b] bütçede takılan sayı (ilk hits[b] aday)."""
    cands = []
    for k in range(n):
        per = {str(b): dict(n_evals=b if k < hits[b] else 100, hit_budget=k < hits[b], time_s=base_t * (k + 1))
               for b in hits}
        cands.append(dict(run=0, cand=k, n_evals=20000 if k < hits[20000] else 100, hit_budget=k < hits[20000],
                          time_s=0.5, exact=-1.0, budgets=per))
    return dict(id=ident, candidates=cands, errors=[], ga_s=1.0, polish_s=2.0, wall_s=3.0)


def test_summarize():
    import kite_b
    h1 = {1000: 5, 2000: 3, 5000: 1, 20000: 0}
    res = [_fake_case("A", 10, h1, 1.0), _fake_case("B", 10, {1000: 9, 2000: 4, 5000: 3, 20000: 1}, 3.0),
           dict(id="C", candidates=[], errors=[dict(code="E_X", msg="m")], ga_s=0.0, polish_s=0.0, wall_s=0.0)]
    s = kite_b.summarize(res, kite_b.BUDGETS)
    assert s["n_cases"] == 3 and s["n_error_cases"] == 1 and s["n_candidates"] == 20
    assert s["hit_rate"] == {"1000": 14 / 20, "2000": 7 / 20, "5000": 4 / 20, "20000": 1 / 20}
    assert s["chosen_polish_evals"] == 5000 and s["fallback_20000"] is False       # 4/20 = 0,20
    assert s["case_polish_s_median"]["5000"] == pytest.approx((55.0 + 165.0) / 2)  # A: 1+...+10, B: 3 x (1+...+10)
    assert s["case_polish_s_median_at_chosen"] == s["case_polish_s_median"]["5000"]
    probe = kite_b.summarize(res, (1000,))
    assert "chosen_polish_evals" not in probe and probe["hit_rate"] == {"1000": 14 / 20}


def test_calibrate_exact_case_small(tune_ids):
    import kite_b
    case = evalkit.load_case(tune_ids[0])
    a = kite_b.calibrate_exact_case(case, 7, 1, (20, 60), cfg=small_cfg())
    b = kite_b.calibrate_exact_case(case, 7, 1, (60, 20), cfg=small_cfg())
    assert a["id"] == case["id"] and a["errors"] == [] and a["budgets"] == [20, 60] and a["candidates"]
    for c in a["candidates"]:
        p20, p60 = c["budgets"]["20"], c["budgets"]["60"]
        assert c["n_evals"] <= 60 and p60["n_evals"] == c["n_evals"] and p60["hit_budget"] == c["hit_budget"]
        assert p20["n_evals"] == min(c["n_evals"], 20) and p20["hit_budget"] is True       # 10+ parametre: 20'de bitmez
        assert c["time_s"] > 0 and np.isfinite(c["exact"])
    key = lambda r: [(c["run"], c["cand"], c["n_evals"], c["hit_budget"], c["exact"]) for c in r["candidates"]]
    assert key(a) == key(b)                                                                  # deterministik


def test_calibrate_exact_refuses_locked_ids(monkeypatch, tmp_path):
    """Araç kimlik listesini kendi süzer: listeye val ya da test kimliği sızsa bile çalışma klasörü açılmadan reddedilir."""
    import kite_b
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(kite_b, "ROOT", tmp_path)
    for locked in (evalkit.load_ids("val")[0], evalkit.load_ids("test")[0]):
        monkeypatch.setattr(kite_b, "calibration_ids", lambda split="x", ident=locked: [ident])
        with pytest.raises(KiteError) as e:
            kite_b.calibrate_exact("artifacts", workers=1)
        assert e.value.code == "E_LOCKED"
        assert list((tmp_path / "artifacts").iterdir()) == []
        with pytest.raises(KiteError) as e:
            kite_b.calibrate_exact_case({"id": locked}, 1, 1, (5,))
        assert e.value.code == "E_LOCKED"


def test_calibrate_exact_pipeline(tmp_path, monkeypatch):
    """İki vaka, tek koşu, küçük bütçe, 2 işçi: klasör, dondurma kaydı, sonuçlar, özet; çalışma klasörü üzerine yazılmaz."""
    import datetime as dt
    import kite_b
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(kite_b, "ROOT", tmp_path)
    study, summ = kite_b.calibrate_exact("artifacts", workers=2, cases=2, runs=1, budgets=[20], cfg=small_cfg())
    assert study.parent == (tmp_path / "artifacts").resolve() and study.name.endswith("_calib_exact")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    ids = evalkit.load_ids("tune")[::4][:2]
    assert fz["ids"] == ids and fz["seed"] == 20260926 and fz["budgets"] == [20] and fz["n_runs"] == 1
    assert fz["kind"] == "probe" and fz["polish"] == "exact" and fz["workers"] == 2
    import kitedock
    ident = fz["identity"]
    assert ident["source_digest"] == kitedock.SOURCE_DIGEST and ident["tool_sha256"] == evalkit.sha256(kite_b.__file__)
    assert "git_head" in ident and "versions" in ident
    rows = [json.loads(l) for l in (study / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(r["id"] for r in rows) == sorted(ids) and all(r["candidates"] for r in rows)
    assert all({"n_evals", "hit_budget", "time_s"} <= set(c) for r in rows for c in r["candidates"])
    assert json.loads((study / "summary.json").read_text(encoding="utf-8"))["n_candidates"] == summ["n_candidates"] > 0
    assert "chosen_polish_evals" not in summ and summ["kind"] == "probe"

    class _Fixed(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return dt.datetime.strptime(study.name[:16], "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc)

    monkeypatch.setattr(kite_b, "datetime", _Fixed)
    with pytest.raises(FileExistsError):                                                   # yeni koşu yeni klasöre
        kite_b._new_study("artifacts")
    with pytest.raises(ValueError, match="artifacts"):
        kite_b._new_study(str(tmp_path / "baska"))
