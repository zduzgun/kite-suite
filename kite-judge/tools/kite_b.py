"""KITE Plan 4 (motor B) araçları. Bu görevde (Görev 4) yalnız `calibrate-exact` alt komutu; sonraki görevler alt
komut ekler.

  calibrate-exact --out artifacts --split splits/motorB [--workers 4] [--cases N] [--runs 10] [--budgets 1000,2000,...]

Kesin (ızgarasız) ChemPLP skorunda yapılan cilanın bütçesini kalibre eder (`ScoreConfig.polish = "exact"`). Vakalar
tune[::4] (31 vaka), tohum 20260926, vaka başına 10 GA koşusu, GAConfig varsayılanları; her koşunun nişleri farklı en iyi
`n_keep` adayı kesin skorda cilalanır (Görev 4b: `fastlocal.refine_pose_exact`, Numba `ExactFastScorer`; saf Python
`local.refine_pose` + `ReferenceScorer` ile aynı Nelder-Mead, skor 1e-8 içinde). Kural: bütçeye takılan aday oranı
<= 0,20 olan en küçük bütçe (1000, 2000, 5000, 20000); hiçbiri değilse 20000 ve uyarı. RMSD yok, kristal koordinat yok.

Her aday yalnız en büyük bütçeyle bir kez cilalanır; daha küçük bütçelerin sonucu bundan çıkar. Nelder-Mead
deterministiktir ve bütçe dolana ya da yakınsayana dek aynı yolu izler; yani b bütçeli çalışma, sınırsız çalışmanın ilk b
değerlendirmesidir. Yakınsama n_tam değerlendirmede olduysa b bütçesinde değerlendirme sayısı min(n_tam, b) ve bütçeye
takılma (n_tam > b) ya da en büyük bütçede takılmadır (`derive_budget_stats`, testle ayrı ayrı cilalamaya karşı
doğrulanır). Bütçe başına süre, ölçülen sürenin değerlendirme oranıyla ölçeklenmesidir (değerlendirme maliyeti sabit
kabul edilir).

Çıktı: artifacts/<UTC>_calib_exact/ (var olan klasörün üzerine yazılmaz): protocol_freeze.json (araç SHA256, SOURCE_DIGEST,
git başı, kimlikler, tohum, bütçeler), results.jsonl (vaka başına, aday başına n_evals, hit_budget, süre), summary.json.
Test ve val kimlikleri reddedilir (evalkit.refuse_locked).
Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_b.py calibrate-exact --out artifacts
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from kitedock import SOURCE_DIGEST, __version__, evalkit  # noqa: E402
from kitedock import dock as D  # noqa: E402
from kitedock.chromosome import byte_to_delta, rt_to_params  # noqa: E402
from kitedock.errors import KiteError  # noqa: E402
from kitedock.ga_core import GAConfig, run_ga  # noqa: E402
from kitedock.fastlocal import refine_pose_exact  # noqa: E402

SEED = 20260926
N_RUNS = 10
CASE_STEP = 4                         # tune[::4] (31 vaka)
BUDGETS = (1000, 2000, 5000, 20000)
MAX_HIT = 0.20                        # bütçeye takılan aday oranı <= %20 olan en küçük bütçe
WORKERS = 4


# ---------------- kurallar (saf işlevler; test edilir) ----------------
def derive_budget_stats(n_full, hit_full, budgets):
    """En büyük bütçeyle bir kez cilalanan adayın (n_full değerlendirme, hit_full bütçeye takıldı mı) her bütçedeki
    sonucu: {bütçe: (değerlendirme sayısı, bütçeye takıldı mı)}. Bütçeli çalışma sınırsız çalışmanın önekidir:
    takılma = hit_full ya da n_full > b; değerlendirme sayısı min(n_full, b)."""
    return {int(b): (min(int(n_full), int(b)), bool(hit_full or n_full > b)) for b in budgets}


def choose_budget(rates, budgets=BUDGETS, max_hit=MAX_HIT):
    """rates: {bütçe: bütçeye takılma oranı}. En küçük uygun bütçe; hiçbiri değilse (en büyük bütçe, True)."""
    for b in sorted(budgets):
        if rates[b] <= max_hit:
            return b, False
    return max(budgets), True


def calibration_ids(split_dir="splits/motorB"):
    """tune[::4]. Bölme klasörü evalkit'in kilitli bölmesiyle aynı olmalı; tune listesi split.json SHA256'sıyla
    doğrulanır (evalkit.load_ids). val ve test kimlikleri bu listede bulunamaz."""
    d = Path(split_dir)
    d = (evalkit.ROOT / d if not d.is_absolute() else d).resolve()
    if d != evalkit.SPLIT_DIR.resolve():
        raise ValueError(f"--split {split_dir}: {evalkit.SPLIT_DIR} olmalı (kilitli bölme)")
    return evalkit.load_ids("tune")[::CASE_STEP]


# ---------------- vaka işi ----------------
def calibrate_exact_case(case, seed, n_runs, budgets, cfg=GAConfig(), cache_dir=D.GRID_CACHE, torsion="mmff"):
    """Bir vakada n_runs GA koşusu (SeedSequence(seed).spawn, dock ile aynı); her koşunun nişleri farklı en iyi n_keep
    adayı kesin skorda en büyük bütçeyle cilalanır, her bütçenin sonucu derive_budget_stats ile çıkar."""
    evalkit.refuse_locked(case["id"])
    t0 = time.perf_counter()
    budgets = tuple(sorted(int(b) for b in budgets))
    base = dict(id=case["id"], seed=int(seed), n_runs=int(n_runs), budgets=list(budgets))
    try:
        problem = D.DockProblem.from_case(case, cache_dir, torsion=torsion)
        fast = problem.exact_fast
    except KiteError as e:
        return dict(base, candidates=[], errors=[dict(code=e.code, msg=str(e))], ga_s=0.0, polish_s=0.0,
                    wall_s=time.perf_counter() - t0)
    spec, center = problem.ga.spec, problem.ga.builder.arrays["center"]
    # Görev 4b: kesin skorer kurulumu ve Numba önbellek yükü aday süresine girmesin (1 değerlendirmelik ısıtma).
    refine_pose_exact(problem.ga.builder, fast, np.zeros(3), np.zeros(3), np.zeros(spec.n_tors), max_evals=1)
    cands, errors, ga_s, polish_s = [], [], 0.0, 0.0
    for run, seq in enumerate(np.random.SeedSequence(int(seed)).spawn(int(n_runs))):
        t1 = time.perf_counter()
        try:
            res = run_ga(problem.ga, seq, cfg)
        except KiteError as e:
            errors.append(dict(code=e.code, msg=str(e), run=run))
            continue
        ga_s += time.perf_counter() - t1
        for k, i in enumerate(D.select_candidates(res, cfg.n_keep, cfg.niche_rmsd)):
            rotvec, trans = rt_to_params(res.rts[i], center)
            t2 = time.perf_counter()
            p = refine_pose_exact(problem.ga.builder, fast, rotvec, trans,
                                  byte_to_delta(res.chroms[i, :spec.n_tors]), max_evals=budgets[-1])
            dt = time.perf_counter() - t2
            polish_s += dt
            n_full, hit_full = int(p["n_evals"]), bool(p["hit_budget"])
            per = {str(b): dict(n_evals=n, hit_budget=h, time_s=dt * n / max(n_full, 1))
                   for b, (n, h) in derive_budget_stats(n_full, hit_full, budgets).items()}
            cands.append(dict(run=run, cand=k, n_evals=n_full, hit_budget=hit_full, time_s=dt,
                              exact=float(p["score"]), budgets=per))
    return dict(base, candidates=cands, errors=errors, ga_s=ga_s, polish_s=polish_s, wall_s=time.perf_counter() - t0)


def _case_task(ident, seed, n_runs, budgets, cfg):
    """Havuz işçisi: bir vaka. Kodlu olmayan istisna vakayı düşürür ama çalışmayı değil (kayda geçer, paydada kalır)."""
    try:
        return calibrate_exact_case(evalkit.load_case(ident), seed, n_runs, budgets, cfg=cfg)
    except Exception:  # noqa: BLE001
        return dict(id=ident, seed=int(seed), n_runs=int(n_runs), budgets=list(budgets), candidates=[],
                    errors=[dict(code="E_CRASH", msg=traceback.format_exc()[-2000:])], ga_s=0.0, polish_s=0.0,
                    wall_s=0.0)


# ---------------- özet ----------------
def summarize(results, budgets):
    """results: vaka sonuçları. Oran = tüm vakaların tüm adaylarında bütçeye takılan / aday. Süre: vaka başına
    cila süresi (10 koşu) bütçe başına, vakalar üzerinde ortanca; saniye / kesin değerlendirme."""
    budgets = tuple(sorted(int(b) for b in budgets))
    cands = [c for r in results for c in r["candidates"]]
    n = len(cands)
    rates = {b: (sum(c["budgets"][str(b)]["hit_budget"] for c in cands) / n if n else 1.0) for b in budgets}
    case_polish = {str(b): [sum(c["budgets"][str(b)]["time_s"] for c in r["candidates"])
                            for r in results if r["candidates"]] for b in budgets}
    tot_t, tot_n = sum(c["time_s"] for c in cands), sum(c["n_evals"] for c in cands)
    out = dict(n_cases=len(results), n_error_cases=sum(bool(r["errors"]) for r in results), n_candidates=n,
               hit_rate={str(b): rates[b] for b in budgets},
               n_evals_full=dict(median=float(np.median([c["n_evals"] for c in cands])) if n else None,
                                 mean=float(np.mean([c["n_evals"] for c in cands])) if n else None),
               s_per_eval=(tot_t / tot_n if tot_n else None),
               candidate_s_median_at_max_budget=float(np.median([c["time_s"] for c in cands])) if n else None,
               case_polish_s_median={b: (float(np.median(v)) if v else None) for b, v in case_polish.items()},
               ga_s_total=float(sum(r["ga_s"] for r in results)), polish_s_total=float(sum(r["polish_s"] for r in results)),
               budgets=list(budgets))
    if tuple(budgets) == BUDGETS:
        chosen, fallback = choose_budget(rates)
        out.update(chosen_polish_evals=chosen, fallback_20000=fallback,
                   case_polish_s_median_at_chosen=out["case_polish_s_median"][str(chosen)])
    return out


# ---------------- çalışma klasörü ----------------
def _jsonable(v):
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return v if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def _dump(obj, **kw):
    return json.dumps(_jsonable(obj), sort_keys=True, ensure_ascii=False, allow_nan=False, **kw)


def _identity():
    import numba
    import rdkit
    import scipy
    from kite_dock import git_state
    head, dirty = git_state()
    return dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                              rdkit=rdkit.__version__, numba=numba.__version__, kitedock=__version__),
                git_head=head, git_dirty=dirty)


def _new_study(out):
    art = (ROOT / out if not Path(out).is_absolute() else Path(out)).resolve()
    if art != (ROOT / "artifacts").resolve():
        raise ValueError("--out artifacts olmalı (çalışma klasörü artifacts/<UTC damga>_calib_exact/)")
    study = art / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_calib_exact"
    study.mkdir(parents=True, exist_ok=False)
    return study


def calibrate_exact(out, split="splits/motorB", workers=WORKERS, cases=None, runs=N_RUNS, budgets=BUDGETS,
                    cfg=GAConfig(), seed=SEED):
    """Tüm vakalar bir süreç havuzunda (vaka başına bir süreç, tek iş parçacığı); sonuçlar bittikçe results.jsonl'a
    eklenir. cases ya da budgets varsayılandan farklıysa çalışma "probe" olarak işaretlenir (bütçe seçilmez)."""
    ids = calibration_ids(split)
    if cases is not None:
        ids = ids[:int(cases)]
    for i in ids:                                              # kapalı başarısız: val/test kimliği reddedilir
        evalkit.refuse_locked(i)
    budgets = tuple(sorted(int(b) for b in budgets))
    study = _new_study(out)
    kind = "calibration" if (cases is None and tuple(budgets) == BUDGETS and int(runs) == N_RUNS) else "probe"
    fz = dict(kind=kind, created_utc=study.name[:16], ids=ids, seed=int(seed), n_runs=int(runs), budgets=list(budgets),
              max_hit_rate=MAX_HIT, workers=int(workers), cfg=asdict(cfg), torsion="mmff", polish="exact",
              split_dir=str(split), tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]), identity=_identity(),
              rules=("tune[::4], tohum 20260926, 10 GA koşusu, GAConfig varsayılanları; her koşunun nişleri farklı en iyi "
                     "n_keep adayı kesin skorda (Görev 4b: Numba ExactFastScorer, ReferenceScorer ile 1e-8 içinde) "
                     "fastlocal.refine_pose_exact ile en büyük bütçeyle cilalanır, küçük bütçelerin sonucu önek "
                     "özelliğinden çıkar. Oran = tüm adaylarda bütçeye takılan / aday. "
                     "Seçim: oranı <= 0,20 olan en küçük bütçe; hiçbiri değilse 20000 ve uyarı. RMSD yok."))
    (study / "protocol_freeze.json").write_text(_dump(fz, indent=1), encoding="utf-8")
    res_path = study / "results.jsonl"
    results = []
    t0 = time.perf_counter()
    with D._single_thread_env(), ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(_case_task, i, seed, runs, budgets, cfg): i for i in ids}
        for k, f in enumerate(as_completed(futs)):
            r = f.result()
            results.append(r)
            with open(res_path, "a", encoding="utf-8") as fh:
                fh.write(_dump(r) + "\n")
            hits = ", ".join(f"{b}:{sum(c['budgets'][str(b)]['hit_budget'] for c in r['candidates'])}" for b in budgets)
            print(f"[{k + 1}/{len(ids)}] {r['id']}: aday {len(r['candidates'])}, takılan {hits}, cila {r['polish_s']:.1f} s, "
                  f"vaka {r['wall_s']:.1f} s", flush=True)
    results.sort(key=lambda r: ids.index(r["id"]))
    summary = dict(summarize(results, budgets), kind=kind, wall_s=time.perf_counter() - t0)
    (study / "summary.json").write_text(_dump(summary, indent=1), encoding="utf-8")
    print(_dump(summary, indent=1))
    if summary.get("fallback_20000"):
        print("UYARI: hiçbir bütçe %20 koşulunu sağlamadı; 20000 seçildi (kullanıcıya bildir)")
    return study, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate-exact")
    c.add_argument("--out", required=True)
    c.add_argument("--split", default="splits/motorB")
    c.add_argument("--workers", type=int, default=WORKERS)
    c.add_argument("--cases", type=int, default=None, help="yalnız ilk N vaka (zamanlama sondası)")
    c.add_argument("--runs", type=int, default=N_RUNS)
    c.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    a = ap.parse_args(argv)
    if a.cmd == "calibrate-exact":
        calibrate_exact(a.out, a.split, a.workers, a.cases, a.runs, [int(b) for b in a.budgets.split(",")])


if __name__ == "__main__":
    main()
