"""Plan 8 Görev 1: KITE motor A profili ve ölçeklenme ölçümü (DESIGN_E 3; kapı değil, ölçüm).

kernel_times: dondurulmuş Numba çekirdeklerini ayrı ayrı zamanlar (decode_nb, _all_terms, ikisi birlikte GA
değerlendirmesi, refine_pose_fast, ReferenceScorer.score). Döngüler Numba içinde koşar (Python çağrı yükü yok);
cila ve kesin skor Python'dan çağrılır, çünkü dock() de böyle çağırır.
scaling: aynı vaka ve tohumda kitedock.dock.dock, işçi sayısı 1, 2, 4, 8, 10; duvar süresi ve koşu başına GA ve
cila süresi toplamı. Bu PC melez çekirdekli bir dizüstü işlemcisidir; ölçeklenme sonuçları başka makineye aktarılmaz.

Kullanım (KITE kökünden, WSL): b_profile.py [--n 2000] [--cases 3]"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

SEED = 20260926
WORKERS = (1, 2, 4, 8, 10)
N_POLISH = 20


def summarize(times):
    """times[name] = dict(total_s, n). Dönüş: name -> us_per_eval ve share (us_per_eval payı)."""
    us = {k: 1e6 * v["total_s"] / v["n"] for k, v in times.items()}
    tot = sum(us.values())
    return {k: dict(us_per_eval=us[k], share=us[k] / tot if tot else 0.0, n=int(times[k]["n"])) for k in times}


def scaling_summary(rows):
    """rows: workers, wall_s, ga_s, polish_s (koşu toplamları). per_run_slowdown: (ga+polish) / 1 işçideki;
    speedup_wall: 1 işçideki duvar / bu duvar."""
    base = next(r for r in rows if r["workers"] == 1)
    b_cpu, b_wall = base["ga_s"] + base["polish_s"], base["wall_s"]
    return [dict(r, per_run_slowdown=(r["ga_s"] + r["polish_s"]) / b_cpu, speedup_wall=b_wall / r["wall_s"]) for r in rows]


def _loops():
    from numba import njit
    from kitedock.chromosome import decode_nb
    from kitedock.fastscore import _all_terms

    @njit
    def loop_decode(chroms, d, xyz, rt):
        n_ok = 0
        for i in range(chroms.shape[0]):
            k = decode_nb(chroms[i], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], d[12],
                          d[13], d[14], d[15], d[16], d[17], d[18], d[19], xyz[i], rt)
            if k >= 0:
                n_ok += 1
        return n_ok

    @njit
    def loop_terms(xyz, s):
        acc = 0.0
        for i in range(xyz.shape[0]):
            acc += _all_terms(xyz[i], s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12],
                              s[13], s[14], s[15], s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25],
                              s[26], s[27], s[28], s[29], s[30], s[31], s[32], s[33], s[34], s[35]).sum()
        return acc

    return loop_decode, loop_terms


def _chroms(problem, n, seed):
    from kitedock.ga_core import _random_chrom, seed_nb
    spec = problem.ga.spec
    seed_nb(seed)
    out = np.zeros((n, spec.length), dtype=np.int64)
    for i in range(n):
        _random_chrom(out[i], spec.n_tors, spec.alpha, spec.gene_class)
    return out


def kernel_times(ident, n=2000, seed=SEED):
    import kite_judge_pool as KP
    from kitedock import evalkit
    from kitedock.chromosome import byte_to_delta, rt_to_params
    from kitedock.dock import DockProblem
    from kitedock.fastlocal import refine_pose_fast
    from kitedock.chromosome import decode_nb
    problem = DockProblem.from_case(evalkit.load_case(ident))
    ga, d, s = problem.ga, problem.ga.dargs, problem.ga.sargs
    loop_decode, loop_terms = _loops()
    chroms = _chroms(problem, n, seed)
    n_atoms = len(d[0])
    xyz = np.zeros((n, n_atoms, 3))
    rt = np.empty((4, 3))
    loop_decode(chroms[:2], d, xyz[:2], rt)                     # derleme ve ısıtma
    t0 = time.perf_counter()
    n_ok = loop_decode(chroms, d, xyz, rt)
    t_dec = time.perf_counter() - t0
    valid = np.array([decode_nb(chroms[i], *d, xyz[i], rt) >= 0 for i in range(n)])
    xv = np.ascontiguousarray(xyz[valid])
    loop_terms(xv[:2], s)
    t0 = time.perf_counter()
    loop_terms(xv, s)
    t_terms = time.perf_counter() - t0
    polish_evals = KP.motor_a_config()["polish_evals"]
    center = ga.builder.arrays["center"]
    idx = np.where(valid)[0][:N_POLISH]
    pol_s, pol_n, ex_s = 0.0, 0, 0.0
    for i in idx:
        decode_nb(chroms[i], *d, xyz[i], rt)
        rotvec, trans = rt_to_params(rt, center)
        tors = byte_to_delta(chroms[i, :ga.spec.n_tors])
        if pol_n == 0:
            refine_pose_fast(ga.builder, ga.scorer, rotvec, trans, tors, max_evals=50)    # ısıtma
        t0 = time.perf_counter()
        p = refine_pose_fast(ga.builder, ga.scorer, rotvec, trans, tors, max_evals=int(polish_evals))
        pol_s += time.perf_counter() - t0
        pol_n += int(p["n_evals"])
        t0 = time.perf_counter()
        problem.exact.score(p["xyz"])
        ex_s += time.perf_counter() - t0
    times = dict(decode=dict(total_s=t_dec, n=n), terms=dict(total_s=t_terms, n=int(valid.sum())))
    return dict(id=ident, n=n, n_valid=int(n_ok), n_atoms=n_atoms, n_tors=int(ga.spec.n_tors),
                ga_eval=summarize(times), polish=dict(n_candidates=len(idx), n_evals=pol_n, total_s=pol_s,
                                                      us_per_eval=1e6 * pol_s / max(pol_n, 1)),
                exact=dict(n=len(idx), total_s=ex_s, ms_per_call=1e3 * ex_s / max(len(idx), 1)),
                grid_bytes=int(ga.scorer.grids.nbytes), grid_shape=list(ga.scorer.grids.shape))


def scaling(ident, workers=WORKERS, seed=SEED):
    import kite_judge_pool as KP
    from kitedock import evalkit
    from kitedock.dock import dock
    from kitedock.ga_core import GAConfig
    mcfg = KP.motor_a_config()
    case = evalkit.load_case(ident)
    rows = []
    for w in workers:
        t0 = time.perf_counter()
        r = dock(case, seed, mcfg["n_runs"], polish_evals=mcfg["polish_evals"], workers=int(w), cfg=GAConfig(**mcfg["cfg"]))
        rows.append(dict(workers=int(w), wall_s=time.perf_counter() - t0, ga_s=float(sum(x["ga_s"] for x in r["runs"])),
                         polish_s=float(sum(x["polish_s"] for x in r["runs"])), n_poses=len(r["poses"]),
                         best_exact=float(r["poses"][0]["exact"]) if r["poses"] else None))
    return scaling_summary(rows)


def main(argv=None):
    from kitedock import evalkit
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--cases", type=int, default=3)
    ns = ap.parse_args(argv)
    ids = sorted(evalkit.load_ids("tune"))[:ns.cases]
    study = ROOT / "artifacts" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_b_profile"
    study.mkdir(parents=True, exist_ok=False)
    out = dict(kind="b_profile", plan="docs/PLAN8_SPEED_B.md Görev 1", created_utc=datetime.now(timezone.utc).isoformat(),
               seed=SEED, ids=ids, kernels=[kernel_times(i, ns.n) for i in ids], scaling=scaling(ids[0]))
    (study / "profile.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    print(json.dumps(dict(kernels=[dict(id=k["id"], ga_eval=k["ga_eval"], polish_us=k["polish"]["us_per_eval"],
                                        exact_ms=k["exact"]["ms_per_call"], grid_mb=k["grid_bytes"] / 1e6) for k in out["kernels"]],
                          scaling=out["scaling"]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
