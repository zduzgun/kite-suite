"""Plan 8 Görev 3 ve 5: B kapısının T1 katmanı (DESIGN_E 3) ve çekirdek hız ölçümü.

T1 (a) ızgara skoru: 3 tune vakası x 2.000 poz (geçerli rastgele kromozomların Numba `decode_nb` pozları ve 0,5 Å
gürültülü kopyaları); 11 terimin her birinde |rust - numba| <= 1e-6.
T1 (b) poz kurma: 3 vaka x 2.000 rastgele (rotvec, trans, tors); koordinat farkı <= 1e-9 Å.
Hız: aynı pozlarda değerlendirme başına süre (Numba döngüsü Numba içinde, Rust döngüsü Rust içinde).

Kullanım (KITE kökünden, WSL): b_t1.py t1 | bench"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package", ROOT / "package/tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

SEED = 20260926
N_POSES = 2000
TERM_TOL = 1e-6
XYZ_TOL = 1e-9


def cases():
    from kitedock import evalkit
    return sorted(evalkit.load_ids("tune"))[:3]


def problem(ident):
    from kitedock import evalkit
    from kitedock.dock import DockProblem
    return DockProblem.from_case(evalkit.load_case(ident))


def poses(prob, n=N_POSES, seed=SEED):
    """n poz: geçerli çözülmüş kromozomlar (n/2) ve 0,5 Å gürültülü kopyaları."""
    import b_profile
    from kitedock.chromosome import decode_nb
    d = prob.ga.dargs
    half = n // 2
    chroms = b_profile._chroms(prob, 4 * half, seed)
    rt = np.empty((4, 3))
    out = []
    for c in chroms:
        x = np.empty((len(d[0]), 3))
        if decode_nb(c, *d, x, rt) >= 0:
            out.append(x)
            if len(out) == half:
                break
    base = np.array(out)
    noisy = base + np.random.default_rng(seed).normal(0.0, 0.5, base.shape)
    return np.ascontiguousarray(np.concatenate([base, noisy]))


def terms_diff(ident, n=N_POSES, seed=SEED):
    from kite_judge.rust_engine import load_core
    from kitedock.fastscore import _all_terms
    prob = problem(ident)
    s = prob.ga.sargs
    sc = load_core().Scorer(s)
    X = poses(prob, n, seed)
    worst = np.zeros(11)
    for x in X:
        a = _all_terms(x, *s)
        b = sc.terms(x)
        worst = np.maximum(worst, np.abs(a - b))
    return dict(id=ident, n=int(len(X)), max_abs_per_term=worst.tolist(), max_abs=float(worst.max()))


def build_diff(ident, n=N_POSES, seed=SEED):
    from kite_judge.rust_engine import load_core, pose_tuple
    prob = problem(ident)
    b = prob.ga.builder
    core = load_core()
    pt = pose_tuple(b)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(n):
        rv, tr, to = rng.uniform(-2.0, 2.0, 3), rng.normal(0.0, 2.0, 3), rng.uniform(-np.pi, np.pi, b.n_tors)
        worst = max(worst, float(np.abs(b.build(rv, tr, to) - core.build_xyz(pt, rv, tr, to)).max()))
    return dict(id=ident, n=n, max_abs=worst)


def decode_diff(ident, n=N_POSES, seed=SEED):
    """Görev 4: rastgele kromozomlarda Numba decode_nb ile Rust decode; kod eşleşme oranı ve ikisi de geçerliyken
    koordinat farkı (SVD uygulaması farklı)."""
    import b_profile
    from kite_judge.rust_engine import load_core
    from kitedock.chromosome import decode_nb
    prob = problem(ident)
    d = prob.ga.dargs
    core = load_core()
    chroms = b_profile._chroms(prob, n, seed)
    rt = np.empty((4, 3))
    same, worst, both = 0, 0.0, 0
    for c in chroms:
        x = np.empty((len(d[0]), 3))
        ka = decode_nb(c, *d, x, rt)
        kb, y, _ = core.decode(d, c)
        same += int(ka == kb)
        if ka >= 0 and kb >= 0:
            both += 1
            worst = max(worst, float(np.abs(x - y).max()))
    return dict(id=ident, n=int(n), code_match=same / n, n_both_valid=both, max_abs=worst)


def refine_diff(ident, n_runs=5, seed=SEED, max_evals=5000):
    """T1 (c): Numba GA adaylarından (5 koşu x 10 aday) aynı x0 ile tek cila; Numba refine_pose_fast ile Rust refine."""
    import kite_judge_pool as KP
    from kite_judge.rust_engine import load_core, pose_tuple
    from kitedock.chromosome import byte_to_delta, rt_to_params
    from kitedock.dock import select_candidates
    from kitedock.fastlocal import refine_pose_fast
    from kitedock.ga_core import GAConfig, run_ga
    prob = problem(ident)
    ga = prob.ga
    cfg = GAConfig(**dict(KP.motor_a_config()["cfg"], n_ops=3000))
    core = load_core()
    pt = pose_tuple(ga.builder)
    center = ga.builder.arrays["center"]
    rows, same_n, same_hit, ws, wx = 0, 0, 0, 0.0, 0.0
    for s in np.random.SeedSequence(seed).spawn(n_runs):
        res = run_ga(ga, s, cfg)
        for i in select_candidates(res, cfg.n_keep, cfg.niche_rmsd):
            rotvec, trans = rt_to_params(res.rts[i], center)
            tors = byte_to_delta(res.chroms[i, :ga.spec.n_tors])
            a = refine_pose_fast(ga.builder, ga.scorer, rotvec, trans, tors, max_evals=max_evals)
            b = core.refine(pt, ga.sargs, np.concatenate([trans, rotvec, tors]), max_evals)
            xa = np.concatenate([a["trans"], a["rotvec"], a["tors"]])
            rows += 1
            same_n += int(a["n_evals"] == b["n_evals"])
            same_hit += int(a["hit_budget"] == b["hit_budget"])
            ws = max(ws, abs(a["score"] - b["score"]))
            wx = max(wx, float(np.abs(xa - b["x"]).max()))
    return dict(id=ident, n=rows, n_evals_equal=same_n, hit_equal=same_hit, max_abs_score=ws, max_abs_x=wx)


def bench(ident, n=N_POSES, seed=SEED, repeat=5):
    import b_profile
    from kite_judge.rust_engine import load_core
    prob = problem(ident)
    s = prob.ga.sargs
    X = poses(prob, n, seed)
    _, loop_terms = b_profile._loops()
    loop_terms(X[:2], s)
    t_nb = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        acc_nb = loop_terms(X, s)
        t_nb.append(1e9 * (time.perf_counter() - t0) / len(X))
    sc = load_core().Scorer(s)
    t_rs = []
    for _ in range(repeat):
        ns, acc_rs = sc.bench_eval(X)
        t_rs.append(ns)
    nb, rs = float(np.median(t_nb)), float(np.median(t_rs))
    return dict(id=ident, n=int(len(X)), numba_ns=nb, rust_ns=rs, ratio=nb / rs, sum_numba=float(acc_nb), sum_rust=float(acc_rs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["t1", "bench"])
    ns = ap.parse_args(argv)
    name = "b_t1" if ns.cmd == "t1" else "b_kernel_bench"
    study = ROOT / "artifacts" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{name}"
    study.mkdir(parents=True, exist_ok=False)
    if ns.cmd == "t1":
        out = dict(kind="b_t1", terms=[terms_diff(i) for i in cases()], build=[build_diff(i) for i in cases()],
                   decode=[decode_diff(i) for i in cases()], refine=[refine_diff(i) for i in cases()], term_tol=TERM_TOL, xyz_tol=XYZ_TOL)
        out["passed_ab"] = all(r["max_abs"] <= TERM_TOL for r in out["terms"]) and all(r["max_abs"] <= XYZ_TOL for r in out["build"])
    else:
        out = dict(kind="b_kernel_bench", rows=[bench(i) for i in cases()])
    from kite_judge.rust_engine import load_core
    out.update(created_utc=datetime.now(timezone.utc).isoformat(), seed=SEED, kite_core=load_core().version())
    (study / f"{ns.cmd}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(study)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
