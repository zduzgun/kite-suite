"""Plan 8: Rust motoru (kite_core) bağlantısı. Görev 2: eklentinin yüklenmesi; sessiz numba geri dönüşü yok.

kite_core önce normal içe aktarmayla, olmazsa `KITE_CORE_SITE` (varsayılan ~/kite_wsl/package/kite_core/site) klasöründen
yüklenir. Yüklenemezse PackageError("E_ENGINE") (CLI çıkış 4)."""
import importlib
import os
import sys
from pathlib import Path

from .errors import PackageError

DEFAULT_SITE = Path.home() / "kite_wsl/package/kite_core/site"


def load_core():
    try:
        return importlib.import_module("kite_core")
    except ImportError:
        pass
    site = os.environ.get("KITE_CORE_SITE", str(DEFAULT_SITE))
    if Path(site).is_dir() and site not in sys.path:
        sys.path.insert(0, site)
    try:
        return importlib.import_module("kite_core")
    except ImportError as e:
        raise PackageError("E_ENGINE", f"kite_core yüklenemedi ({site}): {e}") from e


def pose_tuple(builder):
    """PoseBuilder.arrays -> kite_core poz demeti (xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx)."""
    a = builder.arrays
    return (a["xyz0"], a["center"], a["order"], a["bond_j"], a["bond_k"], a["mv_ptr"], a["mv_idx"])


def seed_bytes(seed_seq):
    """SeedSequence -> PCG64 tohumu (32 bayt, 8 x uint32 küçük sonlu)."""
    import numpy as np
    return np.asarray(seed_seq.generate_state(8, np.uint32), dtype="<u4").tobytes()


def ga_cfg_dict(cfg):
    return dict(n_islands=int(cfg.n_islands), pop=int(cfg.pop), n_ops=int(cfg.n_ops), p_cross=float(cfg.p_cross),
                p_mut=float(cfg.p_mut), niche_rmsd=float(cfg.niche_rmsd))


def run_ga_rust(problem, seed_seq, cfg=None):
    """ga_core.run_ga karşılığı (Rust, PCG64). Dönüş GAResult; başlangıç kurulamazsa FitError("E_NO_FIT")."""
    import numpy as np
    from kitedock.chromosome import FitError
    from kitedock.ga_core import (C_CHILD, C_DUP, C_INIT, C_INIT_BAD, C_INVALID, C_MIGR_DUP, C_NICHE, C_VIOL,
                                  MAX_INIT_TRIES, GAConfig, GAResult, rank_weights)
    cfg = cfg or GAConfig()
    if abs(cfg.p_cross + cfg.p_mut + cfg.p_migr - 1.0) > 1e-12:
        raise ValueError("Operatör olasılıkları toplamı 1 olmalı")
    spec = problem.spec
    cw = np.cumsum(rank_weights(cfg.pop, cfg.sel_pressure))
    r = load_core().run_ga(problem.dargs, problem.sargs, ga_cfg_dict(cfg), seed_bytes(seed_seq),
                           np.asarray(problem.niche_idx, dtype=np.int64), np.asarray(problem.mut_genes, dtype=np.int64),
                           np.asarray(spec.alpha, dtype=np.int64), np.asarray(spec.gene_class, dtype=np.int64), cw)
    if r["status"] != 0:
        raise FitError("E_NO_FIT", f"başlangıç bireyi {MAX_INIT_TRIES} denemede geçerli çözülemedi")
    cnt, ops = r["cnt"], r["ops"]
    n_evals = int(cnt[C_INIT] + cnt[C_CHILD] - cnt[C_DUP])
    problem.scorer.n_evals += n_evals - int(cnt[C_INVALID] + cnt[C_INIT_BAD])
    return GAResult(chroms=r["chroms"], grid_scores=r["grid_scores"], rts=r["rts"], niche=r["niche"], xyz=r["xyz"],
                    island=np.repeat(np.arange(cfg.n_islands), cfg.pop), n_ops=int(sum(ops)), ops_by_kind=np.array(ops),
                    n_children=int(cnt[C_CHILD]), n_init_evals=int(cnt[C_INIT]), n_evals=n_evals,
                    n_invalid=int(cnt[C_INVALID]), n_dup=int(cnt[C_DUP]), n_init_invalid=int(cnt[C_INIT_BAD]),
                    n_migr_dup=int(cnt[C_MIGR_DUP]), n_niche_repl=int(cnt[C_NICHE]), best_violations=int(cnt[C_VIOL]),
                    init_best=float(r["init_best"]))


def dock_rust(case, seed, n_runs, *, polish_evals, threads=1, cfg=None, cache_dir=None):
    """kitedock.dock.dock karşılığı (motor A, Rust koşuları). Sonuç sözlüğü dock() ile aynı anahtarlar ve ek olarak
    engine="rust", kite_core_version. Kesin skor (ReferenceScorer) ve kümeleme dondurulmuş Python kodudur."""
    import time
    from dataclasses import asdict

    import numpy as np
    from kitedock import SOURCE_DIGEST, __version__, evalkit
    from kitedock import dock as D
    from kitedock.errors import KiteError
    from kitedock.ga_core import GAConfig, rank_weights
    cfg = cfg or GAConfig()
    cache_dir = cache_dir if cache_dir is not None else D.GRID_CACHE
    evalkit.refuse_locked(case["id"])
    if abs(cfg.p_cross + cfg.p_mut + cfg.p_migr - 1.0) > 1e-12:
        raise ValueError("Operatör olasılıkları toplamı 1 olmalı")
    core = load_core()
    t0 = time.perf_counter()
    base = dict(case=case["id"], seed=int(seed), n_runs=int(n_runs), polish_evals=int(polish_evals), workers=int(threads),
                cfg=asdict(cfg), kite_version=__version__, source_digest=SOURCE_DIGEST, engine="rust",
                kite_core_version=core.version())
    try:
        problem = D.DockProblem.from_case(case, cache_dir)
    except KiteError as e:
        return D._failed(base, e, t0)
    try:
        maps, sym_fallback = D.symmetry_maps(problem.lig), False
    except KiteError as e:
        if e.code != "E_SYMMETRY":
            raise
        maps, sym_fallback = np.arange(len(problem.lig.heavy), dtype=np.int64)[None], True
    t_setup = time.perf_counter() - t0
    ga, spec = problem.ga, problem.ga.spec
    seeds = [seed_bytes(s) for s in np.random.SeedSequence(int(seed)).spawn(int(n_runs))]
    outs = core.dock_runs(ga.dargs, ga.sargs, ga_cfg_dict(cfg), seeds, np.asarray(ga.niche_idx, dtype=np.int64),
                          np.asarray(ga.mut_genes, dtype=np.int64), np.asarray(spec.alpha, dtype=np.int64),
                          np.asarray(spec.gene_class, dtype=np.int64), np.cumsum(rank_weights(cfg.pop, cfg.sel_pressure)),
                          int(cfg.n_keep), int(polish_evals), int(threads))
    runs_out = []
    for r, o in enumerate(outs):
        if o["status"] != 0:
            runs_out.append(dict(run=r, cands=[], error=dict(code="E_NO_FIT", msg="başlangıç bireyi geçerli çözülemedi"),
                                 stats={}, ga_s=0.0, polish_s=0.0))
            continue
        t1 = time.perf_counter()
        cands = [dict(xyz=c["xyz"], rotvec=c["rotvec"], trans=c["trans"], tors=c["tors"], grid=float(c["grid"]),
                      exact=float(problem.exact.score(c["xyz"])), polish_evals=int(c["polish_evals"]),
                      hit_budget=bool(c["hit_budget"]), run=r, ga_grid=float(c["ga_grid"])) for c in o["cands"]]
        stats = {k: o[k] for k in ("n_evals", "n_invalid", "n_dup", "n_migr_dup", "n_init_invalid", "best_violations",
                                   "init_best", "ga_best")}
        stats["ops_by_kind"] = [int(v) for v in o["ops_by_kind"]]
        runs_out.append(dict(run=r, cands=cands, error=None, stats=stats, ga_s=float(o["ga_s"]),
                             polish_s=float(o["polish_s"]) + time.perf_counter() - t1))
    t_runs = time.perf_counter()
    cands = [c for o in runs_out for c in o["cands"]]
    poses = D.cluster_poses(cands, problem.lig.heavy, maps)
    t_end = time.perf_counter()
    errors = [dict(o["error"], run=o["run"]) for o in runs_out if o["error"]]
    runs = [dict(run=o["run"], ga_s=o["ga_s"], polish_s=o["polish_s"], n_cands=len(o["cands"]), **o["stats"]) for o in runs_out]
    n_polish = sum(c["polish_evals"] for c in cands)
    return dict(base, poses=poses, errors=errors, formal_charged=problem.formal_charged, symmetry_fallback=sym_fallback,
                n_evals=int(sum(o["stats"].get("n_evals", 0) for o in runs_out) + n_polish), n_polish_evals=int(n_polish),
                n_candidates=len(cands), n_hit_budget=int(sum(c["hit_budget"] for c in cands)),
                n_nonfinite=int(sum(not np.isfinite(c["exact"]) for c in cands)), runs=runs,
                timing=dict(wall_s=t_end - t0, setup_s=t_setup, runs_wall_s=t_runs - t0 - t_setup, cluster_s=t_end - t_runs,
                            grid_from_cache=bool(problem.ga.scorer.from_cache)))
