"""Docking boru hattı (Plan 2 Görev 5; PLAN2 sapma 1 ve 8; ADR-K1-1).

Bir vaka: ana süreç ızgarayı kurar ve önbelleğe yazar (ısıtma), ardından n_runs bağımsız GA koşusu süreç havuzunda
(spawn) yürür. Koşu r'nin tohumu SeedSequence(seed).spawn(n_runs)[r]; sonuçlar koşu sırasıyla toplanır, bu yüzden çıktı
işçi sayısından bağımsızdır. Her koşudan nişleri farklı en iyi n_keep birey aday olur; her aday ızgara skoru üzerinde
Nelder-Mead ile cilalanır (bütçe polish_evals), kesin ChemPLP (ReferenceScorer) ile skorlanır. ScoreConfig.polish
"exact" ise cila ızgarada değil doğrudan kesin skorda yürür (Plan 4 Görev 4; Görev 4b'den beri Numba ExactFastScorer
üzerinde, ReferenceScorer ile 1e-8 içinde). Tüm koşuların adayları
kesin skora göre sıralanır ve simetri duyarlı ağır atom RMSD'si ile açgözlü kümelenir (eşik 1,0 Å); en çok 9 poz.
Kristal koordinatı hiçbir aşamada kullanılmaz; simetri eşlemeleri sorgu molekülünün kendi otomorfizmleridir.
Yalnız kodlu hatalar (errors.KiteError) vaka sonucuna yazılır; diğer istisnalar düşer.
# SOURCE_GAP (PLAN2 sapma 8): aday sayısı, cila ve kümeleme eşiği GOLD/Jones metninde bu biçimde yok.
# SOURCE_GAP (kullanıcı kararı 04.10.2026): otomorfizm sayısı sınırı aşılırsa kümeleme yalnız özdeşlik eşlemesiyle
#   yapılır ve `symmetry_fallback` işaretlenir (evalkit RMSD'si böyle bir vakada zaten hesaplanamaz).
"""
import os
import time
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from . import SOURCE_DIGEST, __version__, evalkit, torsion
from .chromosome import byte_to_delta, rt_to_params
from .errors import KiteError
from .fastexact import ExactFastScorer
from .fastscore import GridScorer
from .ga_core import GAConfig, GAProblem, run_ga
from .ligand import Ligand
from .fastlocal import refine_pose_exact, refine_pose_fast
from .receptor import Receptor
from .scoreconfig import ScoreConfig
from .typing import ligand_types

CLUSTER_RMSD = 1.0
MAX_POSES = 9
MAX_SYM = 4097
GRID_CACHE = evalkit.CACHE / "grids"
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


class DockProblem:
    def __init__(self, case, lig, rec, ga):
        self.case, self.lig, self.rec, self.ga = case, lig, rec, ga
        self.exact = ga.scorer.ref
        self.formal_charged = bool(ligand_types(lig.mol)["formal_charged"])
        self._exact_fast = None

    @property
    def exact_fast(self):
        """Görev 4b: kesin skorun Numba karşılığı (ExactFastScorer; self.exact ile aynı ağırlık ve torsiyon kaynağı).
        İlk kullanımda kurulur: yalnız polish="exact" yolu öder, motor A ödemez."""
        if self._exact_fast is None:
            self._exact_fast = ExactFastScorer(self.rec, self.lig, self.case["box"], weights=self.exact.w,
                                               torsion=self.exact.torsion_source)
        return self._exact_fast

    @classmethod
    def from_case(cls, case, cache_dir=GRID_CACHE, allow_val=False, torsion="mmff"):
        evalkit.refuse_locked(case["id"], allow_val)
        lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
        rec = Receptor.from_pdbqt(case["receptor"])
        scorer = GridScorer(rec, lig, case["box"], cache_dir=cache_dir, torsion=torsion)
        return cls(case, lig, rec, GAProblem.build(lig, rec, case["box"], cache_dir=cache_dir, scorer=scorer))


def warm_grid(case, cache_dir=GRID_CACHE):
    """Izgarayı kurup önbelleğe yazar (ya da önbellekten okur); önbellekten okunduysa True."""
    evalkit.refuse_locked(case["id"])
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    rec = Receptor.from_pdbqt(case["receptor"])
    return bool(GridScorer(rec, lig, case["box"], cache_dir=cache_dir).from_cache)


# ---------------- aday seçimi, cila, kesin skor ----------------
def select_candidates(res, n_keep, niche_rmsd):
    """Izgara skoruna göre sıralı popülasyondan nişleri farklı (niş RMSD >= eşik) en iyi n_keep birey."""
    order = np.argsort(res.grid_scores, kind="mergesort")
    keep = []
    thr = niche_rmsd * niche_rmsd * res.niche.shape[1]
    for i in order:
        if not np.isfinite(res.grid_scores[i]):
            continue
        if all(np.sum((res.niche[i] - res.niche[j]) ** 2) >= thr for j in keep):
            keep.append(int(i))
            if len(keep) == n_keep:
                break
    return keep


def finish_candidate(problem, rotvec, trans, tors, polish_evals, polish="grid"):
    """Adayı cilalar ve skorlar. polish="grid" (motor A): Numba Nelder-Mead ızgara skorunda, sonra kesin skor.
    polish="exact" (Görev 4, 4b): aynı Nelder-Mead (adımlar, tolerans, yeniden başlatma) kesin skorda, Numba
    ExactFastScorer üzerinde (fastlocal.refine_pose_exact); bütçe polish_evals. Bu yolda "exact" ExactFastScorer
    değeridir (ReferenceScorer ile 1e-8 içinde; testli). Dönüş anahtarları iki yolda aynıdır; "grid" son pozun ızgara
    skorudur. Sonlu olmayan sonuçta aday düşmez (kesin skoru sonlu değilse kümeleme onu dışarıda bırakır, dock
    n_nonfinite sayar)."""
    if polish == "exact":
        fast = problem.exact_fast
        p = refine_pose_exact(problem.ga.builder, fast, rotvec, trans, tors, max_evals=int(polish_evals))
        return dict(xyz=p["xyz"], rotvec=p["rotvec"], trans=p["trans"], tors=p["tors"],
                    grid=float(problem.ga.scorer.score(p["xyz"])), exact=float(fast.score(p["xyz"])),
                    polish_evals=int(p["n_evals"]), hit_budget=bool(p["hit_budget"]))
    if polish != "grid":
        raise ValueError(f"polish {polish!r}: beklenen 'grid' ya da 'exact'")
    p = refine_pose_fast(problem.ga.builder, problem.ga.scorer, rotvec, trans, tors, max_evals=int(polish_evals))
    return dict(xyz=p["xyz"], rotvec=p["rotvec"], trans=p["trans"], tors=p["tors"], grid=float(p["score"]),
                exact=float(problem.exact.score(p["xyz"])), polish_evals=int(p["n_evals"]),
                hit_budget=bool(p["hit_budget"]))


def _run_one(problem, seed_seq, cfg, polish_evals, run, polish="grid"):
    t0 = time.perf_counter()
    try:
        res = run_ga(problem.ga, seed_seq, cfg)
    except KiteError as e:
        return dict(run=run, cands=[], error=dict(code=e.code, msg=str(e)), stats={}, ga_s=0.0, polish_s=0.0)
    t1 = time.perf_counter()
    spec, center = problem.ga.spec, problem.ga.builder.arrays["center"]
    cands = []
    for i in select_candidates(res, cfg.n_keep, cfg.niche_rmsd):
        rotvec, trans = rt_to_params(res.rts[i], center)
        c = finish_candidate(problem, rotvec, trans, byte_to_delta(res.chroms[i, :spec.n_tors]), polish_evals,
                             polish)
        c.update(run=run, ga_grid=float(res.grid_scores[i]))
        cands.append(c)
    stats = dict(n_evals=res.n_evals, n_invalid=res.n_invalid, n_dup=res.n_dup, n_migr_dup=res.n_migr_dup,
                 n_init_invalid=res.n_init_invalid, best_violations=res.best_violations, init_best=res.init_best,
                 ops_by_kind=[int(v) for v in res.ops_by_kind], ga_best=float(res.grid_scores.min()))
    return dict(run=run, cands=cands, error=None, stats=stats, ga_s=t1 - t0, polish_s=time.perf_counter() - t1)


_W = {}


def _init_worker(case, cache_dir, cfg, polish_evals, torsion="mmff", polish="grid"):
    _W["args"] = (DockProblem.from_case(case, cache_dir, torsion=torsion), cfg, polish_evals)
    _W["polish"] = polish


def _task(run, seed_seq):
    problem, cfg, polish_evals = _W["args"]
    return _run_one(problem, seed_seq, cfg, polish_evals, run, _W.get("polish", "grid"))


@contextmanager
def _single_thread_env():
    """Havuz süreçleri ortamı başlarken devralır: BLAS ve Numba tek iş parçacığı (4 işçi = Vina --cpu 4)."""
    old = {k: os.environ.get(k) for k in THREAD_ENV}
    os.environ.update({k: "1" for k in THREAD_ENV})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------- simetri ve kümeleme ----------------
def symmetry_maps(lig):
    """(M, H): sorgu molekülünün ağır atom otomorfizmleri (lig.heavy sırasında indeksler); ilk satır özdeşlik.
    RemoveAllHs: izotoplu ve çift bağ stereosu tanımlayan H'ler de çıkar (inceleme 04.10.2026)."""
    hmol = Chem.RemoveAllHs(lig.mol)
    if hmol.GetNumAtoms() != len(lig.heavy) or any(
            hmol.GetAtomWithIdx(i).GetAtomicNum() != lig.mol.GetAtomWithIdx(int(h)).GetAtomicNum()
            for i, h in enumerate(lig.heavy)):
        raise ValueError("H çıkarılmış molekül ağır atom sırası ligandla uyuşmuyor")
    matches = hmol.GetSubstructMatches(hmol, uniquify=False, useChirality=True, maxMatches=MAX_SYM)
    if not 0 < len(matches) < MAX_SYM:
        raise KiteError("E_SYMMETRY", f"otomorfizm sayısı sınırı ({MAX_SYM - 1}) aşıldı ya da eşleme yok")
    sig = [evalkit.atom_signature(a) for a in hmol.GetAtoms()]
    matches = [m for m in matches if all(sig[q] == sig[m[q]] for q in range(len(m)))]
    return np.array(sorted(matches), dtype=np.int64)


def sym_rmsd(a, b, maps):
    """min_m sqrt(mean_q |a[q] - b[m[q]]|^2); a, b ağır atom koordinatları (H, 3)."""
    return float(np.sqrt(np.min(np.mean(np.sum((a[None] - b[maps]) ** 2, axis=2), axis=1))))


def cluster_poses(cands, heavy, maps, cutoff=CLUSTER_RMSD, max_poses=MAX_POSES):
    """Kesin skora göre artan (eşitlikte koşu, sonra giriş sırası) açgözlü kümeleme; kesin skoru sonlu olmayan aday
    sıralanamaz ve dışarıda kalır. Dönüş: seçilen adayların kopyaları, rank alanıyla (1'den)."""
    order = sorted((i for i in range(len(cands)) if np.isfinite(cands[i]["exact"])),
                   key=lambda i: (cands[i]["exact"], cands[i]["run"], i))
    kept, hx = [], []
    for i in order:
        h = np.asarray(cands[i]["xyz"])[heavy]
        if all(sym_rmsd(k, h, maps) >= cutoff for k in hx):
            kept.append(i)
            hx.append(h)
            if len(kept) == max_poses:
                break
    return [dict(cands[i], rank=r + 1) for r, i in enumerate(kept)]


# ---------------- ana işlev ----------------
def _failed(base, e, t0):
    return dict(base, poses=[], errors=[dict(code=e.code, msg=str(e))], formal_charged=None, symmetry_fallback=None,
                n_evals=0, n_polish_evals=0, n_candidates=0, n_hit_budget=0, n_nonfinite=0, runs=[],
                timing=dict(wall_s=time.perf_counter() - t0))


def _check_score_cfg(score_cfg, polish_evals):
    """Görev 2: score_cfg None ise motor A. polish_evals argümanı score_cfg.polish_evals ile çelişirse ValueError.
    Torsiyon kaynağı mmff, tripos (Görev 3) ve etkdg (Görev 3b), cila türü grid ve exact (Görev 4) uygulanmıştır; diğer
    motor A dışı değerler kabul edilir ama henüz uygulanmaz: onları getirecek görevin adıyla NotImplementedError (sessiz
    no-op yok; Görev 9 bu denetimi kaldırır). Dönüş: torsiyon kaynağı."""
    if score_cfg is None:
        return "mmff"
    if not isinstance(score_cfg, ScoreConfig):
        raise TypeError(f"score_cfg ScoreConfig ya da None olmalı: {type(score_cfg).__name__}")
    if int(score_cfg.polish_evals) != int(polish_evals):
        raise ValueError(f"polish_evals argümanı ({polish_evals}) score_cfg.polish_evals ({score_cfg.polish_evals}) "
                         "ile çelişiyor")
    torsion.check_source(score_cfg.torsion)
    if score_cfg.rank_weights is not None or score_cfg.extra_terms:
        raise NotImplementedError("rank_weights ve extra_terms henüz uygulanmadı (Görev 9 son sıralamasıyla gelecek)")
    return score_cfg.torsion


def dock(case, seed, n_runs=20, *, polish_evals, workers=4, cfg=GAConfig(), cache_dir=GRID_CACHE, score_cfg=None,
         return_candidates=False):
    """return_candidates=True (Plan 4, küme popülasyonu sınaması): sonuca bütün adaylar (koşu, kesin skor, xyz) da
    eklenir; pozlar ve diğer alanlar değişmez."""
    evalkit.refuse_locked(case["id"])
    tors_source = _check_score_cfg(score_cfg, polish_evals)
    polish = "grid" if score_cfg is None else score_cfg.polish
    t0 = time.perf_counter()
    base = dict(case=case["id"], seed=int(seed), n_runs=int(n_runs), polish_evals=int(polish_evals),
                workers=int(workers), cfg=asdict(cfg), kite_version=__version__, source_digest=SOURCE_DIGEST)
    try:
        # ana süreçte ızgara kurulur ve önbelleğe yazılır
        problem = DockProblem.from_case(case, cache_dir, torsion=tors_source)
    except KiteError as e:
        return _failed(base, e, t0)
    try:                                                        # koşulardan önce: hata GA işini boşa harcamasın
        maps, sym_fallback = symmetry_maps(problem.lig), False
    except KiteError as e:
        if e.code != "E_SYMMETRY":
            raise
        maps, sym_fallback = np.arange(len(problem.lig.heavy), dtype=np.int64)[None], True
    t_setup = time.perf_counter() - t0
    seeds = np.random.SeedSequence(int(seed)).spawn(int(n_runs))
    if workers <= 1:
        outs = [_run_one(problem, s, cfg, polish_evals, r, polish) for r, s in enumerate(seeds)]
    else:
        with _single_thread_env(), ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"),
                                                       initializer=_init_worker,
                                                       initargs=(case, cache_dir, cfg, polish_evals,
                                                                 tors_source, polish)) as ex:
            outs = list(ex.map(_task, range(int(n_runs)), seeds))
    t_runs = time.perf_counter()
    cands = [c for o in outs for c in o["cands"]]
    poses = cluster_poses(cands, problem.lig.heavy, maps)
    t_end = time.perf_counter()
    errors = [dict(o["error"], run=o["run"]) for o in outs if o["error"]]
    runs = [dict(run=o["run"], ga_s=o["ga_s"], polish_s=o["polish_s"], n_cands=len(o["cands"]), **o["stats"])
            for o in outs]
    n_polish = sum(c["polish_evals"] for c in cands)
    extra = dict(candidates=[dict(run=int(c["run"]), exact=float(c["exact"]), xyz=np.asarray(c["xyz"]))
                             for c in cands]) if return_candidates else {}
    return dict(base, **extra, poses=poses, errors=errors, formal_charged=problem.formal_charged,
                symmetry_fallback=sym_fallback,
                n_evals=int(sum(o["stats"].get("n_evals", 0) for o in outs) + n_polish), n_polish_evals=int(n_polish),
                n_candidates=len(cands), n_hit_budget=int(sum(c["hit_budget"] for c in cands)),
                n_nonfinite=int(sum(not np.isfinite(c["exact"]) for c in cands)), runs=runs,
                timing=dict(wall_s=t_end - t0, setup_s=t_setup, runs_wall_s=t_runs - t0 - t_setup,
                            cluster_s=t_end - t_runs, grid_from_cache=bool(problem.ga.scorer.from_cache)))


# ---------------- cila bütçesi kalibrasyonu (Görev 6) ----------------
def _calib_one(problem, seed_seq, cfg, budgets, run):
    """Aynı GA koşusunun aynı adayları her bütçeyle ayrı ayrı cilalanır (dock ile aynı aday seçimi; kesin skor yok).
    GA sonucu bütçeden bağımsız olduğu için bu, her bütçe için ayrı dock koşusuyla aynı bütçeye takılma sayısını verir."""
    t0 = time.perf_counter()
    try:
        res = run_ga(problem.ga, seed_seq, cfg)
    except KiteError as e:
        return dict(run=run, n=0, hits={}, evals={}, error=dict(code=e.code, msg=str(e)), ga_s=0.0, polish_s=0.0)
    t1 = time.perf_counter()
    spec, center = problem.ga.spec, problem.ga.builder.arrays["center"]
    hits = {int(b): 0 for b in budgets}
    evals = {int(b): 0 for b in budgets}
    keep = select_candidates(res, cfg.n_keep, cfg.niche_rmsd)
    for i in keep:
        rotvec, trans = rt_to_params(res.rts[i], center)
        tors = byte_to_delta(res.chroms[i, :spec.n_tors])
        for b in budgets:
            p = refine_pose_fast(problem.ga.builder, problem.ga.scorer, rotvec, trans, tors, max_evals=int(b))
            hits[int(b)] += int(p["hit_budget"])
            evals[int(b)] += int(p["n_evals"])
    return dict(run=run, n=len(keep), hits=hits, evals=evals, error=None, ga_s=t1 - t0,
                polish_s=time.perf_counter() - t1)


def _calib_task(run, seed_seq, budgets):
    problem, cfg, _ = _W["args"]
    return _calib_one(problem, seed_seq, cfg, budgets, run)


def calibrate_case(case, seed, n_runs, budgets, workers=4, cfg=GAConfig(), cache_dir=GRID_CACHE):
    """Bir vakada her cila bütçesi için bütçeye takılan aday sayısı (RMSD yok)."""
    evalkit.refuse_locked(case["id"])
    t0 = time.perf_counter()
    budgets = tuple(int(b) for b in budgets)
    base = dict(case=case["id"], seed=int(seed), n_runs=int(n_runs), budgets=list(budgets), cfg=asdict(cfg),
                source_digest=SOURCE_DIGEST)
    try:
        problem = DockProblem.from_case(case, cache_dir)
    except KiteError as e:
        return dict(base, n_candidates=0, hits={}, polish_evals={}, errors=[dict(code=e.code, msg=str(e))],
                    wall_s=time.perf_counter() - t0)
    seeds = np.random.SeedSequence(int(seed)).spawn(int(n_runs))
    if workers <= 1:
        outs = [_calib_one(problem, s, cfg, budgets, r) for r, s in enumerate(seeds)]
    else:
        with _single_thread_env(), ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"),
                                                       initializer=_init_worker,
                                                       initargs=(case, cache_dir, cfg, 0)) as ex:
            outs = list(ex.map(_calib_task, range(int(n_runs)), seeds, [budgets] * int(n_runs)))
    return dict(base, n_candidates=int(sum(o["n"] for o in outs)),
                hits={str(b): int(sum(o["hits"].get(b, 0) for o in outs)) for b in budgets},
                polish_evals={str(b): int(sum(o["evals"].get(b, 0) for o in outs)) for b in budgets},
                errors=[dict(o["error"], run=o["run"]) for o in outs if o["error"]],
                ga_s=float(sum(o["ga_s"] for o in outs)), polish_s=float(sum(o["polish_s"] for o in outs)),
                wall_s=time.perf_counter() - t0)


# ---------------- çıktı ----------------
def _jsonable(v):
    """JSON'a uygun Python türleri; sonlu olmayan sayı None olur (run.json'da Infinity/NaN yazılmaz)."""
    if isinstance(v, float) or isinstance(v, np.floating):
        v = float(v)
        return v if np.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


POSE_JSON_KEYS = ("rank", "run", "exact", "grid", "ga_grid", "polish_evals", "hit_budget")


def write_outputs(result, lig, query_pdbqt_text, outdir):
    """poses.pdbqt (query.pdbqt atom sırası, en çok 9 model), poses.sdf, run.json. Var olan çıktının üzerine yazmaz."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name in ("poses.pdbqt", "poses.sdf", "run.json"):
        if (outdir / name).exists():
            raise FileExistsError(f"{outdir / name} var; yeni koşu yeni klasöre yazılır")
    blocks = []
    for p in result["poses"]:
        blocks.append(f"MODEL {p['rank']}\nREMARK KITE RESULT: {p['exact']:.4f} {p['grid']:.4f} run {p['run']}\n"
                      + lig.to_pdbqt(p["xyz"], query_pdbqt_text) + "ENDMDL\n")
    (outdir / "poses.pdbqt").write_text("".join(blocks), encoding="utf-8")
    w = Chem.SDWriter(str(outdir / "poses.sdf"))
    for p in result["poses"]:
        m = Chem.Mol(lig.mol)
        conf = m.GetConformer()
        for i, x in enumerate(np.asarray(p["xyz"], dtype=np.float64)):
            conf.SetAtomPosition(i, Point3D(*x))
        m.SetProp("_Name", f"{result['case']}_rank{p['rank']}")
        for k, v in (("KITE_RANK", str(p["rank"])), ("KITE_EXACT", f"{p['exact']:.6f}"),
                     ("KITE_GRID", f"{p['grid']:.6f}"), ("KITE_RUN", str(p["run"]))):
            m.SetProp(k, v)
        w.write(m)
    w.close()
    run = {k: v for k, v in result.items() if k != "poses"}
    run["poses"] = [{k: p[k] for k in POSE_JSON_KEYS} for p in result["poses"]]
    (outdir / "run.json").write_text(json.dumps(_jsonable(run), indent=1, sort_keys=True, allow_nan=False),
                                     encoding="utf-8")
