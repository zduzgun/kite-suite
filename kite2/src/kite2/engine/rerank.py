"""ChemPLP ile yeniden sıralama (Plan 3B, `EngineConfig.rescore="chemplp_flip"`; çevrimdışı seçenek F2c).

Süzgeçten geçen her örnek için: örneğin kendisi ve ağır atom merkezinden geçen üç ana eksen etrafında 180 derece
çevrilmiş hali kesin ChemPLP puanında cilalanır (`kite2.score`); süzgeçten geçen adaylar havuzu oluşturur. Seçim
havuzdaki en iyi (en küçük) ChemPLP puanıdır; seçilen poza motorun çakışma gidericisi uygulanır (süzgeci bozarsa
seçilen poz olduğu gibi kalır). Havuz boşsa güven sırasının ilk örneği seçilir (aynı son adımla). Bu akış
`tools/rescore_offline.py` F2c seçimiyle aynıdır (test: `tests/engine/test_rerank.py`).

Çıktı sırası: her örnek için kendi en iyi adayı, ChemPLP puanına göre; seçilen ilk sırada.
Plan 4 (`rescore="learned"`): `choose` verilirse boş olmayan havuzda seçimi o yapar (`kite2.engine.ranker`); havuz,
son adım, geri dönüş ve çıktı sırası aynıdır.
"""
import multiprocessing
import os
import time

import numpy as np

E_RESCORE_INPUT = "E_RESCORE_INPUT"
ENV_WORKERS = "KITE2_RESCORE_WORKERS"  # cila işlem sayısı; 1 ya da 0: seri
MAX_WORKERS = 12
POOL_TIMEOUT_S = 300.0
_JOB = {}  # fork ile çocuk süreçlere geçen iş (puanlayıcı ve başlangıç pozları)


def _polish_job(i):
    return _JOB["scorer"].polish(_JOB["starts"][i])


def worker_count(n_jobs: int, workers: int | None = None) -> int:
    """İşlem sayısı: açık değer, yoksa ortam değişkeni, yoksa min(MAX_WORKERS, çekirdek sayısı); iş sayısını aşmaz."""
    if workers is None:
        env = os.environ.get(ENV_WORKERS, "")
        workers = int(env) if env.strip() else min(MAX_WORKERS, os.cpu_count() or 1)
    return max(1, min(int(workers), n_jobs))


def polish_all(scorer, starts: list, workers: int | None = None) -> tuple[list, int]:
    """Her başlangıç pozunu `scorer.polish` ile cilala; sonuçlar girdi sırasında, (sonuçlar, kullanılan işlem sayısı).

    Adaylar birbirinden bağımsız ve cila belirlenimci olduğu için sonuç seri çalışmayla bayt düzeyinde aynıdır.
    İlk aday ana süreçte cilalanır (Numba önbelleği yüklenir), kalanlar `fork` ile çocuk süreçlerde; çocuklar CUDA'ya
    ya da PyTorch'a dokunmaz. Havuz hata verirse ya da zaman aşımına uğrarsa kalanlar seri cilalanır (sessiz değil:
    dönen işlem sayısı 1 olur)."""
    n = len(starts)
    w = worker_count(n, workers)
    if w <= 1 or n < 4:
        return [scorer.polish(x) for x in starts], 1
    first = scorer.polish(starts[0])
    _JOB.update(scorer=scorer, starts=starts)
    try:
        with multiprocessing.get_context("fork").Pool(w) as pool:
            rest = pool.map_async(_polish_job, range(1, n), chunksize=1).get(timeout=POOL_TIMEOUT_S)
        return [first] + rest, w
    except Exception:  # noqa: BLE001  havuz kurulamadı ya da zaman aşımı: seri yedek
        return [first] + [scorer.polish(x) for x in starts[1:]], 1
    finally:
        _JOB.clear()


def _with_xyz(mol, heavy_xyz):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, p in enumerate(np.asarray(heavy_xyz, dtype=np.float64)):
        conf.SetAtomPosition(i, Point3D(*p))
    return m


def chemplp_flip(query_mol, inputs, poses: list, rec_atoms, keep_pool: list | None = None,
                 choose=None) -> tuple[list, dict]:
    """`poses`: [(örnek, mol)] güven sırasıyla (ilk en iyi). Dönüş: ([(örnek, mol, props)] seçilen ilk, bilgi).
    `keep_pool` liste verilirse süzgeçten geçen bütün adaylar oluşma sırasıyla eklenir (Plan 4 Görev 3 öznitelik
    kaydı; seçim değişmez). `choose(havuz) -> (sıra, bilgi)` verilirse boş olmayan havuzda seçimi o yapar."""
    from kite2.engine import filters, refine
    from kite2.engine.driver import EngineError
    from kite2.score.rescore import CasePaths, CaseScorer, flip_candidates

    t0 = time.perf_counter()
    if inputs.receptor_pdbqt is None:
        raise EngineError(f"{E_RESCORE_INPUT}: receptor.pdbqt yok (kutu dosyasının klasöründe aranır)")
    try:
        scorer = CaseScorer(CasePaths(inputs.receptor_pdbqt, inputs.query_sdf, inputs.query_pdbqt, inputs.box_json))
    except (ValueError, OSError) as e:
        raise EngineError(f"{E_RESCORE_INPUT}: {e}") from e
    elem = [scorer.lig.mol.GetAtomWithIdx(int(i)).GetSymbol() for i in scorer.lig.heavy]
    if [a.GetSymbol() for a in query_mol.GetAtoms()] != elem:
        raise EngineError(f"{E_RESCORE_INPUT}: hazırlık dosyasının ağır atom sırası sorguyla uyuşmuyor")
    t_setup = time.perf_counter() - t0

    jobs = []  # (güven sırası, örnek, mol, aday türü, başlangıç pozu); sıra seri akıştakiyle aynı
    for conf_rank, (s, mol) in enumerate(poses, start=1):
        xyz = mol.GetConformer().GetPositions()
        for kind, start in [("polish", xyz)] + [(f"flip{i}", f) for i, f in enumerate(flip_candidates(xyz))]:
            jobs.append((conf_rank, s, mol, kind, start))
    polished, n_workers = polish_all(scorer, [j[4] for j in jobs])

    pool, per_sample = [], []
    entry = None
    for (conf_rank, s, mol, kind, _start), p in zip(jobs, polished):
        if entry is None or entry["conf_rank"] != conf_rank:
            entry = {"sample": int(s), "conf_rank": conf_rank, "candidates": []}
            per_sample.append(entry)
        pm = filters.repair_pseudo_stereo(query_mol, _with_xyz(mol, p["heavy_xyz"]))
        ok, reason = filters.check(query_mol, pm)
        entry["candidates"].append({"kind": kind, "chemplp": round(p["score"], 6), "filter": reason,
                                    "fit_rmsd": round(p["fit_rmsd"], 4), "hit_budget": p["hit_budget"]})
        if ok:
            pool.append(dict(sample=int(s), conf_rank=conf_rank, kind=kind, score=p["score"], mol=pm,
                             terms=p["terms"], fit_rmsd=p["fit_rmsd"], n_evals=p["n_evals"],
                             hit_budget=p["hit_budget"]))
    if keep_pool is not None:
        keep_pool.extend(pool)

    chooser = None
    if pool and choose is not None:
        i, chooser = choose(pool)
        best = pool[i]
    elif pool:
        best = min(pool, key=lambda c: c["score"])
    else:  # havuz boş: güven sırasının ilk örneği
        s, mol = poses[0]
        best = dict(sample=int(s), conf_rank=1, kind="orig", score=float("nan"), mol=mol)
    rmol, rinfo = refine.refine_clash(best["mol"], rec_atoms)
    rmol = filters.repair_pseudo_stereo(query_mol, rmol)
    r_ok, r_reason = filters.check(query_mol, rmol)
    if not r_ok:
        rinfo["reverted"] = r_reason
        rmol = best["mol"]

    by_sample = {}
    for c in sorted(pool, key=lambda c: c["score"]):
        by_sample.setdefault(c["sample"], c)
    ranked = [(best["sample"], rmol, {"KITE2_KIND": best["kind"] + "+clash", "KITE2_CHEMPLP": best["score"]})]
    ranked += [(c["sample"], c["mol"], {"KITE2_KIND": c["kind"], "KITE2_CHEMPLP": c["score"]})
               for s, c in sorted(by_sample.items(), key=lambda kv: kv[1]["score"]) if s != best["sample"]]
    info = {"method": "chemplp_flip" if choose is None else "learned",
            "chosen": {"sample": best["sample"], "kind": best["kind"], "conf_rank": best["conf_rank"],
                       "chemplp": best["score"]},
            "refine": rinfo, "pool_size": len(pool), "per_sample": per_sample,
            "setup_s": round(t_setup, 4), "polish_workers": n_workers,
            "total_s": round(time.perf_counter() - t0, 4)}
    if chooser is not None:
        info["ranker"] = chooser
    return ranked, info
