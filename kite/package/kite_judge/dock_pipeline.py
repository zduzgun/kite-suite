"""kite-judge dock akışı (kite ortamında, çalışma alanında koşar; Plan 6 Görev 6, DESIGN_D 2).

Kapı T akışı (`kite_judge_test.case_job` ile aynı havuz ve öznitelik): KITE motor A (K3 dondurması) ilk 9 poz, Vina 1.2.7
R05 ayarı ilk 5 poz, 34 öznitelik (`kite_judge_feat._row_features`), dondurulmuş H2 ve H1 modelleri. 1.1 (Plan 7, DESIGN_E 2.1):
`threads` ayrıca Vina docking `--cpu` değeri ve öznitelik Vina çağrılarının paralel ön hesabıdır (`fast.py`; sonuç bayt düzeyinde
aynı, A1 kapısı). 1.0'dan kalan not: `threads`
yalnız KITE'nin koşularını paralel çalıştırır (koşu tohumları ve sırası sabit; sonuç değişmez, test_threads_identical).
Referans yoksa `evalkit.Context` için `query.sdf` yer tutucudur; RMSD hiçbir çıktıya yazılmaz."""
import argparse
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from .errors import PackageError


def rank(scores):
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def arm_order(arm, h2, h1):
    return rank(h2 if arm == "h2" else h1)


def load_prepared(prepared):
    prepared = Path(prepared).resolve()
    pj = prepared / "prep.json"
    prep = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
    if not str(prep.get("status", "")).startswith("prepared_"):
        raise PackageError("E_NOT_PREPARED", f"{prepared}: durum {prep.get('status')!r} ({prep.get('reason', 'prep.json yok')})")
    box = json.loads((prepared / "box.json").read_text(encoding="utf-8"))
    ref = prepared / "reference_ligand.sdf"
    has = ref.exists()
    return dict(id="query", dir=prepared, query_sdf=prepared / "query.sdf", query_pdbqt=prepared / "query.pdbqt",
                receptor=prepared / "receptor.pdbqt", reference=ref if has else prepared / "query.sdf", has_reference=has,
                box={"center_A": [float(v) for v in box["center_A"]], "size_A": [float(v) for v in box["size_A"]]})


def kite_run(case, run_dir, seed, mcfg, cache_dir, threads, engine="numba"):
    """kite_judge_pool.kite_poses ile aynı; tek fark workers=threads. (poses.pdbqt metni, run.json).
    Plan 8 Görev 6: engine="rust" ise koşular kite_core ile (rust_engine.dock_rust); Rust paniği RuntimeError olur
    (vaka hatası, çıkış 3), sessiz numba dönüşü yoktur."""
    from kitedock.dock import dock, write_outputs
    from kitedock.ga_core import GAConfig
    from kitedock.ligand import Ligand
    d = Path(run_dir)
    if engine == "rust":
        from .rust_engine import dock_rust
        try:
            res = dock_rust(case, int(seed), mcfg["n_runs"], polish_evals=mcfg["polish_evals"], threads=int(threads),
                            cfg=GAConfig(**mcfg["cfg"]), cache_dir=Path(cache_dir))
        except BaseException as e:  # noqa: BLE001  PyO3 PanicException BaseException'dan türer
            if type(e).__name__ == "PanicException":
                raise RuntimeError(f"kite_core panik: {e}") from None
            raise
    elif engine == "numba":
        res = dock(case, int(seed), mcfg["n_runs"], polish_evals=mcfg["polish_evals"], workers=int(threads),
                   cfg=GAConfig(**mcfg["cfg"]), cache_dir=Path(cache_dir))
    else:
        raise ValueError(f"bilinmeyen motor: {engine!r}")
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    write_outputs(res, lig, Path(case["query_pdbqt"]).read_text(encoding="utf-8"), d)
    return (d / "poses.pdbqt").read_text(encoding="utf-8"), json.loads((d / "run.json").read_text(encoding="utf-8"))


def build_entries(cs, kite_text, kite_run_json, vina_text):
    """kite_judge_test.case_job ile aynı giriş kuruluşu: önce KITE ilk N_KITE, sonra Vina ilk N_VINA."""
    import kite_judge_common as C
    import kite_judge_feat as F
    import kite_k0
    from kitedock import evalkit
    entries = []
    if kite_text and kite_text.strip():
        kex = [p["exact"] for p in kite_run_json["poses"]]
        krms = [q["rmsd_A"] for q in evalkit.poses_rmsd(kite_text, cs.ctx)]
        for k, blk in enumerate(evalkit.pdbqt_models(kite_text)[:C.N_KITE]):
            entries.append(dict(src="kite", rank=k + 1, rmsd=float(krms[k]), score=float(kex[k]), blk=blk, xyz=F._heavy(cs.ctx, blk)))
    if vina_text and vina_text.strip():
        vrms = [q["rmsd_A"] for q in evalkit.poses_rmsd(vina_text, cs.ctx)]
        for k, blk in enumerate(evalkit.pdbqt_models(vina_text)[:C.N_VINA]):
            entries.append(dict(src="vina", rank=k + 1, rmsd=float(vrms[k]), score=kite_k0.vina_total(blk), blk=blk, xyz=F._heavy(cs.ctx, blk)))
    return entries


def pose_mol(cs, blk):
    """Tam (H dahil) molekül, kite_lib.model_params ile; uydurma başarısızsa yalnız ağır atomlar. (mol, not)."""
    import kite_judge_feat as F
    import kite_lib
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    try:
        _, _, _, xyz, fit, hdev = kite_lib.model_params(cs.lig, cs.ctx, blk)
        if fit > kite_lib.FIT_MAX_A or hdev > kite_lib.H_BOND_TOL:
            raise ValueError("uydurma")
        m = Chem.Mol(cs.lig.mol)
        conf = m.GetConformer()
        for i, x in enumerate(np.asarray(xyz, dtype=np.float64)):
            conf.SetAtomPosition(i, Point3D(*map(float, x)))
        return m, None
    except Exception:  # noqa: BLE001
        m = Chem.Mol(cs.ctx.mol)
        conf = m.GetConformer()
        for i, x in zip(cs.ctx.heavy, F._heavy(cs.ctx, blk)):
            conf.SetAtomPosition(int(i), Point3D(*map(float, x)))
        return Chem.RemoveHs(m), "heavy_atoms_only"


def write_ranked_sdf(path, mols, recs):
    from rdkit import Chem
    w = Chem.SDWriter(str(path))
    for m, r in zip(mols, recs):
        m = Chem.Mol(m)
        m.SetProp("_Name", f"kite_judge_rank{r['rank']}")
        props = dict(KITE_JUDGE_RANK=str(r["rank"]), KITE_JUDGE_SOURCE=r["src"], KITE_JUDGE_ENGINE_RANK=str(r["engine_rank"]),
                     KITE_JUDGE_H2=repr(float(r["h2"])), KITE_JUDGE_H1_PROB=repr(float(r["h1_prob"])),
                     KITE_JUDGE_CHEMPLP=repr(float(r["chemplp"])), KITE_JUDGE_VINA=repr(float(r["vina"])))
        if r.get("rmsd_ref") is not None:
            props["KITE_JUDGE_RMSD_REF"] = repr(float(r["rmsd_ref"]))
        if r.get("note"):
            props["KITE_JUDGE_NOTE"] = r["note"]
        for k, v in props.items():
            m.SetProp(k, v)
        w.write(m)
    w.close()


def write_features_tsv(path, poses, h2, h1):
    import kite_judge_feat as F
    lines = ["\t".join(["pool_index", "src", "engine_rank", "h2_score", "h1_prob", *F.FEATURE_NAMES, "errors"])]
    for i, p in enumerate(poses):
        lines.append("\t".join([str(i), p["src"], str(p["rank"]), repr(float(h2[i])), repr(float(h1[i])),
                                *(repr(float(v)) for v in p["features"]), ";".join(p.get("errors", []))]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _boosters():
    import kite_judge_common as C
    import kite_judge_test as T
    import lightgbm as lgb
    out = {}
    for arm in ("h1", "h2"):
        path = T.TRAIN_STUDY / f"model_{arm}.txt"
        if not path.is_file() or C.sha256_file(path) != T.MODEL_SHA[arm]:
            raise PackageError("E_ASSET", f"{path} yok ya da SHA256 DESIGN_C 11 ile uyuşmuyor")
        out[arm] = lgb.Booster(model_file=str(path))
    return out


def run_dock(prepared, out, *, seed, threads, arm, work, cache_dir, engine="numba"):
    """Çıkış kodu: 0 tam havuz; 3 bozulmuş havuz (KITE ya da Vina hatası) ya da hiç poz yok; 4 Rust motoru
    istenip kite_core yüklenemedi (E_ENGINE)."""
    import kite_judge_feat as F
    import kite_judge_pool as P
    out, work, cache_dir = Path(out), Path(work), Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    import kite_judge
    from . import fast
    result = dict(seed=int(seed), arm=arm, threads=int(threads), degraded=None, errors=[], n_kite=0, n_vina=0, poses=[],
                  engine=engine, vina_backend="binary", package_version=kite_judge.__version__, n_cache_miss=None)

    def finish(code):
        result.update(wall_s=round(time.perf_counter() - t0, 1), exit_code=code)
        (out / "dock_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return code
    if engine == "rust":
        from .rust_engine import load_core
        try:
            result["kite_core_version"] = load_core().version()
        except PackageError as e:
            result["errors"].append(str(e))
            return finish(4)
    try:
        case = load_prepared(prepared)
    except PackageError as e:
        result["errors"].append(str(e))
        return finish(3)
    result["has_reference"] = case["has_reference"]
    mcfg = P.motor_a_config()
    kt, krun = "", {"poses": []}
    t1 = time.perf_counter()
    try:
        kt, krun = kite_run(case, work / "kite", seed, mcfg, cache_dir / "grids", min(int(threads), int(mcfg["n_runs"])), engine)
        result["errors"] += [f"kite koşu {e.get('run')}: {e.get('code')}" for e in krun.get("errors", [])]
    except Exception as e:  # noqa: BLE001
        result["degraded"] = "kite_failed"
        result["errors"].append(f"kite: {type(e).__name__}: {e}")
    t2 = time.perf_counter()
    vt = ""
    try:
        vt = fast.vina_dock(case, work, seed, cpu=threads)
    except Exception as e:  # noqa: BLE001
        result["degraded"] = "vina_failed" if result["degraded"] is None else "kite_and_vina_failed"
        result["errors"].append(f"vina: {type(e).__name__}: {e}")
    t3 = time.perf_counter()
    try:
        cs = F.CaseScorers(case, cache_dir / "feat")
        entries = build_entries(cs, kt, krun, vt)
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"havuz: {type(e).__name__}: {e}")
        result["trace"] = traceback.format_exc()[-1500:]
        return finish(3)
    result.update(n_kite=sum(e["src"] == "kite" for e in entries), n_vina=sum(e["src"] == "vina" for e in entries))
    if not entries:
        return finish(3)
    with tempfile.TemporaryDirectory(prefix="kjd_", dir=work) as tmp:
        cache = fast.prefetch_vina(case, entries, tmp, "query", workers=threads)
        with fast.cached_vina(cache):
            poses = F._row_features(cs, entries, tmp, "query")
    result["n_cache_miss"] = cache.misses
    t4 = time.perf_counter()
    boosters = _boosters()
    X = np.asarray([p["features"] for p in poses], dtype=np.float64)
    h2 = np.asarray(boosters["h2"].predict(X), dtype=np.float64)
    h1 = np.asarray(boosters["h1"].predict(X), dtype=np.float64)
    order = arm_order(arm, h2, h1)
    i_plp, i_vina = F.FEATURE_NAMES.index("chemplp_total"), F.FEATURE_NAMES.index("vina_total")
    mols, recs = [], []
    for r, i in enumerate(order, 1):
        m, note = pose_mol(cs, entries[i]["blk"])
        mols.append(m)
        recs.append(dict(rank=r, src=entries[i]["src"], engine_rank=entries[i]["rank"], h2=h2[i], h1_prob=h1[i],
                         chemplp=poses[i]["features"][i_plp], vina=poses[i]["features"][i_vina],
                         rmsd_ref=entries[i]["rmsd"] if case["has_reference"] else None, note=note))
    write_ranked_sdf(out / "ranked_poses.sdf", mols, recs)
    write_ranked_sdf(out / "top1.sdf", mols[:1], recs[:1])
    write_features_tsv(out / "features.tsv", poses, h2, h1)
    result.update(order=[int(i) for i in order],
                  poses=[dict(src=p["src"], rank=p["rank"], features=p["features"], errors=p["errors"],
                              rmsd_ref=p["rmsd"] if case["has_reference"] else None) for p in poses],
                  timings=dict(kite_s=round(t2 - t1, 1), vina_s=round(t3 - t2, 1), feat_s=round(t4 - t3, 1)))
    return finish(0 if result["degraded"] is None else 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--arm", choices=("h2", "h1"), default="h2")
    ap.add_argument("--work", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--engine", choices=("numba", "rust"), default="numba")
    ns = ap.parse_args(argv)
    return run_dock(ns.prepared, ns.out, seed=ns.seed, threads=ns.threads, arm=ns.arm, work=ns.work, cache_dir=ns.cache_dir,
                    engine=ns.engine)


if __name__ == "__main__":
    sys.exit(main())
