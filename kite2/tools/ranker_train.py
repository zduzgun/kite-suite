"""Plan 4 Görev 4: öğrenilmiş poz sıralayıcı eğitimi (boltz_venv; scikit-learn 1.6.1).

Girdiler: TRUBA havuzunun görev klasörleri (`features.jsonl`, `trunk.npy`; `pool_run.py`), `pool_labels.py`
etiketleri (aday başına "RMSD ≤ 2 Å ve PB geçerli") ve `train_groups.py` grupları (MMseqs2 bileşenleri).

Önceden yazılmış iki seçenek (PLAN4 Görev 4, yalnız bunlar):
  L1: tablo öznitelikleri (TAB + aday türü) üzerinde HistGradientBoostingClassifier.
  L2: L1 öznitelikleri ve gövde özeti (`trunk.npy`, 2 x 384, görev başına) üzerinde MLPClassifier
      (ortanca ile eksik doldurma, standartlaştırma).
Izgaralar (GRID_L1, GRID_L2) ve sabit ayarlar koşudan önce yazıldı (27.10.2026). Seçim yalnız eğitim kümesinde:
GroupKFold(5) (bir kompleksin iki tohumu ve aynı gruptaki kompleksler aynı katta), ölçüt kat dışı tahminlerle görev
(kompleks, tohum) başına top-1 başarı: en yüksek olasılıklı adayın etiketi, eşitlikte küçük `cand`. Her seçenekte en
yüksek top-1 seçilir; eşitlikte listede önce gelen (daha basit). Seçilenler bütün eğitim kümesinde yeniden eğitilir.
L1 ile L2 arasındaki seçim Görev 5'tedir (dev dilimi); dev dilimi burada kullanılmaz.
Betimleyici (seçimde kullanılmaz): aynı görevlerde en düşük ChemPLP adayı (F2c seçimine yakın), en yüksek güven puanı,
kahin (havuzda en az bir pozitif); seçilenlerin en düşük ChemPLP'ye farkı için grup düzeyinde eşleşik bootstrap.
`rec_min_vdw_ratio` 6 Å içinde reseptör atomu yoksa sonsuzdur; sonsuz değerler eksik (NaN) sayılır.

  ranker_train.py --tasks-root WORK/<damga>_pool_tasks --labels WORK/.../labels.jsonl \
      --groups artifacts/<damga>_train_groups/groups.tsv --out artifacts/<damga>_ranker --work WORK/<damga>_ranker
Çıktı (--out): cv_report.json, features.json, model_L1.joblib, model_L2.joblib, models_sha256.txt;
(--work): oof.npz (kat dışı olasılıklar).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

KINDS = ("polish", "flip0", "flip1", "flip2")
PLP = ("clash", "hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch", "plp", "site", "tors")
TAB = (("conf_rank", "chemplp", "chemplp_rank", "chemplp_delta", "fit_rmsd", "n_evals", "hit_budget")
       + tuple(f"plp_{k}" for k in PLP)
       + ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt",
          "ptm", "protein_iptm", "complex_iplddt", "complex_pde", "complex_ipde", "lig_pae", "lig_pde",
          "ligand_plddt_min",
          "rec_min_dist", "rec_min_vdw_ratio", "pb_dist_ok", "frac_close", "frac_contact", "rec_neighbors_mean",
          "rec_neighbors_min", "centroid_box_dist", "frac_outside_box",
          "own_raw_rmsd", "cons_pool", "cons_raw", "pool_size", "n_valid"))
ID_KEYS = {"cand", "sample", "kind"}
COLUMNS = TAB + tuple(f"kind_{k}" for k in KINDS)
TRUNK_DIM = 768
N_SPLITS = 5
SEED = 0
BOOT = 2000

# Önceden yazılmış ızgaralar (27.10.2026, koşudan önce); sıra basitten karmaşığa, eşitlikte önce gelen seçilir.
L1_FIXED = dict(max_iter=300, l2_regularization=0.0, min_samples_leaf=20, early_stopping=False, random_state=SEED)
GRID_L1 = [dict(max_leaf_nodes=m, learning_rate=lr) for m in (15, 31, 63) for lr in (0.05, 0.1)]
L2_FIXED = dict(activation="relu", solver="adam", batch_size=512, learning_rate_init=1e-3, max_iter=100,
                early_stopping=True, validation_fraction=0.1, n_iter_no_change=5, random_state=SEED)
GRID_L2 = [dict(hidden_layer_sizes=h, alpha=al) for h in ((128,), (256, 64)) for al in (1e-3, 1e-4)]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_groups(path) -> dict:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines[0] != "id\tgroup":
        raise ValueError(f"beklenmeyen başlık: {lines[0]}")
    return {i: int(g) for i, g in (l.split("\t") for l in lines[1:] if l.strip())}


def read_labels(path) -> dict:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["id"], int(r["seed"]), int(r["cand"]))
            if key in out:
                raise ValueError(f"yinelenen etiket: {key}")
            out[key] = (int(r["label"]), r["kind"])
    return out


def task_matrix(feats: list[dict]) -> tuple[np.ndarray, int]:
    """Görevin aday satırları -> (aday x COLUMNS) float32; eksik anahtar NaN, sonsuz NaN. (matris, eksik sayısı)."""
    x = np.full((len(feats), len(COLUMNS)), np.nan, dtype=np.float64)
    missing = 0
    col = {c: j for j, c in enumerate(COLUMNS)}
    for i, r in enumerate(feats):
        extra = set(r) - set(TAB) - ID_KEYS
        if extra:
            raise ValueError(f"bilinmeyen öznitelik: {sorted(extra)}")
        if r["kind"] not in KINDS:
            raise ValueError(f"bilinmeyen aday türü: {r['kind']}")
        for k in TAB:
            if k in r and r[k] is not None:
                x[i, col[k]] = float(r[k])
            else:
                missing += 1
        for k in KINDS:
            x[i, col[f"kind_{k}"]] = float(r["kind"] == k)
    x[np.isinf(x)] = np.nan
    return x.astype(np.float32), missing


def load(tasks_root, labels_path, groups_path, limit_tasks=None) -> dict:
    groups, labels = read_groups(groups_path), read_labels(labels_path)
    dirs = sorted((p for p in Path(tasks_root).glob("shard*/s*/tasks/*") if (p / "features.jsonl").is_file()),
                  key=lambda p: p.name)
    if limit_tasks:
        dirs = dirs[:limit_tasks]
    xs, ys, tasks, cands, trunks, meta = [], [], [], [], [], []
    seen, missing, empty = set(), 0, 0
    for d in dirs:
        ident, seed = d.name.rsplit("_", 1)
        seed = int(seed)
        if (ident, seed) in seen:
            raise ValueError(f"yinelenen görev: {d.name}")
        seen.add((ident, seed))
        feats = [json.loads(l) for l in (d / "features.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if not feats:  # boş F2c havuzu (n_candidates 0): sıralanacak aday yok
            empty += 1
            continue
        t = len(meta)
        if [r["cand"] for r in feats] != list(range(len(feats))):
            raise ValueError(f"E_CAND_ORDER: {d}")
        x, m = task_matrix(feats)
        missing += m
        y = np.empty(len(feats), dtype=np.int8)
        for r in feats:
            key = (ident, seed, r["cand"])
            if key not in labels:
                raise ValueError(f"etiketi olmayan aday: {key}")
            lab, kind = labels[key]
            if kind != r["kind"]:
                raise ValueError(f"tür uyuşmazlığı: {key} {kind} {r['kind']}")
            y[r["cand"]] = lab
        tr = np.load(d / "trunk.npy").astype(np.float32).reshape(-1)
        if tr.shape != (TRUNK_DIM,):
            raise ValueError(f"gövde boyutu {tr.shape}: {d}")
        xs.append(x)
        ys.append(y)
        tasks.append(np.full(len(feats), t, dtype=np.int32))
        cands.append(np.arange(len(feats), dtype=np.int16))
        trunks.append(tr)
        meta.append((ident, seed, groups[ident]))
    X = np.concatenate(xs)
    return dict(X=X, y=np.concatenate(ys), task=np.concatenate(tasks), cand=np.concatenate(cands),
                T=np.stack(trunks), task_id=[m[0] for m in meta], task_seed=np.array([m[1] for m in meta]),
                task_group=np.array([m[2] for m in meta], dtype=np.int64), missing=missing,
                nan_cells=int(np.isnan(X).sum()), empty_pools=empty)


def top1(score: np.ndarray, y: np.ndarray, task: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Görev başına en yüksek puanlı adayın etiketi; eşitlikte satır sırası (küçük cand). (görev, başarı)."""
    order = np.lexsort((np.arange(len(score)), -np.asarray(score, dtype=np.float64), task))
    ts = task[order]
    first = np.r_[True, ts[1:] != ts[:-1]]
    sel = order[first]
    return task[sel], y[sel].astype(np.int64)


def oracle(y: np.ndarray, task: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.unique(task)
    hit = np.zeros(task.max() + 1, dtype=np.int64)
    np.maximum.at(hit, task, y.astype(np.int64))
    return u, hit[u]


def group_bootstrap(succ_a, succ_b, groups, n=BOOT, seed=SEED) -> dict:
    """Görev başına başarı dizileri (aynı görevler) için grup düzeyinde eşleşik bootstrap: oran farkı a - b."""
    ug, inv = np.unique(groups, return_inverse=True)
    sa = np.bincount(inv, weights=succ_a, minlength=len(ug))
    sb = np.bincount(inv, weights=succ_b, minlength=len(ug))
    cnt = np.bincount(inv, minlength=len(ug)).astype(np.float64)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        w = np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug))
        diffs[i] = (w @ sa - w @ sb) / (w @ cnt)
    return dict(diff=float((succ_a.sum() - succ_b.sum()) / len(succ_a)),
                ci95=[float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))], n_boot=n,
                n_groups=int(len(ug)))


def make_model(kind: str, params: dict):
    if kind == "L1":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**L1_FIXED, **params)
    from sklearn.impute import SimpleImputer
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MLPClassifier(**L2_FIXED, **params))


def design(kind: str, X, T, task, idx) -> np.ndarray:
    if kind == "L1":
        return X[idx]
    return np.hstack([X[idx], T[task[idx]]])


def fit_predict(kind, params, train_idx, test_idx, X, y, T, task, threads):
    from threadpoolctl import threadpool_limits
    t0 = time.perf_counter()
    # Model sınırdan önce kurulur: OpenMP/BLAS kitaplıkları içe aktarmayla yüklenir, sınır yalnız yüklüleri bağlar.
    model = make_model(kind, params)
    with threadpool_limits(limits=threads):
        model.fit(design(kind, X, T, task, train_idx), y[train_idx])
        p = model.predict_proba(design(kind, X, T, task, test_idx))[:, 1]
    est = model if kind == "L1" else model[-1]
    return p.astype(np.float32), int(getattr(est, "n_iter_", -1)), round(time.perf_counter() - t0, 1)


def run_cv(kind, grid, d, folds, jobs, threads, log) -> list[dict]:
    from joblib import Parallel, delayed
    X, y, T, task = d["X"], d["y"], d["T"], d["task"]
    work = [(g, f) for g in range(len(grid)) for f in range(N_SPLITS)]
    log(f"{kind}: {len(grid)} ayar x {N_SPLITS} kat, {jobs} iş x {threads} iş parçacığı")
    res = Parallel(n_jobs=jobs, verbose=0)(
        delayed(fit_predict)(kind, grid[g], np.nonzero(folds != f)[0], np.nonzero(folds == f)[0], X, y, T, task,
                             threads) for g, f in work)
    out = []
    for g, params in enumerate(grid):
        oof = np.full(len(y), np.nan, dtype=np.float32)
        fold_top1, n_iter, secs = [], [], []
        for (gg, f), (p, it, s) in zip(work, res):
            if gg != g:
                continue
            idx = np.nonzero(folds == f)[0]
            oof[idx] = p
            _, succ = top1(p, y[idx], task[idx])
            fold_top1.append(float(succ.mean()))
            n_iter.append(it)
            secs.append(s)
        _, succ = top1(oof, y, task)
        out.append(dict(params={k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
                        top1=float(succ.mean()), fold_top1=fold_top1, n_iter=n_iter, fit_seconds=secs, oof=oof))
        log(f"{kind} {params}: top-1 {succ.mean():.4f} katlar {[round(v, 4) for v in fold_top1]}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tasks-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs-l1", type=int, default=6)
    ap.add_argument("--threads-l1", type=int, default=5)
    ap.add_argument("--jobs-l2", type=int, default=4)
    ap.add_argument("--threads-l2", type=int, default=8)
    ap.add_argument("--limit-tasks", type=int, default=None, help="yalnız duman denemesi; rapor 'smoke' işaretlenir")
    a = ap.parse_args(argv)
    import joblib
    import sklearn
    from sklearn.model_selection import GroupKFold

    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t_start:8.1f} s] {msg}", flush=True)

    d = load(a.tasks_root, a.labels, a.groups, a.limit_tasks)
    X, y, task = d["X"], d["y"], d["task"]
    row_group = d["task_group"][task]
    folds = np.full(len(y), -1, dtype=np.int64)
    for f, (_, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(X, y, row_group)):
        folds[te] = f
    task_fold = np.full(len(d["task_id"]), -1, dtype=np.int64)
    task_fold[task] = folds
    if (folds < 0).any() or any(len(np.unique(folds[row_group == g])) != 1 for g in np.unique(row_group)):
        raise RuntimeError("kat ataması grupları bölüyor")
    log(f"veri: görev {len(d['task_id'])}, aday {len(y)}, pozitif {y.mean():.4f}, grup {len(np.unique(row_group))}")

    chem = X[:, COLUMNS.index("chemplp")]
    conf = X[:, COLUMNS.index("confidence_score")]
    tasks_all, succ_chem = top1(-chem, y, task)
    _, succ_conf = top1(conf, y, task)
    _, succ_orc = oracle(y, task)
    groups_t = d["task_group"][tasks_all]
    baselines = dict(chemplp_min=float(succ_chem.mean()), confidence_max=float(succ_conf.mean()),
                     oracle=float(succ_orc.mean()))
    log(f"betimleyici: {baselines}")

    report = dict(smoke=bool(a.limit_tasks), columns=list(COLUMNS), n_splits=N_SPLITS,
                  data=dict(n_tasks=len(d["task_id"]), n_candidates=int(len(y)), positive_rate=float(y.mean()),
                            n_groups=int(len(np.unique(row_group))), empty_pools_skipped=d["empty_pools"],
                            missing_values=int(d["missing"]),
                            nan_cells=d["nan_cells"],
                            tasks_per_fold=[int((task_fold == f).sum()) for f in range(N_SPLITS)],
                            candidates_per_fold=[int((folds == f).sum()) for f in range(N_SPLITS)]),
                  baselines_descriptive=baselines, fixed=dict(L1=L1_FIXED, L2=L2_FIXED))
    oof_save = dict(task=task, cand=d["cand"], y=y, fold=folds)
    for kind, grid, jobs, threads in (("L1", GRID_L1, a.jobs_l1, a.threads_l1),
                                      ("L2", GRID_L2, a.jobs_l2, a.threads_l2)):
        res = run_cv(kind, grid, d, folds, jobs, threads, log)
        best = max(range(len(res)), key=lambda i: (res[i]["top1"], -i))
        _, succ_best = top1(res[best]["oof"], y, task)
        boot = group_bootstrap(succ_best.astype(float), succ_chem.astype(float), groups_t)
        oof_save[f"p_{kind}"] = res[best]["oof"]
        log(f"{kind} seçilen {grid[best]}; en düşük ChemPLP'ye fark {boot['diff']:+.4f} {boot['ci95']}")
        model = make_model(kind, grid[best])
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=os.cpu_count()):
            model.fit(design(kind, X, d["T"], task, np.arange(len(y))), y)
        bundle = dict(kind=kind, params=grid[best], fixed=L1_FIXED if kind == "L1" else L2_FIXED,
                      columns=list(COLUMNS), kinds=list(KINDS), trunk_dim=TRUNK_DIM if kind == "L2" else 0,
                      inf_as_nan=True, sklearn=sklearn.__version__, model=model)
        joblib.dump(bundle, out / f"model_{kind}.joblib")
        report[kind] = dict(grid=[{k: v for k, v in r.items() if k != "oof"} for r in res], best=best,
                            best_params=res[best]["params"], best_top1=res[best]["top1"],
                            vs_chemplp_min=boot, model_file=f"model_{kind}.joblib",
                            model_sha256=sha256(out / f"model_{kind}.joblib"))
        log(f"{kind} son model kaydedildi")
    _, succ_l1 = top1(oof_save["p_L1"], y, task)
    _, succ_l2 = top1(oof_save["p_L2"], y, task)
    report["L2_minus_L1_descriptive"] = group_bootstrap(succ_l2.astype(float), succ_l1.astype(float), groups_t)
    np.savez_compressed(work / "oof.npz", **oof_save)
    (out / "models_sha256.txt").write_text(
        "".join(f"{sha256(out / f'model_{k}.joblib')}  model_{k}.joblib\n" for k in ("L1", "L2")), encoding="utf-8")
    (out / "features.json").write_text(json.dumps(dict(columns=list(COLUMNS), kinds=list(KINDS), trunk_dim=TRUNK_DIM,
                                                       inf_as_nan=True), indent=1), encoding="utf-8")
    report["inputs"] = dict(labels=str(a.labels), labels_sha256=sha256(a.labels), groups=str(a.groups),
                            groups_sha256=sha256(a.groups), tasks_root=str(a.tasks_root))
    report["oof"] = dict(file=str(work / "oof.npz"), sha256=sha256(work / "oof.npz"))
    report["env"] = dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                         joblib=joblib.__version__, script_sha256=sha256(__file__), cpus=os.cpu_count(),
                         seconds=round(time.perf_counter() - t_start, 1))
    (out / "cv_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log("bitti")
    return 0


if __name__ == "__main__":
    sys.exit(main())
