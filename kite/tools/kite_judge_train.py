"""Plan 5 Görev 6a: LightGBM hakem eğitimi (docs/DESIGN_C.md 6.1).

H1: binary (etiket rmsd <= 2), seçim havuz içi argmax olasılık. H2: lambdarank (kazanç rmsd <= 1 -> 2, <= 2 -> 1, aksi 0;
label_gain [0, 1, 2]), grup = havuz; has_positive=false havuzlar lambdarank eğitiminden çıkar, değerlendirmede başarısız sayılır.
Hiperparametre ızgarası GRID; 5 kat çapraz doğrulama, katlar protein grubuna (MMseqs2 küme bileşeni, kept.jsonl group) göre;
ölçüt kat dışı havuz içi top-1 başarısı; eşitlikte daha az yaprak, daha az ağaç, düşük öğrenme hızı. Seçilen ayar dondurulur,
son model tüm eğitim verisiyle eğitilir (model_h1.txt, model_h2.txt, SHA256). Tune verisi bu araca girmez.
"""
import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_judge_common as C  # noqa: E402
from kite_judge_feat import FEATURE_NAMES  # noqa: E402

GRID = dict(num_leaves=(15, 31, 63), learning_rate=(0.03, 0.1), n_estimators=(300, 1000), feature_fraction=(0.8,))
OBJECTIVES = ("binary", "lambdarank")
K_FOLDS = 5
NUM_THREADS = 8
LABEL_GAIN = [0, 1, 2]


def gain_label(rmsd):
    return 2 if rmsd <= 1.0 else (1 if rmsd <= C.SUCCESS_A else 0)


def load_matrix(features_jsonl, kept_jsonl):
    """status ok satırlar; poz başına satır. Döner dict(X, y_rmsd, y_bin, gain, group_id, cluster, has_positive, ids)."""
    groups = {r["id"]: r["group"] for r in C.read_jsonl(kept_jsonl)}
    X, y, gid, clu, hp, ids = [], [], [], [], [], []
    g = 0
    for r in C.read_jsonl(features_jsonl):
        if r.get("status") != "ok" or not r["poses"]:
            continue
        for p in r["poses"]:
            X.append(p["features"]); y.append(p["rmsd"]); gid.append(g); clu.append(groups[r["id"]])
        hp.append(bool(r["has_positive"])); ids.append(r["id"]); g += 1
    y = np.asarray(y, dtype=np.float64)
    return dict(X=np.asarray(X, dtype=np.float64), y_rmsd=y, y_bin=(y <= C.SUCCESS_A).astype(np.int32),
                gain=np.array([gain_label(v) for v in y], dtype=np.int32), group_id=np.asarray(gid, dtype=np.int64),
                cluster=np.asarray(clu, dtype=np.int64), has_positive=np.asarray(hp, dtype=bool), ids=ids)


def folds(cluster, k=K_FOLDS, seed=C.FOLD_SEED):
    """Örnek başına kat; aynı küme tek katta. Kümeler karıştırılır, sırayla en küçük (örnek sayısı) kata atanır."""
    uniq = sorted(set(int(c) for c in cluster))
    random.Random(seed).shuffle(uniq)
    sizes = {c: int(np.sum(cluster == c)) for c in uniq}
    load, assign = [0] * k, {}
    for c in uniq:
        f = int(np.argmin(load))
        assign[c] = f
        load[f] += sizes[c]
    return np.array([assign[int(c)] for c in cluster], dtype=np.int64)


def _params(objective, p):
    out = dict(objective=objective, num_leaves=int(p["num_leaves"]), learning_rate=float(p["learning_rate"]),
               feature_fraction=float(p["feature_fraction"]), seed=C.LGB_SEED, num_threads=NUM_THREADS, verbose=-1,
               deterministic=True, force_row_wise=True)
    if objective == "lambdarank":
        out.update(label_gain=LABEL_GAIN, lambdarank_truncation_level=14)
    return out


def _group_sizes(gid):
    _, idx, counts = np.unique(gid, return_index=True, return_counts=True)
    return counts[np.argsort(idx)]


def fit(mat, mask, params, objective, n_trees):
    """mask: eğitimde kullanılacak satırlar. lambdarank: doğru poz içermeyen havuzlar çıkar."""
    import lightgbm as lgb
    m = np.asarray(mask, dtype=bool).copy()
    if objective == "lambdarank":
        hp_row = mat["has_positive"][mat["group_id"]]
        m &= hp_row
    X, gid = mat["X"][m], mat["group_id"][m]
    if objective == "binary":
        ds = lgb.Dataset(X, label=mat["y_bin"][m], feature_name=list(FEATURE_NAMES), free_raw_data=False)
    else:
        ds = lgb.Dataset(X, label=mat["gain"][m], group=_group_sizes(gid), feature_name=list(FEATURE_NAMES), free_raw_data=False)
    return lgb.train(_params(objective, params), ds, num_boost_round=int(n_trees))


def pool_top1(score, y_rmsd, gid):
    """Havuz başına argmax skorun RMSD'si <= 2 oranı; eşitlikte havuz sırası (ilk)."""
    hits = []
    for g in np.unique(gid):
        idx = np.where(gid == g)[0]
        best = idx[int(np.argmax(score[idx]))]
        hits.append(y_rmsd[best] <= C.SUCCESS_A)
    return float(np.mean(hits)) if hits else 0.0


def cv_top1(mat, fold, params, objective, n_trees):
    """Kat dışı havuz içi top-1 (bütün havuzlar paydada)."""
    hits, n = 0.0, 0
    for f in sorted(set(fold.tolist())):
        test = fold == f
        booster = fit(mat, ~test, params, objective, n_trees)
        s = booster.predict(mat["X"][test])
        gid = mat["group_id"][test]
        k = len(np.unique(gid))
        hits += pool_top1(s, mat["y_rmsd"][test], gid) * k
        n += k
    return hits / n if n else 0.0


def select(mat, fold, grid=GRID, objectives=OBJECTIVES, log=print):
    """Izgara x amaç; amaç başına en iyi (ölçüt CV top-1; eşitlikte az yaprak, az ağaç, düşük hız). Döner (tablo, seçim)."""
    table, best = [], {}
    keys = list(grid)
    for obj in objectives:
        for vals in product(*(grid[k] for k in keys)):
            p = dict(zip(keys, vals))
            t0 = time.perf_counter()
            v = cv_top1(mat, fold, p, obj, p["n_estimators"])
            row = dict(objective=obj, **p, cv_top1=round(v, 5), seconds=round(time.perf_counter() - t0, 1))
            table.append(row)
            log(json.dumps(row))
            key = (-v, p["num_leaves"], p["n_estimators"], p["learning_rate"])
            if obj not in best or key < best[obj][0]:
                best[obj] = (key, row)
    return table, {obj: dict(b[1]) for obj, b in best.items()}


def importance(booster):
    g = booster.feature_importance(importance_type="gain")
    return sorted(((n, float(v)) for n, v in zip(FEATURE_NAMES, g)), key=lambda t: -t[1])


def freeze(name, feat_study, data_study):
    feat_study, data_study = Path(feat_study).resolve(), Path(data_study).resolve()
    study = C.new_study(name)
    fjson = C.JUDGE_ROOT / feat_study.name / "features.jsonl"
    import lightgbm
    fz = dict(kind="judge_train", created_utc=datetime.now(timezone.utc).isoformat(), feat_study=str(feat_study),
              features_jsonl=str(fjson), features_sha256=C.sha256_file(fjson), kept_jsonl=str(data_study / "kept.jsonl"),
              kept_sha256=C.sha256_file(data_study / "kept.jsonl"), feature_names=list(FEATURE_NAMES),
              grid={k: list(v) for k, v in GRID.items()}, objectives=list(OBJECTIVES), k_folds=K_FOLDS, fold_seed=C.FOLD_SEED,
              lgb_seed=C.LGB_SEED, label_gain=LABEL_GAIN, num_threads=NUM_THREADS, lightgbm_version=lightgbm.__version__,
              tool_sha256=C.sha256_file(Path(__file__).resolve()),
              rules="ölçüt kat dışı havuz içi top-1; eşitlikte az yaprak, az ağaç, düşük hız; lambdarank eğitiminde has_positive=false "
                    "havuzlar çıkar, değerlendirmede başarısız; seçilen ayar dondurulur, son model tüm veriyle; tune girmez")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def run(study):
    study = Path(study).resolve()
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if fz["tool_sha256"] != C.sha256_file(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    if (study / "cv.json").exists():
        raise RuntimeError("cv.json var; run bir kez")
    if C.sha256_file(fz["features_jsonl"]) != fz["features_sha256"]:
        raise RuntimeError("features.jsonl dondurmadan sonra değişti")
    mat = load_matrix(fz["features_jsonl"], fz["kept_jsonl"])
    fold = folds(mat["cluster"], fz["k_folds"], fz["fold_seed"])
    print(f"havuz {len(mat['ids'])}, poz {len(mat['y_rmsd'])}, pozitif poz {int(mat['y_bin'].sum())}, has_positive {int(mat['has_positive'].sum())}, "
          f"küme {len(set(mat['cluster'].tolist()))}, kat boyutları {np.bincount(fold).tolist()}", flush=True)
    t0 = time.perf_counter()
    table, best = select(mat, fold, {k: tuple(v) for k, v in fz["grid"].items()}, fz["objectives"], log=lambda s: print(s, flush=True))
    out = dict(n_pools=len(mat["ids"]), n_poses=int(len(mat["y_rmsd"])), n_positive_poses=int(mat["y_bin"].sum()),
               n_has_positive=int(mat["has_positive"].sum()), fold_sizes=np.bincount(fold).tolist(), table=table, selected=best,
               seconds=round(time.perf_counter() - t0, 1))
    models = {}
    for obj, tag in (("binary", "h1"), ("lambdarank", "h2")):
        if obj not in best:
            continue
        b = best[obj]
        booster = fit(mat, np.ones(len(mat["y_rmsd"]), bool), b, obj, b["n_estimators"])
        path = study / f"model_{tag}.txt"
        booster.save_model(str(path))
        models[tag] = dict(path=str(path), sha256=C.sha256_file(path), objective=obj, params=b, importance=importance(booster),
                           train_top1=round(pool_top1(booster.predict(mat["X"]), mat["y_rmsd"], mat["group_id"]), 5))
    out["models"] = models
    (study / "cv.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (study / "importance.json").write_text(json.dumps({t: m["importance"] for t, m in models.items()}, indent=1), encoding="utf-8")
    print(json.dumps(dict(selected=best, models={t: dict(sha256=m["sha256"], train_top1=m["train_top1"]) for t, m in models.items()}), indent=1))


def analyze(study):
    study = Path(study).resolve()
    if (study / "summary.json").exists():
        raise RuntimeError("summary.json var; analiz bir kez")
    cv = json.loads((study / "cv.json").read_text(encoding="utf-8"))
    out = dict(n_pools=cv["n_pools"], n_poses=cv["n_poses"], n_positive_poses=cv["n_positive_poses"], n_has_positive=cv["n_has_positive"],
               fold_sizes=cv["fold_sizes"], selected=cv["selected"],
               cv_range={obj: [min(r["cv_top1"] for r in cv["table"] if r["objective"] == obj), max(r["cv_top1"] for r in cv["table"] if r["objective"] == obj)]
                         for obj in {r["objective"] for r in cv["table"]}},
               models={t: dict(sha256=m["sha256"], train_top1=m["train_top1"], top10=m["importance"][:10]) for t, m in cv["models"].items()},
               seconds=cv["seconds"])
    (study / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", required=True); f.add_argument("--feat", required=True); f.add_argument("--data", required=True)
    r = sub.add_parser("run"); r.add_argument("--study", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.name, ns.feat, ns.data)
    elif ns.cmd == "run":
        run(ns.study)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
