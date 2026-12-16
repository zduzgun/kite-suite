"""Plan 4 Görev 5 ek denemesi B: Boltz öznitelikleri olmadan L1 (P1). Plan dışı keşif; kullanıcı kararı 28.10.2026
("B olsun, başla"). boltz_venv; GPU yok.

Gerekçe: Görev 5 karşılaştırmasında L1 ve L2 F2c'yi geçmedi (97 ve 97, F2c 111;
`artifacts/20261028T110959Z_ranker_dev_compare`). Tanıda Boltz güven sütunlarının eğitim (PDBbind v2020) ile dev
(BENCH_F) arasında büyük kaydığı, ChemPLP ve geometri sütunlarının az kaydığı görüldü
(`artifacts/20261028T111541Z_ranker_tani`).
Kural (koşudan önce yazıldı, 28.10.2026):
  Öznitelikler: `ranker_train.COLUMNS`'tan Boltz'dan türeyen 14 sütun (BOLTZ) çıkarılır; gövde özeti kullanılmaz.
  Model ve seçim: `ranker_train` L1 ile aynı (GRID_L1, L1_FIXED, aynı GroupKFold(5) katları, kat dışı top-1,
  eşitlikte listede önce gelen); seçilen ayar bütün eğitim kümesinde yeniden eğitilir.
  Dev: Görev 5 ile aynı girdiler (`dev_labels.jsonl`, F2c satırları; havuzu olmayan görevde F2c satırı); tek bakış.
  Karar: başarı(P1) > başarı(F2c) ise P1 motora bağlanır ve Görev 6 dev kapısı koşulur; değilse durulur ve
  `kite2_v1` kalır. Bu, dev dilimine Görev 5'ten sonra ikinci bakıştır; raporda böyle yazılır.

  ranker_physics.py train --tasks-root WORK/<damga>_pool_tasks --labels WORK/.../labels.jsonl \
      --groups artifacts/<damga>_train_groups/groups.tsv --oof WORK/<damga>_ranker/oof.npz \
      --out artifacts/<damga>_ranker_physics --work WORK/<damga>_ranker_physics
  ranker_physics.py compare --run .../birlesik --labels dev_labels.jsonl --f2c-rows .../rows_kite2_v1.tsv \
      --model artifacts/<damga>_ranker_physics/model_P1.joblib --out artifacts/<damga>_ranker_physics_compare
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import ranker_dev_compare as rdc  # noqa: E402
import ranker_train as rt  # noqa: E402

BOLTZ = ("conf_rank", "confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt", "ptm",
         "protein_iptm", "complex_iplddt", "complex_pde", "complex_ipde", "lig_pae", "lig_pde", "ligand_plddt_min")
P_COLUMNS = tuple(c for c in rt.COLUMNS if c not in BOLTZ)
P_INDEX = np.array([rt.COLUMNS.index(c) for c in P_COLUMNS])


def decide(n_f2c: int, n_p1: int) -> dict:
    """Önceden yazılmış karar kuralı (başarı sayıları; eşitlik geçmez)."""
    return dict(proceed=bool(n_p1 > n_f2c), n_p1=n_p1, n_f2c=n_f2c)


def choose(bundle: dict, feats: list[dict]) -> int:
    """Görev havuzundan P1'in seçtiği aday (en yüksek olasılık, eşitlikte küçük cand)."""
    x, _ = rt.task_matrix(feats)
    p = bundle["model"].predict_proba(x[:, P_INDEX])[:, 1]
    return int(np.argmax(p))


def group_folds(d: dict) -> np.ndarray:
    """`ranker_train.main` ile aynı kat ataması (GroupKFold yalnız grup ve satır sayısına bakar)."""
    from sklearn.model_selection import GroupKFold
    row_group = d["task_group"][d["task"]]
    folds = np.full(len(d["y"]), -1, dtype=np.int64)
    for f, (_, te) in enumerate(GroupKFold(n_splits=rt.N_SPLITS).split(d["X"], d["y"], row_group)):
        folds[te] = f
    if (folds < 0).any() or any(len(np.unique(folds[row_group == g])) != 1 for g in np.unique(row_group)):
        raise RuntimeError("kat ataması grupları bölüyor")
    return folds


def train(a) -> int:
    import joblib
    import sklearn
    from threadpoolctl import threadpool_limits

    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    def log(msg):
        print(f"[{time.perf_counter() - t_start:8.1f} s] {msg}", flush=True)

    d = rt.load(a.tasks_root, a.labels, a.groups, a.limit_tasks)
    X, y, task = d["X"], d["y"], d["task"]
    folds = group_folds(d)
    if a.oof:
        ref = np.load(a.oof)
        if not (np.array_equal(ref["fold"], folds) and np.array_equal(ref["y"], y)):
            raise RuntimeError("katlar ya da etiketler Görev 4 koşusuyla aynı değil")
    log(f"veri: görev {len(d['task_id'])}, aday {len(y)}, sütun {len(P_COLUMNS)} (çıkarılan {len(BOLTZ)})")
    tasks_all, succ_chem = rt.top1(-X[:, rt.COLUMNS.index("chemplp")], y, task)
    groups_t = d["task_group"][tasks_all]
    dp = dict(d, X=np.ascontiguousarray(X[:, P_INDEX]))
    res = rt.run_cv("L1", rt.GRID_L1, dp, folds, a.jobs, a.threads, log)
    best = max(range(len(res)), key=lambda i: (res[i]["top1"], -i))
    _, succ_best = rt.top1(res[best]["oof"], y, task)
    boot = rt.group_bootstrap(succ_best.astype(float), succ_chem.astype(float), groups_t)
    log(f"P1 seçilen {rt.GRID_L1[best]}; en düşük ChemPLP'ye fark {boot['diff']:+.4f} {boot['ci95']}")
    model = rt.make_model("L1", rt.GRID_L1[best])
    with threadpool_limits(limits=os.cpu_count()):
        model.fit(dp["X"], y)
    bundle = dict(kind="P1", base="L1", params=rt.GRID_L1[best], fixed=rt.L1_FIXED, columns=list(P_COLUMNS),
                  dropped=list(BOLTZ), inf_as_nan=True, sklearn=sklearn.__version__, model=model)
    joblib.dump(bundle, out / "model_P1.joblib")
    np.savez_compressed(work / "oof_P1.npz", task=task, cand=d["cand"], y=y, fold=folds, p_P1=res[best]["oof"])
    report = dict(smoke=bool(a.limit_tasks), columns=list(P_COLUMNS), dropped=list(BOLTZ),
                  n_tasks=len(d["task_id"]), n_candidates=int(len(y)), chemplp_min_top1=float(succ_chem.mean()),
                  grid=[{k: v for k, v in r.items() if k != "oof"} for r in res], best=best,
                  best_params=res[best]["params"], best_top1=res[best]["top1"], vs_chemplp_min=boot,
                  model_file="model_P1.joblib", model_sha256=rt.sha256(out / "model_P1.joblib"),
                  oof=dict(file=str(work / "oof_P1.npz"), sha256=rt.sha256(work / "oof_P1.npz")),
                  inputs=dict(labels=str(a.labels), labels_sha256=rt.sha256(a.labels), groups=str(a.groups),
                              groups_sha256=rt.sha256(a.groups), tasks_root=str(a.tasks_root), oof_ref=a.oof),
                  env=dict(python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                           script_sha256=rt.sha256(__file__), cpus=os.cpu_count(),
                           seconds=round(time.perf_counter() - t_start, 1)))
    (out / "cv_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log("bitti")
    return 0


def compare(a) -> int:
    import joblib
    from kite2.eval.baselines import success_pb
    from kite2.eval.compare import paired_bootstrap
    from kite2.eval.kite2_rows import read_tsv

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    ids = rdc.DEV_IDS.read_text(encoding="utf-8").split()
    f2c = {k[0]: v[0] for k, v in read_tsv(Path(a.f2c_rows)).items() if k[1] == rdc.F2C_ARM and k[2] == rdc.SEED}
    labels = {}
    for line in Path(a.labels).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        labels[(r["id"], int(r["cand"]))] = (int(r["label"]), r["kind"], r["rmsd"])
    runs = {r["pdb_id"]: r for r in map(json.loads, (Path(a.run) / "rows.jsonl").read_text(encoding="utf-8")
                                        .splitlines())}
    bundle = joblib.load(a.model)
    if bundle["kind"] != "P1" or bundle["columns"] != list(P_COLUMNS):
        raise ValueError("model P1 değil ya da öznitelik listesi uyuşmuyor")

    def le2(rmsd):
        return int(rmsd is not None and rmsd <= 2.0)

    cases, fallback = [], 0
    for i in ids:
        row = f2c.get(i)
        s_f2c = int(row is not None and success_pb(row))
        rec = dict(id=i, f2c=s_f2c, status=runs[i]["status"] if i in runs else None)
        task = Path(runs[i]["run_dir"]) if i in runs else None
        feats = []
        if task is not None and (task / "features.jsonl").is_file():
            feats = [json.loads(l) for l in (task / "features.jsonl").read_text(encoding="utf-8").splitlines()
                     if l.strip()]
        if not feats:
            fallback += 1
            rec["P1"], rec["P1_cand"] = s_f2c, None
        else:
            c = choose(bundle, feats)
            lab, kind, rmsd = labels[(i, c)]
            if kind != feats[c]["kind"]:
                raise ValueError(f"tür uyuşmazlığı: {i} {c}")
            chem = min(range(len(feats)), key=lambda j: (feats[j]["chemplp"], j))
            rec.update(P1=lab, P1_cand=c, P1_rmsd=rmsd, P1_le2=le2(rmsd), chem_cand=chem,
                       chem_label=labels[(i, chem)][0], chem_le2=le2(labels[(i, chem)][2]))
        cases.append(rec)

    vec = {k: np.array([c[k] for c in cases], dtype=float) for k in ("f2c", "P1")}
    n = {k: int(v.sum()) for k, v in vec.items()}
    decision = decide(n["f2c"], n["P1"])
    pooled = [c for c in cases if c["P1_cand"] is not None]
    report = dict(n_cases=len(ids), n_success=n, rates={k: n[k] / len(ids) for k in n}, fallback_f2c=fallback,
                  decision=decision, note="dev dilimine Görev 5'ten sonra ikinci bakış (plan dışı keşif B)",
                  bootstrap_descriptive=dict(P1_minus_f2c=paired_bootstrap(vec["P1"], vec["f2c"])),
                  pooled_descriptive=dict(n_tasks=len(pooled),
                                          **{k: sum(c[k] for c in pooled)
                                             for k in ("f2c", "P1", "P1_le2", "chem_label", "chem_le2")}),
                  inputs=dict(run=str(a.run), labels=str(a.labels), labels_sha256=rdc.sha256(a.labels),
                              f2c_rows=str(a.f2c_rows), f2c_rows_sha256=rdc.sha256(a.f2c_rows),
                              model=str(a.model), model_sha256=rdc.sha256(a.model),
                              script_sha256=rdc.sha256(__file__)))
    (out / "compare.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    with (out / "cases.tsv").open("w", encoding="utf-8", newline="\n") as f:
        cols = ("id", "status", "f2c", "P1", "P1_cand", "P1_rmsd", "P1_le2", "chem_cand", "chem_label", "chem_le2")
        f.write("\t".join(cols) + "\n")
        for c in cases:
            f.write("\t".join("" if c.get(k) is None else str(c.get(k)) for k in cols) + "\n")
    print(json.dumps(dict(n_success=n, decision=decision, fallback=fallback)))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--tasks-root", required=True)
    t.add_argument("--labels", required=True)
    t.add_argument("--groups", required=True)
    t.add_argument("--oof", default=None, help="Görev 4 oof.npz: kat ataması ve etiketler aynı olmalı")
    t.add_argument("--out", required=True)
    t.add_argument("--work", required=True)
    t.add_argument("--jobs", type=int, default=6)
    t.add_argument("--threads", type=int, default=5)
    t.add_argument("--limit-tasks", type=int, default=None, help="yalnız duman denemesi; rapor 'smoke' işaretlenir")
    c = sub.add_parser("compare")
    c.add_argument("--run", required=True)
    c.add_argument("--labels", required=True)
    c.add_argument("--f2c-rows", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return train(a) if a.cmd == "train" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
