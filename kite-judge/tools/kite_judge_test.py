"""Plan 5 Kapı T: havuz hakeminin test kümesinde tek seferlik onayı (docs/DESIGN_C.md 11; kullanıcı kararı 08.10.2026).

Testi açan tek araç. Vaka başına (3 tohum): KITE motor A (K3 dondurması) 9 poz + Vina 1.2.7 (R05 ayarı) 5 poz, evalkit RMSD,
34 öznitelik (kite_judge_feat), dondurulmuş train_full modelleriyle seçim. Birincil kol H2 (LambdaRank); ölçüt H2 eksi Vina
vaka eşlemeli bootstrap %95 GA alt sınırı > 0. Analiz tek seferlik. Kilit: evalkit.test_gate(protocol_freeze.json).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_judge_common as C  # noqa: E402
import kite_judge_feat as F  # noqa: E402
import kite_judge_pool as P  # noqa: E402
import kite_k0  # noqa: E402
from kitedock import evalkit  # noqa: E402
from kitedock.errors import KiteError  # noqa: E402

TRAIN_STUDY = ROOT / "artifacts/20261008T133348Z_judge_train_full"
MODEL_SHA = {"h2": "f157546cb5773f1f2deab28f9843022564cdf6c0a2e37ef43a5e2c6b6df7e1d1",    # DESIGN_C 11, birincil
             "h1": "c6ef593f3e0833c4775b18c8648e8ee1774addfd4d1ce0025e22f9374c8eace4"}
PRIMARY = "h2"
ARMS = ("h2", "h1", "h0", "vina", "oracle")
PAIRS = (("h2", "vina"), ("h1", "vina"), ("h2", "h0"), ("h2", "h1"), ("h1", "h0"))
SEEDS = C.TUNE_SEEDS
PB2_ANALYSIS = ROOT / "baselines/pb2_compare/analysis_runs.json"


def _freeze_path(study):
    return Path(study) / "protocol_freeze.json"


def case_job(ident, study):
    """Bir test vakasının 3 tohumluk satırları. Test dışı kimlik ve kapısız çağrı E_LOCKED."""
    if ident not in set(evalkit.load_ids("test")):
        raise KiteError("E_LOCKED", f"{ident}: kite_judge_test yalnız test kimliklerini açar")
    study = Path(study)
    with evalkit.test_gate(_freeze_path(study)):
        evalkit.refuse_locked(ident)                 # val asla; test kapı açıkken geçer
        fz = json.loads(_freeze_path(study).read_text(encoding="utf-8"))
        jd = C.judge_dir(study)
        case = evalkit.load_case(ident)
        recs, cs = [], None
        for s in fz["seeds"]:
            t0 = time.perf_counter()
            rec = dict(id=ident, seed=int(s), status="ok", poses=[])
            try:
                if cs is None:
                    cs = F.CaseScorers(case, jd / "cache")
                run_dir = jd / "runs" / ident / f"s{s}"
                t1 = time.perf_counter()
                kt, run = P.kite_poses(case, run_dir, s, fz["motor_a"], jd / "grid_cache")
                t2 = time.perf_counter()
                vt = P.vina_poses(case, run_dir, s)
                t3 = time.perf_counter()
                entries = []
                kex = [p["exact"] for p in run["poses"]]
                krms = [q["rmsd_A"] for q in evalkit.poses_rmsd(kt, cs.ctx)] if kt.strip() else []
                for k, blk in enumerate(evalkit.pdbqt_models(kt)[:C.N_KITE] if kt.strip() else []):
                    entries.append(dict(src="kite", rank=k + 1, rmsd=float(krms[k]), score=float(kex[k]), blk=blk,
                                        xyz=F._heavy(cs.ctx, blk)))
                vrms = [q["rmsd_A"] for q in evalkit.poses_rmsd(vt, cs.ctx)]
                for k, blk in enumerate(evalkit.pdbqt_models(vt)[:C.N_VINA]):
                    entries.append(dict(src="vina", rank=k + 1, rmsd=float(vrms[k]), score=kite_k0.vina_total(blk), blk=blk,
                                        xyz=F._heavy(cs.ctx, blk)))
                rec["has_positive"] = any(e["rmsd"] <= C.SUCCESS_A for e in entries)
                with tempfile.TemporaryDirectory(prefix="kjt_") as work:
                    rec["poses"] = F._row_features(cs, entries, work, f"{ident}_{s}")
                rec.update(n_kite=sum(e["src"] == "kite" for e in entries), n_vina=sum(e["src"] == "vina" for e in entries),
                           kite_wall_s=round(t2 - t1, 1), vina_wall_s=round(t3 - t2, 1),
                           feat_wall_s=round(time.perf_counter() - t3, 1), kite_errors=[e["code"] for e in run.get("errors", [])])
            except Exception:  # noqa: BLE001  (paydada başarısız)
                rec.update(status="error", error=traceback.format_exc()[-1500:], has_positive=False, poses=[])
            rec["wall_s"] = round(time.perf_counter() - t0, 1)
            recs.append(rec)
        return recs


def picks(rows, boosters):
    """Bir vaka-tohum satırı -> kol başına seçilen RMSD (yoksa None)."""
    poses = rows.get("poses", [])
    err = rows.get("status") != "ok" or not poses
    out = dict(error=err)
    k1 = [p for p in poses if p["src"] == "kite" and p["rank"] == 1]
    v1 = [p for p in poses if p["src"] == "vina" and p["rank"] == 1]
    out["h0"] = float(k1[0]["rmsd"]) if k1 else None
    out["vina"] = float(v1[0]["rmsd"]) if v1 else None
    out["oracle"] = float(min(p["rmsd"] for p in poses)) if poses else None
    for arm in ("h1", "h2"):
        if err or arm not in boosters:
            out[arm] = None
            continue
        X = np.asarray([p["features"] for p in poses], dtype=np.float64)
        s = np.asarray(boosters[arm].predict(X), dtype=np.float64)
        out[arm] = float(poses[int(np.argmax(s))]["rmsd"])           # eşitlikte havuz sırası
    return out


def summarize(ids, seeds, table, boot_n=None, boot_seed=None):
    """table[(id, seed)] = picks satırı; eksik vaka-tohum bütün kollarda başarısız."""
    import kite_dev as KD
    boot_n, boot_seed = boot_n or KD.BOOT_N, boot_seed or KD.BOOT_SEED
    ok = lambda v: v is not None and v <= C.SUCCESS_A
    A = {a: np.array([[ok((table.get((i, s)) or {}).get(a)) for s in seeds] for i in ids]) for a in ARMS}
    out = dict(n_cases=len(ids), n_case_seeds=len(ids) * len(seeds), n_rows=len(table),
               n_error=int(sum(1 for r in table.values() if r.get("error"))),
               top1={a: round(float(A[a].mean()), 5) for a in ARMS}, paired={})
    for a, b in PAIRS:
        diff = A[a].mean(axis=1) - A[b].mean(axis=1)
        x, y = A[a].ravel(), A[b].ravel()
        out["paired"][f"{a}-{b}"] = dict(diff=round(float(diff.mean()), 5), ci95=KD._boot_ci(diff, boot_n, boot_seed),
                                         only_a=int((x & ~y).sum()), only_b=int((y & ~x).sum()))
    out["primary"] = PRIMARY
    out["h2_beats_vina"] = bool(out["paired"]["h2-vina"]["ci95"][0] > 0)
    return out


def freeze(name, user_approval, train_study=TRAIN_STUDY):
    if not str(user_approval).strip():
        raise ValueError("--user-approval boş olamaz (test açılması kullanıcı kararıdır)")
    train_study = Path(train_study).resolve()
    models = {}
    for arm in ("h1", "h2"):
        path = train_study / f"model_{arm}.txt"
        sha = C.sha256_file(path)
        if sha != MODEL_SHA[arm]:
            raise RuntimeError(f"model_{arm}.txt SHA {sha} != DESIGN_C 11 {MODEL_SHA[arm]}")
        models[arm] = dict(path=str(path), sha256=sha)
    test_ids = evalkit.load_ids("test")                              # manifest SHA denetimi
    import kite_dev as KD
    from kite_dock import git_state
    head, dirty = git_state()
    study = C.new_study(name)
    (study / "ids.txt").write_text("\n".join(test_ids) + "\n", encoding="utf-8")
    pb2 = json.loads(PB2_ANALYSIS.read_text(encoding="utf-8"))["summary"]
    fz = dict(kind="judge_test_gate", created_utc=datetime.now(timezone.utc).isoformat(), user_approval=str(user_approval),
              design="docs/DESIGN_C.md 11", ids_sha256=evalkit.sha256(evalkit.IDS["test"]), n_ids=len(test_ids),
              seeds=list(SEEDS), motor_a=P.motor_a_config(), vina=dict(binary=str(kite_k0.VINA), sha256=evalkit.sha256(kite_k0.VINA),
              args=P.VINA_ARGS, first=C.N_VINA), n_kite=C.N_KITE, feature_names=list(F.FEATURE_NAMES), models=models,
              primary=PRIMARY, arms=list(ARMS), pairs=[f"{a}-{b}" for a, b in PAIRS], success_A=C.SUCCESS_A,
              boot=dict(n=KD.BOOT_N, seed=KD.BOOT_SEED),
              criterion="H2 testte Vina'yı geçer yalnız vaka başına tohum ortalaması farkının (H2 eksi Vina) bootstrap %95 GA alt sınırı > 0",
              reference_pb2=dict(source=str(PB2_ANALYSIS), sha256=C.sha256_file(PB2_ANALYSIS),
                                 top1={k: v["top1"] for k, v in pb2.items()},
                                 note="betimleyici; R04-PB2 farklı Vina ayarı (num_modes 9, cpu 4) ve farklı pozlar"),
              identity=dict(tool_sha256=C.sha256_file(Path(__file__).resolve()), pool_sha256=C.sha256_file(ROOT / "tools/kite_judge_pool.py"),
                            feat_sha256=C.sha256_file(ROOT / "tools/kite_judge_feat.py"), versions=KD._versions(),
                            git_head=head, git_dirty=dirty),
              rules="tek seferlik; hata ya da eksik paydada başarısız; test sonrası değişiklik test sonucu olarak raporlanmaz")
    _freeze_path(study).write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def _worker(args):
    return case_job(*args)


def run(study, workers=24):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    study = Path(study).resolve()
    fz = json.loads(_freeze_path(study).read_text(encoding="utf-8"))
    if fz["identity"]["tool_sha256"] != C.sha256_file(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    if (study / "analysis.json").exists():
        raise RuntimeError("analysis.json var; test tek seferlik")
    ids = (study / "ids.txt").read_text(encoding="utf-8").split()
    out = C.judge_dir(study) / "rows.jsonl"
    done = C.done_ids(out)
    todo = [i for i in ids if i not in done]
    print(f"{len(ids)} vaka, {len(done)} bitmiş, {len(todo)} sırada; {workers} işçi", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        for n, recs in enumerate(ex.map(_worker, [(i, str(study)) for i in todo]), 1):
            for r in recs:
                C.append_jsonl(out, r)
            print(f"{n}/{len(todo)} {recs[0]['id']} {' '.join(r['status'] for r in recs)} "
                  f"{sum(r['wall_s'] for r in recs):.0f}s [{time.perf_counter() - t0:.0f}s]", flush=True)


def analyze(study):
    import lightgbm as lgb
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analysis.json var; analiz tek seferlik")
    fz = json.loads(_freeze_path(study).read_text(encoding="utf-8"))
    boosters = {}
    for arm, m in fz["models"].items():
        if C.sha256_file(m["path"]) != m["sha256"]:
            raise RuntimeError(f"model {arm} SHA uyuşmuyor")
        boosters[arm] = lgb.Booster(model_file=m["path"])
    rows = C.read_jsonl(C.judge_dir(study) / "rows.jsonl")
    table = {(r["id"], int(r["seed"])): picks(r, boosters) for r in rows}
    ids = (study / "ids.txt").read_text(encoding="utf-8").split()
    out = summarize(ids, fz["seeds"], table)
    ok = [r for r in rows if r["status"] == "ok"]
    out.update(gate="T", reference_pb2=fz["reference_pb2"], has_positive=round(float(np.mean([r["has_positive"] for r in rows])), 5) if rows else None,
               wall_s=dict(kite_median=float(np.median([r["kite_wall_s"] for r in ok])) if ok else None,
                           vina_median=float(np.median([r["vina_wall_s"] for r in ok])) if ok else None,
                           feat_median=float(np.median([r["feat_wall_s"] for r in ok])) if ok else None),
               errors=[dict(id=r["id"], seed=r["seed"], error=r.get("error", "").strip().splitlines()[-1][:160]) for r in rows if r["status"] != "ok"][:40],
               rows_sha256=C.sha256_file(C.judge_dir(study) / "rows.jsonl"))
    C.write_jsonl(study / "picks.jsonl", [dict(id=i, seed=s, **v) for (i, s), v in sorted(table.items())])
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "errors"}, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", default="test_gate"); f.add_argument("--user-approval", required=True)
    r = sub.add_parser("run"); r.add_argument("--study", required=True); r.add_argument("--workers", type=int, default=24)
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.name, ns.user_approval)
    elif ns.cmd == "run":
        run(ns.study, ns.workers)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
