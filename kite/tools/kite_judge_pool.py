"""Plan 5 Görev 4: eğitim havuzu ve etiket (docs/DESIGN_C.md 4).

Vaka başına tek tohum (POOL_SEED). KITE: motor A dondurulmuş yapılandırması (K3 protocol_freeze: n_runs, polish_evals, cfg),
9 poz. Vina 1.2.7: --exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1 --seed POOL_SEED, ilk 5 poz (R05 tune havuzuyla
aynı ayar). Etiket: evalkit RMSD (graf/stereo eşlemeli, reseptör çerçevesi, fit yok); ikili rmsd <= 2. Doğru poz içermeyen
havuz tutulur, has_positive=false. Çıktı ~/kite_wsl/judge/<çalışma>/pools.jsonl (satır satır; yeniden başlatmada bitenler
atlanır) ve runs/<id>/{kite,vina}/poses.pdbqt; özet artifacts/<UTC>_judge_pool/.
"""
import argparse
import json
import os
import subprocess
import sys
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
import kite_k0  # noqa: E402
from kitedock import evalkit  # noqa: E402

K3_FREEZE = ROOT / "artifacts/20261004T202817Z_k3/protocol_freeze.json"
VINA_ARGS = ["--exhaustiveness", "8", "--num_modes", "20", "--energy_range", "5", "--cpu", "1"]   # R05 ile aynı
VINA_TIMEOUT_S = 900


def motor_a_config():
    fz = json.loads(K3_FREEZE.read_text(encoding="utf-8"))
    return dict(n_runs=int(fz["n_runs"]), polish_evals=int(fz["polish_evals"]), cfg=dict(fz["cfg"]), k3_freeze_sha256=C.sha256_file(K3_FREEZE))


def vina_command(case, seed, out):
    return [str(kite_k0.VINA), "--receptor", str(case["receptor"]), "--ligand", str(case["query_pdbqt"]),
            *evalkit.vina_box_args(case), *VINA_ARGS, "--seed", str(int(seed)), "--out", str(out)]


def vina_poses(case, run_dir, seed):
    """Vina koşusu (varsa önceki çıktı yeniden kullanılır); PDBQT metni."""
    out = Path(run_dir) / "vina" / "poses.pdbqt"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.run(vina_command(case, seed, out), capture_output=True, text=True, timeout=VINA_TIMEOUT_S)
        (out.parent / "vina.log").write_text((p.stdout or "") + (p.stderr or ""), encoding="utf-8")
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"vina çıkış {p.returncode}: {(p.stderr or p.stdout)[-300:]}")
    return out.read_text(encoding="utf-8")


def kite_poses(case, run_dir, seed, mcfg, cache_dir):
    """KITE motor A (dondurulmuş K3 yapılandırması); varsa önceki çıktı yeniden kullanılır. (PDBQT metni, run.json)."""
    from kitedock.dock import dock, write_outputs
    from kitedock.ga_core import GAConfig
    from kitedock.ligand import Ligand
    d = Path(run_dir) / "kite"
    if not (d / "run.json").exists():
        res = dock(case, int(seed), mcfg["n_runs"], polish_evals=mcfg["polish_evals"], workers=1,
                   cfg=GAConfig(**mcfg["cfg"]), cache_dir=Path(cache_dir))
        lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
        write_outputs(res, lig, Path(case["query_pdbqt"]).read_text(encoding="utf-8"), d)
    return (d / "poses.pdbqt").read_text(encoding="utf-8"), json.loads((d / "run.json").read_text(encoding="utf-8"))


def _heavy_xyz(ctx, block):
    atoms = evalkit.pdbqt_atoms(block)
    return np.round([evalkit.xyz_of(atoms[i]) for i in ctx.heavy_pos], 4).tolist()


def pool_row(ident, ctx, kite_text, vina_text, kite_scores=None, seed=C.POOL_SEED):
    """Havuz satırı: poses (src, rank, rmsd, score, xyz); has_positive; n_kite, n_vina. Kaynak sırası kite sonra vina."""
    poses = []
    for src, text, n in (("kite", kite_text, C.N_KITE), ("vina", vina_text, C.N_VINA)):
        if not text:
            continue
        blocks = evalkit.pdbqt_models(text)[:n]
        rms = [q["rmsd_A"] for q in evalkit.poses_rmsd(text, ctx)][:n]
        for k, (blk, r) in enumerate(zip(blocks, rms)):
            if src == "kite":
                score = float(kite_scores[k]) if kite_scores is not None else None
            else:
                score = kite_k0.vina_total(blk)
            poses.append(dict(src=src, rank=k + 1, rmsd=float(r), score=score, xyz=_heavy_xyz(ctx, blk)))
    return dict(id=ident, seed=int(seed), has_positive=any(p["rmsd"] <= C.SUCCESS_A for p in poses),
                n_kite=sum(p["src"] == "kite" for p in poses), n_vina=sum(p["src"] == "vina" for p in poses), poses=poses)


def case_job(ident, study):
    evalkit.refuse_locked(ident)
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    jd = C.judge_dir(study)
    run_dir = jd / "runs" / ident
    t0 = time.perf_counter()
    rec = dict(id=ident, seed=int(fz["seed"]), status="ok")
    try:
        case = C.load_judge_case(C.rehome(fz["cases_dir"], fz.get("home", "")), ident)
        ctx = evalkit.Context(case)
        t1 = time.perf_counter()
        kt, run = kite_poses(case, run_dir, fz["seed"], fz["motor_a"], jd / "grid_cache")
        t2 = time.perf_counter()
        vt = vina_poses(case, run_dir, fz["seed"])
        t3 = time.perf_counter()
        row = pool_row(ident, ctx, kt, vt, [p["exact"] for p in run["poses"]], fz["seed"])
        rec.update(row, kite_wall_s=round(t2 - t1, 1), vina_wall_s=round(t3 - t2, 1), kite_errors=[e["code"] for e in run.get("errors", [])])
    except Exception:  # noqa: BLE001  (vaka başına kayıt; eğitim verisinde payda sorunu yok, oran raporlanır)
        rec.update(status="error", error=traceback.format_exc()[-1500:], has_positive=False, poses=[])
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    return rec


def freeze(name, prep_study, ids="prepared"):
    prep_study = Path(prep_study).resolve()
    id_file = prep_study / f"{ids}_ids.txt"
    study = C.new_study(name)
    import kite_dev as KD
    from kite_dock import git_state
    head, dirty = git_state()
    ids_list = id_file.read_text(encoding="utf-8").split()
    (study / "ids.txt").write_text("\n".join(ids_list) + "\n", encoding="utf-8")
    fz = dict(kind="judge_pool", created_utc=datetime.now(timezone.utc).isoformat(), prep_study=str(prep_study), home=str(Path.home()),
              cases_dir=str(C.JUDGE_ROOT / prep_study.name / "cases"), ids_sha256=C.sha256_file(id_file), n_ids=len(ids_list),
              seed=C.POOL_SEED, motor_a=motor_a_config(), vina=dict(binary=str(kite_k0.VINA), sha256=evalkit.sha256(kite_k0.VINA),
              args=VINA_ARGS, first=C.N_VINA), n_kite=C.N_KITE, success_A=C.SUCCESS_A,
              identity=dict(tool_sha256=C.sha256_file(Path(__file__).resolve()), versions=KD._versions(), git_head=head, git_dirty=dirty),
              rules="vaka başına tek tohum; KITE 9 + Vina 5; etiket evalkit RMSD; has_positive=false havuzlar tutulur; hata veren vaka düşer ve sayılır")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def _worker(args):
    return case_job(*args)


def out_path(study, suffix=None):
    """pools.jsonl ya da dizi işi parçası pools.<suffix>.jsonl."""
    return C.judge_dir(study) / (f"pools.{suffix}.jsonl" if suffix else "pools.jsonl")


def merge(study):
    study = Path(study).resolve()
    parts = sorted(C.judge_dir(study).glob("pools.*.jsonl"))
    n = C.merge_jsonl(parts, out_path(study))
    print(f"{len(parts)} parça -> pools.jsonl ({n} satır)")
    return n


def run(study, workers=8, ids=None, out_suffix=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    study = Path(study).resolve()
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if fz["identity"]["tool_sha256"] != C.sha256_file(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    all_ids = (study / "ids.txt").read_text(encoding="utf-8").split()
    if ids:
        all_ids = [i for i in all_ids if i in set(ids)]
    out = out_path(study, out_suffix)
    done = C.done_ids(out)
    todo = [i for i in all_ids if i not in done]
    print(f"{len(all_ids)} vaka, {len(done)} bitmiş, {len(todo)} sırada; {workers} işçi", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        for n, rec in enumerate(ex.map(_worker, [(i, str(study)) for i in todo]), 1):
            C.append_jsonl(out, rec)
            print(f"{n}/{len(todo)} {rec['id']} {rec['status']} pos={rec.get('has_positive')} nk={rec.get('n_kite')} nv={rec.get('n_vina')} "
                  f"{rec['wall_s']}s [{time.perf_counter() - t0:.0f}s]", flush=True)


def summarize(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    def top1(src):
        v = [next((p["rmsd"] for p in r["poses"] if p["src"] == src and p["rank"] == 1), np.inf) for r in ok]
        return round(float(np.mean([x <= C.SUCCESS_A for x in v])), 4) if ok else None
    def best(src):
        v = [min([p["rmsd"] for p in r["poses"] if p["src"] == src] or [np.inf]) for r in ok]
        return round(float(np.mean([x <= C.SUCCESS_A for x in v])), 4) if ok else None
    from collections import Counter
    return dict(n_rows=len(rows), n_ok=len(ok), n_error=len(rows) - len(ok),
                has_positive=round(float(np.mean([r["has_positive"] for r in ok])), 4) if ok else None,
                top1=dict(kite=top1("kite"), vina=top1("vina")), best=dict(kite9=best("kite"), vina5=best("vina")),
                n_kite=dict(Counter(r["n_kite"] for r in ok)), n_vina=dict(Counter(r["n_vina"] for r in ok)),
                n_poses_total=sum(len(r["poses"]) for r in ok), n_positive_poses=sum(p["rmsd"] <= C.SUCCESS_A for r in ok for p in r["poses"]),
                wall_s=dict(kite_median=float(np.median([r["kite_wall_s"] for r in ok])) if ok else None,
                            vina_median=float(np.median([r["vina_wall_s"] for r in ok])) if ok else None,
                            total=round(sum(r["wall_s"] for r in rows), 1)),
                kite_errors=dict(Counter(e for r in ok for e in r.get("kite_errors", []))))


def analyze(study):
    study = Path(study).resolve()
    if (study / "summary.json").exists():
        raise RuntimeError("summary.json var; analiz bir kez")
    rows = C.read_jsonl(C.judge_dir(study) / "pools.jsonl")
    out = summarize(rows)
    out["errors"] = [dict(id=r["id"], error=r["error"].splitlines()[-1][:160]) for r in rows if r["status"] != "ok"][:50]
    out["n_files"] = C.sha_list(C.judge_dir(study) / "runs", study / "runs_sha256.txt")
    out["pools_sha256"] = C.sha256_file(C.judge_dir(study) / "pools.jsonl")
    (study / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "errors"}, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", default="pool"); f.add_argument("--prep", required=True); f.add_argument("--ids", default="prepared")
    r = sub.add_parser("run"); r.add_argument("--study", required=True); r.add_argument("--workers", type=int, default=8); r.add_argument("--ids", nargs="*")
    r.add_argument("--ids-file"); r.add_argument("--out-suffix")
    m = sub.add_parser("merge"); m.add_argument("--study", required=True)
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.name, ns.prep, ns.ids)
    elif ns.cmd == "run":
        ids = ns.ids or (Path(ns.ids_file).read_text(encoding="utf-8").split() if ns.ids_file else None)
        run(ns.study, ns.workers, ids, ns.out_suffix)
    elif ns.cmd == "merge":
        merge(ns.study)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
