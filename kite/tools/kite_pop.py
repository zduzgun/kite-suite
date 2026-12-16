"""Plan 4 ek sınama: küme popülasyonu ile son sıralama (tune; kullanıcı kararı 05.10.2026).

Motor A (K3 ayarı: 10 GA koşusu, ızgara cila 5000) tune vaka-tohumlarında yeniden koşulur (belirlenimci; pozlar K3 ile
aynı olmalıdır, çapa); bu kez bütün adaylar (koşu başına nişleri farklı en iyi 10) saklanır. Her son poz için:
  pop_runs  = temsilci poza simetri duyarlı ağır atom RMSD'si <= 2,0 Å olan adayı bulunan farklı GA koşusu sayısı,
  pop_cands = aynı yarıçap içindeki aday sayısı.
2,0 Å kümeleme toleransı AutoDock kaynağından (Huey ve ark. 2007, s. 1148: "clustered using a tolerance of 2.0 Å").
Kurallar (dondurulur): P0 motor A (kesin skor sırası); P1 pop_runs en büyük (eşitlikte kesin skor); P2 kesin skor
sırası ile pop_runs sırasının toplamı en küçük (eşitlikte kesin skor sırası); P3 pop_cands en büyük (eşitlikte kesin
skor). Birincil ölçüt top-1 başarısı (RMSD <= 2 Å, evalkit). Seçim: en yüksek; eşitlikte daha az müdahale (P1, P3: 1;
P2: 2), sonra menü sırası; P0 kazanırsa sinyal yok.

  freeze --out artifacts           run --study <s> [--workers 4]           choose --study <s>
"""
import argparse
import json
import multiprocessing as mp
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_dev as KD  # noqa: E402
from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402

SEEDS = (20260926, 20260927, 20260928)
N_RUNS, POLISH = 10, 5000
POP_RADIUS_A = 2.0
SUCCESS_A = 2.0
DIAG = ROOT / "artifacts/20261005T030237Z_diag/cases.jsonl"
RULES = (dict(code="P0", n=0), dict(code="P1", n=1), dict(code="P2", n=2), dict(code="P3", n=1))


def populations(poses, cands, heavy, maps, radius=POP_RADIUS_A):
    from kitedock.dock import sym_rmsd
    ch = [np.asarray(c["xyz"])[heavy] for c in cands]
    out = []
    for p in poses:
        h = np.asarray(p["xyz"])[heavy]
        near = [c["run"] for c, x in zip(cands, ch) if np.isfinite(c["exact"]) and sym_rmsd(h, x, maps) <= radius]
        out.append((len(set(near)), len(near)))
    return out


def pick(poses, rule):
    """poses: [dict(rank, exact, pop_runs, pop_cands)] (rank sırasında). Seçilen indeks."""
    n = len(poses)
    if rule == "P0":
        return 0
    if rule == "P1":
        return min(range(n), key=lambda i: (-poses[i]["pop_runs"], poses[i]["exact"], i))
    if rule == "P3":
        return min(range(n), key=lambda i: (-poses[i]["pop_cands"], poses[i]["exact"], i))
    if rule == "P2":
        rp = sorted(range(n), key=lambda i: (-poses[i]["pop_runs"], poses[i]["exact"], i))
        rpop = {i: r for r, i in enumerate(rp)}
        return min(range(n), key=lambda i: (i + rpop[i], i))
    raise ValueError(rule)


def case_job(ident, seed):
    from kitedock.dock import dock, symmetry_maps
    from kitedock.ligand import Ligand
    from kitedock.ga_core import GAConfig
    evalkit.refuse_locked(ident)
    rec = dict(id=ident, seed=int(seed))
    try:
        case = evalkit.load_case(ident)
        res = dock(case, seed, N_RUNS, polish_evals=POLISH, workers=1, cfg=GAConfig(), return_candidates=True)
        if not res["poses"]:
            raise RuntimeError(f"poz yok: {res['errors']}")
        lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
        maps = symmetry_maps(lig)
        ctx = evalkit.Context(case)
        pops = populations(res["poses"], res["candidates"], lig.heavy, maps)
        rec["poses"] = [dict(rank=p["rank"], exact=float(p["exact"]), rmsd=float(ctx.rmsd(np.asarray(p["xyz"])[lig.heavy])),
                             pop_runs=a, pop_cands=b) for p, (a, b) in zip(res["poses"], pops)]
        rec.update(status="ok", n_candidates=len(res["candidates"]), wall_s=res["timing"]["wall_s"])
    except Exception:  # noqa: BLE001
        rec.update(status="error", error=traceback.format_exc()[-1500:])
    return rec


def freeze(out):
    from kite_dock import git_state
    head, dirty = git_state()
    if dirty is not False:
        raise RuntimeError("temiz git ağacı gerekir")
    study = KD.new_study(out, "pop")
    KD._write(study / "protocol_freeze.json", dict(
        kind="pop", ids=evalkit.load_ids("tune"), seeds=list(SEEDS), n_runs=N_RUNS, polish_evals=POLISH,
        radius_A=POP_RADIUS_A, rules=list(RULES), doc=__doc__,
        identity=dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                      versions=KD._versions(), git_head=head, git_dirty=dirty)))
    return study


def run(study, workers=4):
    from kitedock.dock import _single_thread_env
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    if fz["identity"]["source_digest"] != SOURCE_DIGEST or \
            fz["identity"]["tool_sha256"] != evalkit.sha256(Path(__file__).resolve()):
        raise RuntimeError("araç ya da kaynak dondurmadakiyle uyuşmuyor")
    res = study / "results.jsonl"
    done = {(r["id"], r["seed"]) for r in KD._read_jsonl(res)}
    jobs = [(i, s) for i in fz["ids"] for s in fz["seeds"] if (i, s) not in done]
    print(f"{len(done)} tamam, {len(jobs)} kaldı", flush=True)
    with _single_thread_env(), ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(case_job, *j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            with open(res, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
            if n % 25 == 0:
                print(f"[{n}/{len(jobs)}]", flush=True)


def choose(study):
    study = Path(study).resolve()
    if (study / "choice.json").exists():
        raise RuntimeError("seçim bir kez yapılır")
    fz = KD._read(study / "protocol_freeze.json")
    rows = {(r["id"], r["seed"]): r for r in KD._read_jsonl(study / "results.jsonl")}
    keys = [(i, s) for i in fz["ids"] for s in fz["seeds"]]
    diag = {}
    for l in DIAG.read_text(encoding="utf-8").splitlines():
        for r in json.loads(l)["rows"]:
            diag[(r["id"], int(r["seed"]))] = r["kite_rmsd"][0]
    anchor_bad = [f"{i} s{s}" for (i, s) in keys if (i, s) in rows and rows[(i, s)]["status"] == "ok"
                  and abs(rows[(i, s)]["poses"][0]["rmsd"] - diag[(i, s)]) > 1e-6]
    n_missing = sum(k not in rows for k in keys)
    n_err = sum(rows.get(k, {}).get("status") != "ok" for k in keys)
    res = {}
    for r in fz["rules"]:
        hits = [rows.get(k, {}).get("status") == "ok" and rows[k]["poses"][pick(rows[k]["poses"], r["code"])]["rmsd"]
                <= SUCCESS_A for k in keys]
        res[r["code"]] = float(np.mean(hits))
    inter = {r["code"]: r["n"] for r in fz["rules"]}
    order = {r["code"]: i for i, r in enumerate(fz["rules"])}
    best = min(res, key=lambda c: (-res[c], inter[c], order[c]))
    oracle = float(np.mean([rows.get(k, {}).get("status") == "ok" and min(p["rmsd"] for p in rows[k]["poses"]) <= SUCCESS_A
                            for k in keys]))
    out = dict(n=len(keys), n_missing=n_missing, n_error=n_err, anchor_mismatch=anchor_bad, top1=res, oracle9=oracle,
               choice=best, signal=best != "P0",
               valid=not (n_missing or anchor_bad or n_err / len(keys) > 0.05))
    KD._write(study / "choice.json", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--study", required=True)
    r.add_argument("--workers", type=int, default=4)
    sub.add_parser("choose").add_argument("--study", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        print(freeze(a.out))
    elif a.cmd == "run":
        run(a.study, a.workers)
    else:
        print(json.dumps(choose(a.study), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
