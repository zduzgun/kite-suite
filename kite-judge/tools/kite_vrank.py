"""Hibrit sınama: KITE pozlarının Vina skor fonksiyonuyla yeniden sıralanması (tune; kullanıcı kararı 06.10.2026).

Pozlar: K3'ün (motor A) tune vaka-tohumlarındaki 9 KITE pozu (runs/<id>/s<tohum>/poses.pdbqt, dosya sırası). Her poz
REMARK satırları atılarak Vina'ya verilir (ikili R05/K0 dondurmalarıyla aynı, SHA256 denetimli; --cpu 1, vaka kutusu):
  vina_so    = --score_only ekran değeri (1)+(2) INTER + INTRA (ADR-K0-1), poz değişmez;
  vina_lo    = --local_only sonrası aynı değer; RMSD çıktı pozundan (evalkit) yeniden hesaplanır.
Kurallar (koşudan önce dondurulur): R0 motor A (K3 sırası); R1 vina_so en küçük; R2 vina_lo en küçük (seçilen pozun
RMSD'si küçültülmüş pozdan); R3 kesin ChemPLP sırası ile vina_so sırasının toplamı en küçük (eşitlikte vina_so sırası,
sonra K3 sırası). Vina'nın skorlayamadığı poz havuzdan düşer; havuzda poz kalmazsa vaka-tohum başarısız (paydada).
Birincil ölçüt top-1 başarısı (RMSD <= 2 Å). Seçim: en yüksek; eşitlikte daha az müdahale (R1: 1, R2: 2, R3: 2),
sonra menü sırası. Karşılaştırma (betimleyici): Vina top-1 (R05 havuzu, aynı vaka-tohumlar).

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
K3_STUDY = ROOT / "artifacts/20261004T202817Z_k3"
VINA_SHA = "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644"
SUCCESS_A = 2.0
RULES = (dict(code="R0", n=0), dict(code="R1", n=1), dict(code="R2", n=2), dict(code="R3", n=2))


def _strip(block):
    return "\n".join(l for l in block if not l.startswith("REMARK")) + "\n"


def case_job(ident, seeds, work):
    import kite_k0 as K0
    evalkit.refuse_locked(ident)
    case = evalkit.load_case(ident)
    ctx = evalkit.Context(case)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = []
    for s in seeds:
        rec = dict(id=ident, seed=int(s), poses=[])
        try:
            d = K3_STUDY / "runs" / ident / f"s{s}"
            text = (d / "poses.pdbqt").read_text(encoding="utf-8")
            kex = [p["exact"] for p in KD._read(d / "run.json")["poses"]]
            rm = [p["rmsd_A"] for p in evalkit.poses_rmsd(text, ctx)]
            for k, blk in enumerate(evalkit.pdbqt_models(text)):
                q = dict(rank=k + 1, exact=float(kex[k]), rmsd=float(rm[k]))
                f = work / f"{ident}_s{s}_{k}.pdbqt"
                f.write_text(_strip(blk), encoding="utf-8")
                try:
                    q["vina_so"] = float(K0._vina(case, f, "score_only")["total"])
                except Exception as e:  # noqa: BLE001
                    q["so_error"] = str(e)[-300:]
                try:
                    vres, r2 = K0._vina_local_pose(case, ctx, blk, work, f"{ident}_s{s}_{k}_lo")
                    q.update(vina_lo=float(vres["total"]), rmsd_lo=float(r2))
                except Exception as e:  # noqa: BLE001
                    q["lo_error"] = str(e)[-300:]
                rec["poses"].append(q)
            rec["status"] = "ok"
        except Exception:  # noqa: BLE001
            rec.update(status="error", error=traceback.format_exc()[-1500:])
        out.append(rec)
    return out


def pick(poses, rule):
    """(seçilen indeks, RMSD) ya da None (havuz boş)."""
    if rule == "R0":
        return 0, poses[0]["rmsd"]
    if rule == "R1":
        c = [i for i, q in enumerate(poses) if "vina_so" in q]
        if not c:
            return None
        i = min(c, key=lambda i: (poses[i]["vina_so"], i))
        return i, poses[i]["rmsd"]
    if rule == "R2":
        c = [i for i, q in enumerate(poses) if "vina_lo" in q]
        if not c:
            return None
        i = min(c, key=lambda i: (poses[i]["vina_lo"], i))
        return i, poses[i]["rmsd_lo"]
    if rule == "R3":
        c = [i for i, q in enumerate(poses) if "vina_so" in q]
        if not c:
            return None
        rv = {i: r for r, i in enumerate(sorted(c, key=lambda i: (poses[i]["vina_so"], i)))}
        rc = {i: r for r, i in enumerate(sorted(c, key=lambda i: (poses[i]["exact"], i)))}
        i = min(c, key=lambda i: (rv[i] + rc[i], rv[i], i))
        return i, poses[i]["rmsd"]
    raise ValueError(rule)


def freeze(out):
    from kite_dock import git_state
    import kite_k0 as K0
    head, dirty = git_state()
    if dirty is not False:
        raise RuntimeError("temiz git ağacı gerekir")
    if evalkit.sha256(K0.VINA) != VINA_SHA:
        raise RuntimeError("Vina ikilisi R05/K0 dondurmalarındakiyle aynı değil")
    study = KD.new_study(out, "vrank")
    KD._write(study / "protocol_freeze.json", dict(
        kind="vrank", ids=evalkit.load_ids("tune"), seeds=list(SEEDS), rules=list(RULES), doc=__doc__,
        vina_sha256=VINA_SHA, identity=dict(source_digest=SOURCE_DIGEST,
                                            tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                                            versions=KD._versions(), git_head=head, git_dirty=dirty)))
    return study


def run(study, workers=4):
    from kitedock.dock import _single_thread_env
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    if fz["identity"]["tool_sha256"] != evalkit.sha256(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadakiyle uyuşmuyor")
    res = study / "results.jsonl"
    done = {r["id"] for r in KD._read_jsonl(res)}
    ids = [i for i in fz["ids"] if i not in done]
    work = evalkit.WORK / "vrank_tmp" / study.name
    print(f"{len(done)} vaka tamam, {len(ids)} kaldı", flush=True)
    with _single_thread_env(), ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(case_job, i, fz["seeds"], str(work)) for i in ids]
        for n, f in enumerate(as_completed(futs), 1):
            rows = f.result()
            with open(res, "a", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
            if n % 20 == 0:
                print(f"[{n}/{len(ids)}]", flush=True)


def choose(study):
    study = Path(study).resolve()
    if (study / "choice.json").exists():
        raise RuntimeError("seçim bir kez yapılır")
    fz = KD._read(study / "protocol_freeze.json")
    rows = {(r["id"], r["seed"]): r for r in KD._read_jsonl(study / "results.jsonl")}
    keys = [(i, s) for i in fz["ids"] for s in fz["seeds"]]
    res = {}
    for r in fz["rules"]:
        hits = []
        for k in keys:
            rec = rows.get(k)
            if rec is None or rec["status"] != "ok" or not rec["poses"]:
                hits.append(False)
                continue
            pk = pick(rec["poses"], r["code"])
            hits.append(pk is not None and pk[1] <= SUCCESS_A)
        res[r["code"]] = float(np.mean(hits))
    inter = {r["code"]: r["n"] for r in fz["rules"]}
    order = {r["code"]: i for i, r in enumerate(fz["rules"])}
    best = min(res, key=lambda c: (-res[c], inter[c], order[c]))
    texts = KD._vina_texts(fz["ids"], fz["seeds"])
    vtop = []
    for k in keys:
        ctx = evalkit.Context(evalkit.load_case(k[0]))
        vtop.append(evalkit.poses_rmsd(texts[k], ctx)[0]["rmsd_A"] <= SUCCESS_A)
    n_so_err = sum("so_error" in q for r in rows.values() for q in r.get("poses", []))
    n_lo_err = sum("lo_error" in q for r in rows.values() for q in r.get("poses", []))
    out = dict(n=len(keys), n_missing=sum(k not in rows for k in keys),
               n_error=sum(rows.get(k, {}).get("status") != "ok" for k in keys), n_score_only_errors=n_so_err,
               n_local_only_errors=n_lo_err, top1=res, vina_top1=float(np.mean(vtop)),
               oracle9=float(np.mean([rows.get(k, {}).get("status") == "ok" and
                                      min(q["rmsd"] for q in rows[k]["poses"]) <= SUCCESS_A for k in keys])),
               choice=best, signal=best != "R0")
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
