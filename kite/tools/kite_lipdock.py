"""Betimleyici karşılaştırma: LIPDock 0.3.0 (Rust, dondurulmuş sürüm ikilisi) tune kümesinde (kullanıcı kararı 06.10.2026).

İkili: LIPDock_Codex/releases/v0.3.0_rust_milestone_20261005/bin/lipdock.exe (SHA256 denetimli, sürümün SHA256SUMS
kaydıyla aynı). WSL Windows birlikte çalışmasıyla çağrılır; dosya yolları Windows biçimine çevrilir.
Girdi ve kutu, Vina R05 havuzu ve KITE K3 ile aynı: vaka query.pdbqt, receptor.pdbqt, result.json kutusu. Parametreler
LIPDock'un kendi PB222 koşusuyla aynı: --exhaustiveness 8 --num_modes 9 --seed <tohum>; tohumlar 20260926-28.
Vaka-tohumlar sırayla koşar (ikili kendi içinde çok iş parçacıklı). RMSD evalkit ile (graf/stereo eşlemeli, reseptör
çerçevesi, fit yok). Hata, zaman aşımı, poz yokluğu ve atom sırası uyuşmazlığı paydada başarısızdır.
Karşılaştırmalar aynı 372 vaka-tohumda: Vina top-1 (R05 havuzu), KITE motor A top-1 (K3 koşusu). Fark vaka başına
tohum ortalamasıyla, vakalar üzerinde bootstrap %95 GA (kite_dev BOOT_N, BOOT_SEED). Eşik yok, karar yok: sonuçla
hiçbir KITE ayarı değişmez. Test ve val kimlikleri reddedilir.

  freeze --out artifacts           run --study <s>           analyze --study <s>
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import kite_dev as KD  # noqa: E402
from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402

EXE = Path("/opt/projects/LIPDOCK/LIPDock_Codex/releases/"
           "v0.3.0_rust_milestone_20261005/bin/lipdock.exe")
EXE_SHA = "2192a49c8a20a6d20d4d66dad5971f5a22e5a7929c38303e0f8ad5e0a45ddfa5"
SEEDS = (20260926, 20260927, 20260928)
EXHAUSTIVENESS, NUM_MODES = 8, 9
TIMEOUT_S = 900
K3_STUDY = ROOT / "artifacts/20261004T202817Z_k3"
SUCCESS_A = 2.0


def win(p):
    """/mnt/<sürücü>/a/b -> <SÜRÜCÜ>:\\a\\b; başka yollar wslpath -w ile (WSL birlikte çalışma için)."""
    parts = Path(p).resolve().parts
    if len(parts) >= 3 and parts[1] == "mnt" and len(parts[2]) == 1:
        return parts[2].upper() + ":\\" + "\\".join(parts[3:])
    Path(p).parent.mkdir(parents=True, exist_ok=True)   # Linux dosya sistemi: \\wsl.localhost\... (wslpath)
    return subprocess.run(["wslpath", "-w", str(Path(p).resolve())], capture_output=True, text=True,
                          check=True).stdout.strip()


def command(case, seed, out, json_out, exe=EXE):
    return [str(exe), "-r", win(case["receptor"]), "-l", win(case["query_pdbqt"]), *evalkit.vina_box_args(case),
            "--exhaustiveness", str(EXHAUSTIVENESS), "--num_modes", str(NUM_MODES), "--seed", str(int(seed)),
            "-o", win(out), "--json_out", win(json_out)]


def case_job(ident, seeds, study, exe=EXE):
    evalkit.refuse_locked(ident)
    case = evalkit.load_case(ident)
    ctx = evalkit.Context(case)
    out = []
    for s in seeds:
        rec = dict(id=ident, seed=int(s))
        d = Path(study) / "runs" / ident / f"s{s}"
        d.mkdir(parents=True, exist_ok=True)
        try:
            t0 = time.perf_counter()
            p = subprocess.run(command(case, s, d / "poses.pdbqt", d / "summary.json", exe), capture_output=True,
                               text=True, timeout=TIMEOUT_S)
            rec["wall_s"] = time.perf_counter() - t0
            (d / "stdout.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
            rec["rc"] = p.returncode
            if p.returncode != 0:
                raise RuntimeError(f"rc {p.returncode}: {p.stderr[-500:]}")
            poses = evalkit.poses_rmsd((d / "poses.pdbqt").read_text(encoding="utf-8"), ctx)
            rec["poses"] = [dict(rank=q["rank"], rmsd=float(q["rmsd_A"]), score=q.get("score")) for q in poses]
            rec["status"] = "ok"
        except Exception:  # noqa: BLE001  (paydada başarısız)
            rec.update(status="error", error=traceback.format_exc()[-1500:])
        out.append(rec)
    return out


def freeze(out):
    from kite_dock import git_state
    head, dirty = git_state()
    if dirty is not False:
        raise RuntimeError("temiz git ağacı gerekir")
    if evalkit.sha256(EXE) != EXE_SHA:
        raise RuntimeError("LIPDock ikilisi sürüm kaydıyla aynı değil")
    study = KD.new_study(out, "lipdock_tune")
    KD._write(study / "protocol_freeze.json", dict(
        kind="lipdock_tune", ids=evalkit.load_ids("tune"), seeds=list(SEEDS), exe=str(EXE), exe_sha256=EXE_SHA,
        exhaustiveness=EXHAUSTIVENESS, num_modes=NUM_MODES, timeout_s=TIMEOUT_S, success_A=SUCCESS_A,
        k3_study=KD._rel(K3_STUDY), pool_archive_sha256=evalkit.sha256(KD.POOL_ARCHIVE),
        tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]), boot_n=KD.BOOT_N, boot_seed=KD.BOOT_SEED, doc=__doc__,
        identity=dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                      versions=KD._versions(), git_head=head, git_dirty=dirty)))
    return study


def run(study):
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    if fz["identity"]["tool_sha256"] != evalkit.sha256(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadakiyle uyuşmuyor")
    if evalkit.sha256(EXE) != fz["exe_sha256"]:
        raise RuntimeError("ikili dondurmadakiyle uyuşmuyor")
    res = study / "results.jsonl"
    done = {r["id"] for r in KD._read_jsonl(res)}
    ids = [i for i in fz["ids"] if i not in done]
    print(f"{len(done)} vaka tamam, {len(ids)} kaldı", flush=True)
    for n, i in enumerate(ids, 1):
        rows = case_job(i, fz["seeds"], study)
        with open(res, "a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        if n % 10 == 0:
            print(f"[{n}/{len(ids)}] {i}: {[r['status'] for r in rows]}", flush=True)


def summarize(ids, seeds, lip, vina, kite, boot_n, boot_seed):
    """lip/vina/kite[(id, seed)]: rank sırasıyla RMSD listesi (hata/eksik: boş). Hepsi aynı vaka-tohumlarda."""
    ok = lambda xs, k: bool(xs) and min(xs[:k]) <= SUCCESS_A
    A = {name: np.array([[ok(src.get((i, s)) or [], 1) for s in seeds] for i in ids])
         for name, src in (("lipdock", lip), ("vina", vina), ("kite_a", kite))}
    out = dict(n_cases=len(ids), n_case_seeds=len(ids) * len(seeds),
               top1={k: float(v.mean()) for k, v in A.items()},
               lipdock_top5=float(np.mean([ok(lip.get((i, s)) or [], 5) for i in ids for s in seeds])),
               lipdock_best9=float(np.mean([ok(lip.get((i, s)) or [], 9) for i in ids for s in seeds])),
               paired={})
    for other in ("vina", "kite_a"):
        diff = A["lipdock"].mean(axis=1) - A[other].mean(axis=1)
        a, b = A["lipdock"].ravel(), A[other].ravel()
        out["paired"][other] = dict(diff=float(diff.mean()), ci95=KD._boot_ci(diff, boot_n, boot_seed),
                                    only_lipdock=int((a & ~b).sum()), only_other=int((b & ~a).sum()))
    return out


def analyze(study):
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analiz bir kez yapılır")
    fz = KD._read(study / "protocol_freeze.json")
    rows = {(r["id"], r["seed"]): r for r in KD._read_jsonl(study / "results.jsonl")}
    keys = [(i, s) for i in fz["ids"] for s in fz["seeds"]]
    lip = {k: [q["rmsd"] for q in rows[k]["poses"]] for k in keys if k in rows and rows[k]["status"] == "ok"}
    texts = KD._vina_texts(fz["ids"], fz["seeds"])
    vina, kite = {}, {}
    for i in fz["ids"]:
        ctx = evalkit.Context(evalkit.load_case(i))
        for s in fz["seeds"]:
            vina[(i, s)] = [q["rmsd_A"] for q in evalkit.poses_rmsd(texts[(i, s)], ctx)]
            try:
                t = (ROOT / fz["k3_study"] / "runs" / i / f"s{s}" / "poses.pdbqt").read_text(encoding="utf-8")
                kite[(i, s)] = [q["rmsd_A"] for q in evalkit.poses_rmsd(t, ctx)]
            except Exception:  # noqa: BLE001  (K3'te de paydada başarısız)
                kite[(i, s)] = []
    out = summarize(fz["ids"], fz["seeds"], lip, vina, kite, fz["boot_n"], fz["boot_seed"])
    walls = [rows[k]["wall_s"] for k in keys if k in rows and "wall_s" in rows[k]]
    out.update(n_missing=sum(k not in rows for k in keys),
               n_error=sum(rows.get(k, {}).get("status") != "ok" for k in keys),
               lipdock_wall_s=dict(median=float(np.median(walls)) if walls else None,
                                   total=float(np.sum(walls)) if walls else None))
    KD._write(study / "analysis.json", out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").add_argument("--out", required=True)
    sub.add_parser("run").add_argument("--study", required=True)
    sub.add_parser("analyze").add_argument("--study", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        print(freeze(a.out))
    elif a.cmd == "run":
        run(a.study)
    else:
        print(json.dumps(analyze(a.study), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
