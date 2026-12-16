"""Betimleyici sınama: LIPDock + RMSD-Pred (--run_gnn_gpu) tune kümesinde (kullanıcı kararı 07.10.2026).

İkili: LIPDock_Codex/bin/windows/lipdock.exe (çalışma derlemesi, sürüm klasöründe değil). Dondurmada çalışma klasörüne
kopyalanır ve SHA256 ile sabitlenir; koşu kopyadan yapılır. --run_gnn_gpu bayrağıyla ikili, Windows'tan
`wsl.exe -d Ubuntu /home/user/rmsdpred_venv/bin/python LIPDock_Codex/tools/lipdock_gnn_bridge.py` çağırır
(RMSD-Pred, depo commit e2a82c99, tek tohumlu regresyon modeli; seçim: fiziksel enerji sırası + tahmini RMSD sırası
toplamı). Köprü betiğinin SHA256'sı dondurmada kaydedilir ve her vakada denetlenir.
Girdi, kutu, tohumlar ve parametreler kite_lipdock ile aynı (--exhaustiveness 8 --num_modes 9, tohumlar 20260926-28).
Kollar: G1 = çıktı dosyasının ilk pozu (ikili GNN seçimini başa alır; BİRİNCİL); G0 = aynı koşunun fiziksel ilk pozu
(GNN raporu yeniden sıralama gösteriyorsa çıktıdaki ikinci poz, göstermiyorsa ilk poz). GNN raporu yoksa ya da durumu
"success" değilse G1 o vaka-tohumda başarısız sayılır (sessiz geri dönüş kazanç sayılmaz); sayısı raporlanır.
Karşılaştırmalar aynı 372 vaka-tohumda: Vina (R05 havuzu), KITE motor A (K3), LIPDock 0.3.0 sürümü
(artifacts/20261006T034130Z_lipdock_tune, betimleyici). Vaka başına tohum ortalaması farkı, vakalar üzerinde bootstrap
%95 GA (kite_dev BOOT_N, BOOT_SEED). "Vina'yı anlamlı geçer" yalnız G1 eksi Vina GA alt sınırı > 0 ise. Eşik ve
otomatik karar yok. Test ve val reddedilir.

  freeze --out artifacts           run --study <s>           analyze --study <s>
"""
import argparse
import json
import shutil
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
import kite_lipdock as KL  # noqa: E402
from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402

LIP = Path("/opt/projects/LIPDOCK/LIPDock_Codex")
SRC_EXE = LIP / "bin/windows/lipdock.exe"
EXE_SHA = "9feb118a1c16462a339eeec9e20d5c4a725b1559ec8e00eb06ac654874748d1c"
BRIDGE = LIP / "tools/lipdock_gnn_bridge.py"
WSL = Path("/mnt/c/Windows/System32/wsl.exe")
SEEDS = KL.SEEDS
TIMEOUT_S = 900
SUCCESS_A = 2.0
LIP_STUDY = ROOT / "artifacts/20261006T034130Z_lipdock_tune"
ARMS = ("G1", "G0")
PRIMARY = "G1"


def command(case, seed, out, json_out, gnn_out, exe):
    return [*KL.command(case, seed, out, json_out, exe), "--run_gnn_gpu", "--gnn_out", KL.win(gnn_out)]


def arms_from(out_rmsd, gnn):
    """Çıktı sırasıyla RMSD listesi ve GNN raporu (ya da None) -> (G1, G0) RMSD; None = başarısız."""
    ok = gnn is not None and gnn.get("status") == "success"
    g1 = out_rmsd[0] if (ok and out_rmsd) else None
    if not out_rmsd:
        return g1, None
    g0 = out_rmsd[1] if (ok and gnn.get("is_reranked") and len(out_rmsd) > 1) else out_rmsd[0]
    return g1, g0


def case_job(ident, seeds, study, exe, bridge_sha=None):
    evalkit.refuse_locked(ident)
    case = evalkit.load_case(ident)
    ctx = evalkit.Context(case)
    out = []
    for s in seeds:
        rec = dict(id=ident, seed=int(s))
        d = Path(study) / "runs" / ident / f"s{s}"
        d.mkdir(parents=True, exist_ok=True)
        try:
            if bridge_sha is not None and evalkit.sha256(BRIDGE) != bridge_sha:
                raise RuntimeError("köprü betiği dondurmadakiyle uyuşmuyor")
            t0 = time.perf_counter()
            p = subprocess.run(command(case, s, d / "poses.pdbqt", d / "summary.json", d / "gnn.json", exe),
                               capture_output=True, text=True, timeout=TIMEOUT_S)
            rec["wall_s"] = time.perf_counter() - t0
            (d / "stdout.log").write_text(p.stdout + "\n--- stderr ---\n" + p.stderr, encoding="utf-8")
            rec["rc"] = p.returncode
            if p.returncode != 0:
                raise RuntimeError(f"rc {p.returncode}: {p.stderr[-500:]}")
            rms = [float(q["rmsd_A"]) for q in evalkit.poses_rmsd((d / "poses.pdbqt").read_text(encoding="utf-8"), ctx)]
            gnn = KD._read(d / "gnn.json") if (d / "gnn.json").exists() else None
            rec.update(rmsd=rms, gnn_status=(gnn or {}).get("status", "missing"),
                       gnn_reranked=bool((gnn or {}).get("is_reranked")), status="ok")
            rec["G1"], rec["G0"] = arms_from(rms, gnn)
        except Exception:  # noqa: BLE001  (paydada başarısız)
            rec.update(status="error", error=traceback.format_exc()[-1500:])
        out.append(rec)
    return out


def freeze(out):
    from kite_dock import git_state
    head, dirty = git_state()
    if dirty is not False:
        raise RuntimeError("temiz git ağacı gerekir")
    if evalkit.sha256(SRC_EXE) != EXE_SHA:
        raise RuntimeError("LIPDock ikilisi beklenen SHA256 ile uyuşmuyor")
    probe = subprocess.run([str(WSL), "-d", "Ubuntu", "/home/user/rmsdpred_venv/bin/python", "-c",
                            "import torch, torch_geometric, rdkit; print(torch.__version__, torch_geometric.__version__, "
                            "rdkit.__version__, torch.cuda.is_available())"], capture_output=True, text=True)
    study = KD.new_study(out, "lipdock_gnn_tune")
    (study / "bin").mkdir()
    exe = study / "bin/lipdock.exe"
    shutil.copy2(SRC_EXE, exe)
    if evalkit.sha256(exe) != EXE_SHA:
        raise RuntimeError("kopya SHA256 uyuşmuyor")
    KD._write(study / "protocol_freeze.json", dict(
        kind="lipdock_gnn_tune", ids=evalkit.load_ids("tune"), seeds=list(SEEDS), exe_source=str(SRC_EXE),
        exe_sha256=EXE_SHA, bridge=str(BRIDGE), bridge_sha256=evalkit.sha256(BRIDGE),
        bridge_env_probe=dict(rc=probe.returncode, stdout=probe.stdout.strip(), stderr=probe.stderr[-300:]),
        exhaustiveness=KL.EXHAUSTIVENESS, num_modes=KL.NUM_MODES, timeout_s=TIMEOUT_S, success_A=SUCCESS_A,
        arms=list(ARMS), primary=PRIMARY, k3_study=KD._rel(KL.K3_STUDY), lipdock_study=KD._rel(LIP_STUDY),
        pool_archive_sha256=evalkit.sha256(KD.POOL_ARCHIVE), tune_ids_sha256=evalkit.sha256(evalkit.IDS["tune"]),
        boot_n=KD.BOOT_N, boot_seed=KD.BOOT_SEED, doc=__doc__,
        identity=dict(source_digest=SOURCE_DIGEST, tool_sha256=evalkit.sha256(Path(__file__).resolve()),
                      versions=KD._versions(), git_head=head, git_dirty=dirty)))
    return study


def run(study):
    study = Path(study).resolve()
    fz = KD._read(study / "protocol_freeze.json")
    if fz["identity"]["tool_sha256"] != evalkit.sha256(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadakiyle uyuşmuyor")
    exe = study / "bin/lipdock.exe"
    if evalkit.sha256(exe) != fz["exe_sha256"]:
        raise RuntimeError("ikili dondurmadakiyle uyuşmuyor")
    res = study / "results.jsonl"
    done = {r["id"] for r in KD._read_jsonl(res)}
    ids = [i for i in fz["ids"] if i not in done]
    print(f"{len(done)} vaka tamam, {len(ids)} kaldı", flush=True)
    for n, i in enumerate(ids, 1):
        rows = case_job(i, fz["seeds"], study, exe, fz["bridge_sha256"])
        with open(res, "a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        if n % 10 == 0:
            print(f"[{n}/{len(ids)}] {i}: {[(r['status'], r.get('gnn_status')) for r in rows]}", flush=True)


def summarize(ids, seeds, arms, boot_n, boot_seed):
    """arms[name][(id, seed)] = top-1 RMSD ya da None (başarısız). Dönüş: başarılar ve vaka eşlemeli farklar."""
    ok = lambda v: v is not None and v <= SUCCESS_A
    A = {k: np.array([[ok(v.get((i, s))) for s in seeds] for i in ids]) for k, v in arms.items()}
    out = dict(top1={k: float(a.mean()) for k, a in A.items()}, paired={})
    for a, b in ((PRIMARY, "vina"), (PRIMARY, "G0"), (PRIMARY, "kite_a"), (PRIMARY, "lipdock_rel"), ("G0", "vina")):
        if a in A and b in A:
            diff = A[a].mean(axis=1) - A[b].mean(axis=1)
            x, y = A[a].ravel(), A[b].ravel()
            out["paired"][f"{a}-{b}"] = dict(diff=float(diff.mean()), ci95=KD._boot_ci(diff, boot_n, boot_seed),
                                             only_a=int((x & ~y).sum()), only_b=int((y & ~x).sum()))
    return out


def analyze(study):
    study = Path(study).resolve()
    if (study / "analysis.json").exists():
        raise RuntimeError("analiz bir kez yapılır")
    fz = KD._read(study / "protocol_freeze.json")
    rows = {(r["id"], r["seed"]): r for r in KD._read_jsonl(study / "results.jsonl")}
    keys = [(i, s) for i in fz["ids"] for s in fz["seeds"]]
    arms = {a: {k: rows[k].get(a) for k in keys if k in rows and rows[k]["status"] == "ok"} for a in ARMS}
    texts = KD._vina_texts(fz["ids"], fz["seeds"])
    vina, kite = {}, {}
    for i in fz["ids"]:
        ctx = evalkit.Context(evalkit.load_case(i))
        for s in fz["seeds"]:
            vina[(i, s)] = evalkit.poses_rmsd(texts[(i, s)], ctx)[0]["rmsd_A"]
            try:
                t = (ROOT / fz["k3_study"] / "runs" / i / f"s{s}" / "poses.pdbqt").read_text(encoding="utf-8")
                kite[(i, s)] = evalkit.poses_rmsd(t, ctx)[0]["rmsd_A"]
            except Exception:  # noqa: BLE001
                kite[(i, s)] = None
    lrows = {(r["id"], r["seed"]): r for r in KD._read_jsonl(ROOT / fz["lipdock_study"] / "results.jsonl")}
    lip = {k: (r["poses"][0]["rmsd"] if r.get("status") == "ok" and r.get("poses") else None) for k, r in lrows.items()}
    arms.update(vina=vina, kite_a=kite, lipdock_rel=lip)
    out = summarize(fz["ids"], fz["seeds"], arms, fz["boot_n"], fz["boot_seed"])
    walls = [rows[k]["wall_s"] for k in keys if k in rows and "wall_s" in rows[k]]
    out.update(n_case_seeds=len(keys), n_missing=sum(k not in rows for k in keys),
               n_error=sum(rows.get(k, {}).get("status") != "ok" for k in keys),
               n_gnn_not_success=sum(rows.get(k, {}).get("gnn_status") != "success" for k in keys),
               n_reranked=sum(bool(rows.get(k, {}).get("gnn_reranked")) for k in keys),
               wall_s=dict(median=float(np.median(walls)) if walls else None, total=float(np.sum(walls)) if walls else None),
               bridge_sha_end=evalkit.sha256(BRIDGE), bridge_sha_frozen=fz["bridge_sha256"],
               primary_beats_vina=out["paired"][f"{PRIMARY}-vina"]["ci95"][0] > 0)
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
