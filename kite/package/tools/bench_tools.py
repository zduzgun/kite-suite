"""Plan 8 Görev 8 eki (kullanıcı kararı 09.10.2026): araçlar arası hız ölçümü ve tune betimleyici doğruluk tablosu.

Hız: kite-judge bench'inin (bench.py) aynı 10 tune vakası ve tohumu 20260926; araçlar
  - Vina 1.2.7 tek başına (R05 ayarı: exhaustiveness 8, 20 mod, enerji aralığı 5), `--cpu 1` ve `--cpu 16`;
  - LIPDock 0.3.0 (`LIPDock_Codex/bin/windows/lipdock.exe`, SHA256 dondurulur), kite_lipdock ile aynı komut
    (--exhaustiveness 8 --num_modes 9), fiziksel sıra; ve `--run_gnn_gpu` (RMSD-Pred, WSL köprüsü, GPU).
  Ölçülen: duvar süresi; Vina için alt süreç CPU zamanı (RUSAGE_CHILDREN); LIPDock Windows süreci olduğundan CPU zamanı
  PowerShell `TotalProcessorTime` ile (GNN kolunda WSL tarafındaki GPU çıkarımı CPU zamanına girmez, yalnız duvar).
  İlk vaka ısıtmadır (ayrı kayıt). kite-judge satırları kendi bench çalışmalarından (bench.py) okunur.
Doğruluk (yeni koşu yok, betimleyici): 372 tune vaka-tohumunda var olan kayıtlar (Kapı S2, LIPDock tune çalışmaları,
  B kapısı). Tune bu projede çok kullanıldı; tablo bir üstünlük iddiası değildir. Test kümesi açılmaz.

Kullanım (KITE kökünden, WSL): bench_tools.py freeze | run --study S | analyze --study S"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package", ROOT / "package/tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SEED = 20260926
LIP_EXE = Path("/opt/projects/LIPDOCK/LIPDock_Codex/bin/windows/lipdock.exe")
LIP_SHA = "9feb118a1c16462a"            # önek; tam değer dondurmaya yazılır
POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
WORK = Path.home() / "kite_wsl/package/bench_tools"
ARMS = ("vina_cpu1", "vina_cpu16", "lipdock", "lipdock_gnn")
ACCURACY_SOURCES = dict(
    s2="artifacts/20261008T133725Z_judge_eval_full/analysis.json",
    lipdock_gnn="artifacts/20261007T024300Z_lipdock_gnn_tune/analysis.json",
    lipdock="artifacts/20261006T034130Z_lipdock_tune/analysis.json")


def _now():
    return datetime.now(timezone.utc)


def ps_command(win_exe, args):
    """PowerShell: süreci başlat, bekle; çıktı satırı '<çıkış kodu> <işlemci saniyesi>'."""
    quoted = ",".join("'" + a.replace("'", "''") + "'" for a in args)
    script = (f"$p = Start-Process -FilePath '{win_exe}' -ArgumentList @({quoted}) -NoNewWindow -PassThru -Wait "
              "-RedirectStandardOutput $env:TEMP\\kj_lip_out.txt; "
              "Write-Output (\"KJ_RESULT {0} {1}\" -f $p.ExitCode, $p.TotalProcessorTime.TotalSeconds)")
    return [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script]


def parse_ps(stdout):
    for line in stdout.splitlines()[::-1]:
        if line.startswith("KJ_RESULT"):
            _, rc, cpu = line.split()
            return int(rc), float(cpu.replace(",", "."))
    return None, None


def summarize(rows):
    """Isıtma dışı satırlarda kol başına ortanca ve en kötü duvar, ortanca CPU, hata sayısı."""
    out = {}
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm and not x.get("warmup")]
        ok = [x for x in r if x["rc"] == 0]
        cpu = [x["cpu_s"] for x in ok if x.get("cpu_s") is not None]
        out[arm] = dict(n=len(r), n_failed=len(r) - len(ok),
                        median_wall_s=statistics.median([x["wall_s"] for x in ok]) if ok else None,
                        max_wall_s=max(x["wall_s"] for x in ok) if ok else None,
                        median_cpu_s=statistics.median(cpu) if cpu else None)
    return out


def freeze(out_root=None):
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))[:10]
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_bench_tools"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="bench_tools", plan="docs/PLAN8_SPEED_B.md Görev 8 eki", created_utc=_now().isoformat(), ids=ids,
              warmup=ids[0], seed=SEED, arms=list(ARMS), lipdock_exe=str(LIP_EXE), lipdock_sha256=evalkit.sha256(LIP_EXE),
              lipdock_args="--exhaustiveness 8 --num_modes 9 (kite_lipdock ile aynı)",
              vina="R05 ayarı, --cpu 1 ve --cpu 16", accuracy_sources=ACCURACY_SOURCES)
    if not fz["lipdock_sha256"].startswith(LIP_SHA):
        raise SystemExit(f"LIPDock ikilisi beklenen değil: {fz['lipdock_sha256']}")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def _one(arm, ident, seed, base):
    import bench
    import kite_lipdock as KL
    from kite_judge import fast
    from kitedock import evalkit
    case = evalkit.load_case(ident)
    d = base / arm / ident
    d.mkdir(parents=True, exist_ok=True)
    if arm.startswith("vina"):
        cpu = 1 if arm == "vina_cpu1" else 16
        rc, wall, cpu_s = bench.child_cpu_seconds(fast.vina_command(case, seed, d / "poses.pdbqt", cpu), capture_output=True)
        return dict(arm=arm, id=ident, rc=rc, wall_s=round(wall, 3), cpu_s=round(cpu_s, 3))
    cmd = KL.command(case, seed, d / "poses.pdbqt", d / "summary.json", LIP_EXE)
    if arm == "lipdock_gnn":
        cmd += ["--run_gnn_gpu", "--gnn_out", KL.win(d / "gnn.json")]
    t0 = time.perf_counter()
    p = subprocess.run(ps_command(KL.win(LIP_EXE), cmd[1:]), capture_output=True, text=True, timeout=1800)
    wall = time.perf_counter() - t0
    rc, cpu_s = parse_ps(p.stdout)
    return dict(arm=arm, id=ident, rc=rc if rc is not None else -1, wall_s=round(wall, 3),
                cpu_s=round(cpu_s, 3) if cpu_s is not None else None, note=None if rc is not None else (p.stderr or p.stdout)[-300:])


def run(study):
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    base = WORK / study.name
    rows_path = study / "rows.jsonl"
    with open(rows_path, "a", encoding="utf-8") as fh:
        for arm in fz["arms"]:
            fh.write(json.dumps(dict(_one(arm, fz["warmup"], fz["seed"], base / "warmup"), warmup=True)) + "\n")
            for i in fz["ids"]:
                fh.write(json.dumps(_one(arm, i, fz["seed"], base)) + "\n")
                fh.flush()
    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(summarize(rows), indent=1))
    return rows


def _kj_bench(version):
    found = sorted((ROOT / "artifacts").glob(f"*_pkg_bench_{version}"))
    for d in found[::-1]:
        if (d / "analysis.json").exists():
            return d, json.loads((d / "analysis.json").read_text(encoding="utf-8"))
    return None, None


def accuracy():
    """Tune 372 vaka-tohum top-1 (<= 2 Å) betimleyici tablo; kaynak dosyaların değerleri olduğu gibi."""
    out = {}
    s2 = ROOT / ACCURACY_SOURCES["s2"]
    if s2.exists():
        a = json.loads(s2.read_text(encoding="utf-8"))["top1"]
        out.update({"vina": a.get("vina"), "kite_motor_a_h0": a.get("h0"), "kite_judge_h2": a.get("h2"),
                    "kite_judge_h1": a.get("h1"), "tavan_14_poz": a.get("oracle")})
    for key, label in (("lipdock", "lipdock_0.3.0"), ("lipdock_gnn", "lipdock_0.3.0_gnn")):
        p = ROOT / ACCURACY_SOURCES[key]
        if p.exists():
            a = json.loads(p.read_text(encoding="utf-8"))
            out[label] = dict(top1=a.get("top1"), wall=a.get("lipdock_wall_s", a.get("wall_s")), source=ACCURACY_SOURCES[key])
    found = sorted((ROOT / "artifacts").glob("*_pkg_b"))
    for d in found[::-1]:
        if (d / "analysis.json").exists():
            a = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
            out["kite_judge_rust_b_kapisi"] = dict(h0=a["t2"]["h0"], h2=a["t3"]["h2"], tavan=a["t3"]["oracle"], kapi_gecti=a["passed"],
                                                   study=str(d.relative_to(ROOT)))
            break
    return out


def analyze(study):
    study = Path(study)
    rows = [json.loads(l) for l in (study / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    kj = {}
    for v in ("1.0.0", "1.1.0", "1.1.1", "2.0.0"):
        d, a = _kj_bench(v)
        if a:
            kj[v] = dict(study=str(d.relative_to(ROOT)), wall16_median_s=a["wall"]["median_wall_s"], wall16_max_s=a["wall"]["max_wall_s"],
                         cpu1_median_core_s=a["cpu"]["median_cpu_s"], ligands_per_day_40core=a["ligands_per_day_40core"])
    out = dict(speed_tools=summarize(rows), speed_kite_judge=kj, accuracy_tune=accuracy(), analyzed_utc=_now().isoformat())
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("run").add_argument("--study", required=True)
    sub.add_parser("analyze").add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze()
        return 0
    if ns.cmd == "run":
        run(ns.study)
        return 0
    analyze(ns.study)
    return 0


if __name__ == "__main__":
    sys.exit(main())
