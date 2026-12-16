"""Plan 7 Görev 1 (DESIGN_E 4): hız ölçümü. Kapı değil, rapor; protokol koşudan önce dondurulur.

Ölçüm WSL'de doğal koşar (konteyner içi CPU zamanı ana makinede RUSAGE_CHILDREN'a görünmez). Kod kökü sürümün kendi
çalışma ağacıdır (ör. `git worktree add ~/kite_wsl/package/wt_1.0.0 kite-judge-v1.0.0`); üç sürüm aynı koşulda ölçülür.
Kipler: wall (`--threads 16`, tek ligand duvar süresi) ve cpu (`--threads 1`, vaka-tohum başına çekirdek-saniye: ana ve
alt süreçlerin kullanıcı ve sistem CPU zamanı). Her sürümde ilk vaka bir kez ısıtma için koşulur ve kaydedilmez (Numba).

Kullanım: bench.py freeze --version V --code-root DIR | run --study S | analyze --study S"""
import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SEED = 20260926
MODES = {"wall": 16, "cpu": 1}
WORK = Path.home() / "kite_wsl/package/bench"


def child_cpu_seconds(cmd, **kw):
    """(çıkış kodu, duvar s, alt süreç ağacının kullanıcı + sistem CPU s)."""
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    rc = subprocess.run(cmd, **kw).returncode
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    return rc, wall, (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)


def _git_label(code_root):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    for args in (["describe", "--tags", "--exact-match"], ["rev-parse", "--short", "HEAD"]):
        p = subprocess.run(["git", "-C", str(code_root), *args], capture_output=True, text=True, env=env)
        if p.returncode == 0:
            return p.stdout.strip()
    return None


def freeze(version, code_root, out_root=None):
    from kitedock import evalkit
    out_root = Path(out_root) if out_root else ROOT / "artifacts"
    study = out_root / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_pkg_bench_{version}"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_bench", design="docs/DESIGN_E_SPEED.md 4 (kapı değil, rapor)", version=version, code_root=str(Path(code_root).resolve()),
              code_label=_git_label(code_root), ids=sorted(evalkit.load_ids("tune"))[:10], seed=SEED, modes=dict(MODES),
              warmup="ilk vaka bir kez, kaydedilmez", created_utc=datetime.now(timezone.utc).isoformat())
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def _dock_cmd(code_root, prepared, out, threads):
    return [sys.executable, "-m", "kite_judge", "dock", "--prepared", str(prepared), "--out", str(out), "--seed", str(SEED),
            "--threads", str(threads), "--runtime", str(Path(code_root) / "package/runtime.wsl.json")]


def run(study):
    import prepared_from_pb1 as PFP
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    base = WORK / study.name
    env = dict(os.environ, PYTHONPATH=str(Path(fz["code_root"]) / "package"))
    for i in fz["ids"]:
        if not (base / "prepared" / i).exists():
            PFP.convert(i, base / "prepared" / i)
    child_cpu_seconds(_dock_cmd(fz["code_root"], base / "prepared" / fz["ids"][0], base / "warmup", 1), env=env,
                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with (study / "rows.jsonl").open("a", encoding="utf-8") as f:
        for mode, threads in fz["modes"].items():
            for i in fz["ids"]:
                rc, wall, cpu = child_cpu_seconds(_dock_cmd(fz["code_root"], base / "prepared" / i, base / mode / i, threads), env=env,
                                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                row = dict(id=i, mode=mode, threads=threads, rc=rc, wall_s=round(wall, 2), cpu_s=round(cpu, 2))
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(json.dumps(row), flush=True)


def analyze(study):
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (study / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = dict(version=fz.get("version"), n_failed=sum(r["rc"] not in (0,) for r in rows))
    for mode in fz["modes"]:
        rs = [r for r in rows if r["mode"] == mode]
        out[mode] = dict(n=len(rs), median_wall_s=statistics.median(r["wall_s"] for r in rs), max_wall_s=max(r["wall_s"] for r in rs),
                         median_cpu_s=statistics.median(r["cpu_s"] for r in rs))
    out["ligands_per_day_40core"] = round(40 * 86400 / out["cpu"]["median_cpu_s"])
    (study / "analysis.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--version", required=True)
    f.add_argument("--code-root", required=True)
    for n in ("run", "analyze"):
        sub.add_parser(n).add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.version, ns.code_root)
    elif ns.cmd == "run":
        run(ns.study)
    else:
        analyze(ns.study)


if __name__ == "__main__":
    main()
