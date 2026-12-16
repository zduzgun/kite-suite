"""Plan 8 Görev 1b: Numba önbelleği düzeltmesinin kapısı (kite-judge 1.1.1). Eşikler koşudan önce dondurulur.

(a) 124 tune vakası, tohum 20260926: kite-judge:1.1.1 `dock --threads 16`, sırayla, yeni ve kalıcı bir önbellek
    birimiyle; çıktılar A1 kapısındaki kite-judge:1.1.0 `--threads 16` çıktılarıyla `a1_gate.judge_identity` ölçütüne
    göre birebir (KITE ve Vina poz dosyaları bayt düzeyinde, 34 öznitelikte fark 0, order aynı, çıkış 0 ve 0).
(b) 1.1.1 imajının R0 ve R1 raporları geçti.
Süreler (ilk vaka soğuk önbellek, sonrakiler sıcak) ölçümdür, kapı değildir.

Kullanım (KITE kökünden, WSL): cache_gate.py freeze | run --study S | analyze --study S --r0 D --r1 D"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package", ROOT / "package/tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import a1_gate  # noqa: E402

SEED = 20260926
VERSION, REF_VERSION, THREADS = "1.1.1", "1.1.0", 16
REF_DIR = Path.home() / "kite_wsl/package/a1/20261009T082630Z_pkg_a1/identity"
WORK = Path.home() / "kite_wsl/package/cache_gate"
CACHE_MOUNT = "/home/kite/.cache/kite-judge"
THRESHOLDS = dict(
    a="124/124 tune vakası, tohum 20260926; 1.1.1 --threads 16 (kalıcı önbellek birimi, sırayla) ile A1 kapısındaki 1.1.0 "
      "--threads 16 çıktıları: KITE ve Vina poz dosyaları bayt düzeyinde aynı, 34 öznitelikte fark 0, order aynı, çıkış 0 ve 0",
    b="1.1.1 imajı için R0 selftest.json passed ve R1 analysis.json passed")


def _now():
    return datetime.now(timezone.utc)


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def freeze(out_root=None):
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_pkg_cache_gate"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_cache_gate", plan="docs/PLAN8_SPEED_B.md Görev 1b", created_utc=_now().isoformat(),
              thresholds=THRESHOLDS, seed=SEED, ids=ids, threads=THREADS, version=VERSION,
              reference=dict(version=REF_VERSION, dir=str(REF_DIR / REF_VERSION), study="artifacts/20261009T082630Z_pkg_a1"),
              image=a1_gate._image(VERSION), cache_volume=f"kj-cache-{study.name.lower()}")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def run(study):
    study = Path(study)
    fz = _read(study / "protocol_freeze.json")
    base = WORK / study.name
    (base / VERSION).mkdir(parents=True, exist_ok=True)
    (base / "logs").mkdir(exist_ok=True)
    prepared = REF_DIR / "prepared"
    done = set()
    rows_path = study / "runs.jsonl"
    if rows_path.exists():
        done = {json.loads(l)["id"] for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    with open(rows_path, "a", encoding="utf-8") as fh:
        for i in fz["ids"]:
            if i in done:
                continue
            t0 = time.perf_counter()
            cmd = ["docker", "run", "--rm", "--network", "none", "-v", f"{prepared}:/prep:ro", "-v", f"{base / VERSION}:/out",
                   "-v", f"{fz['cache_volume']}:{CACHE_MOUNT}", f"kite-judge:{VERSION}", "dock", "--prepared", f"/prep/{i}",
                   "--out", f"/out/{i}", "--seed", str(fz["seed"]), "--threads", str(fz["threads"])]
            p = subprocess.run(cmd, capture_output=True, text=True)
            (base / "logs" / f"{i}.log").write_text((p.stdout or "") + (p.stderr or ""), encoding="utf-8")
            fh.write(json.dumps(dict(id=i, rc=p.returncode, wall_s=round(time.perf_counter() - t0, 3))) + "\n")
            fh.flush()
    out = a1_gate.judge_identity(REF_DIR / REF_VERSION, base / VERSION, fz["ids"])
    out.update(reference=str(REF_DIR / REF_VERSION), new=str(base / VERSION))
    (study / "identity.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=out["passed"], n=out["n"], n_identical=out["n_identical"])))
    return out


def analyze(study, r0_dir, r1_dir):
    """Tek seferlik. passed = identity 124/124 (kimlik listesi tam) ve R0 ve R1 geçti."""
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = _read(study / "protocol_freeze.json")
    idn = _read(study / "identity.json") if (study / "identity.json").exists() else dict(passed=False, n=0, n_identical=0)
    ids_ok = sorted(r["id"] for r in idn.get("per_case", [])) == sorted(fz["ids"])
    a_ok = bool(idn.get("passed")) and ids_ok
    r0_ok = (Path(r0_dir) / "selftest.json").exists() and bool(_read(Path(r0_dir) / "selftest.json").get("passed"))
    r1_ok = (Path(r1_dir) / "analysis.json").exists() and bool(_read(Path(r1_dir) / "analysis.json").get("passed"))
    timing = {}
    if (study / "runs.jsonl").exists():
        w = [json.loads(l)["wall_s"] for l in (study / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if w:
            rest = sorted(w[1:])
            timing = dict(first_s=w[0], median_rest_s=rest[len(rest) // 2] if rest else None, max_rest_s=max(rest) if rest else None)
    out = dict(passed=a_ok and r0_ok and r1_ok, a=dict(passed=a_ok, ids_complete=ids_ok, n=idn.get("n", 0),
                                                         n_identical=idn.get("n_identical", 0)),
               b=dict(r0=str(r0_dir), r0_passed=r0_ok, r1=str(r1_dir), r1_passed=r1_ok), timing=timing,
               thresholds=fz["thresholds"], analyzed_utc=_now().isoformat())
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("passed", "a", "b", "timing")}, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    sub.add_parser("run").add_argument("--study", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--study", required=True)
    a.add_argument("--r0", required=True)
    a.add_argument("--r1", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze()
        return 0
    if ns.cmd == "run":
        return 0 if run(ns.study)["passed"] else 4
    return 0 if analyze(ns.study, ns.r0, ns.r1)["passed"] else 4


if __name__ == "__main__":
    sys.exit(main())
