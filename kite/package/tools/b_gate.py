"""Plan 8 Görev 7: B kapısı (DESIGN_E 3). Eşikler koşudan önce `protocol_freeze.json`'a yazılır; sonuca göre değişmez.

T1: Rust ve Numba çekirdek eşdeğerliği (`b_t1.py t1` raporu): 11 terim farkı <= 1e-6, poz kurma <= 1e-9 Å, tek cila
    adımı aynı (değerlendirme sayısı ve bütçe aynı, skor ve x farkı <= 1e-6), çözme kodu eşleşmesi >= 0,999.
T2 (motor davranışı, tune 124 x 3): KITE'nin kendi top-1'i (H0) 0,446 +- 0,03; vaka-tohum başına en iyi kesin skor farkı
    d = numba_best - rust_best (kesin skor küçük daha iyi; d < 0 Rust kötü) ortancası >= -0,5.
T3 (hakem, tune 124 x 3, tam akış): H2 top-1 >= 0,613 - 0,02; H2 Rust eksi Numba vaka eşlemeli bootstrap %95 GA alt
    sınırı > -0,04 (BOOT_N 10000, BOOT_SEED 20261004); tavan 0,825 +- 0,03.
Numba başvurusu: Kapı S2 `picks.jsonl` (H0, H2, tavan RMSD'leri) ve K3 koşularının `run.json` kesin skorları; analiz
önce başvurunun 0,446, 0,613, 0,825'i yeniden verdiğini denetler. Hata ve eksik paydada başarısızdır.
Koşu: `kite-judge dock --engine rust --threads 4`, 6 eşzamanlı (Vina `--cpu 4`; A1 (a) Vina çıktısının çekirdek
sayısından bağımsız olduğunu gösterdi; zaman aşımı riski düşük tutulur).

Kullanım (KITE kökünden, WSL): b_gate.py freeze --t1 DIR | run --study S | analyze --study S"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package", ROOT / "package/tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

SUCCESS_A = 2.0
BOOT_N, BOOT_SEED = 10000, 20261004
REF_PICKS = ROOT / "artifacts/20261008T133725Z_judge_eval_full/picks.jsonl"
K3_RUNS = ROOT / "artifacts/20261004T202817Z_k3/runs"
WORK = Path.home() / "kite_wsl/package/b_gate"
THREADS, PARALLEL = 4, 6
T = dict(h0_ref=0.446, h0_tol=0.03, d_median_min=-0.5, h2_ref=0.613, h2_drop=0.02, ci_low_min=-0.04,
         oracle_ref=0.825, oracle_tol=0.03, term_tol=1e-6, xyz_tol=1e-9, refine_tol=1e-6, decode_match_min=0.999)


def _now():
    return datetime.now(timezone.utc)


def _read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def ok(v):
    return v is not None and v <= SUCCESS_A


def reference(ids, seeds):
    """Numba başvurusu: (id, seed) -> dict(h0, h2, oracle RMSD, best_exact)."""
    picks = {(r["id"], int(r["seed"])): r for r in _jsonl(REF_PICKS)}
    out = {}
    for i in ids:
        for s in seeds:
            p = picks.get((i, int(s)), {})
            rj = K3_RUNS / i / f"s{s}" / "run.json"
            best = None
            if rj.exists():
                poses = _read(rj).get("poses") or []
                best = float(poses[0]["exact"]) if poses and poses[0].get("exact") is not None else None
            out[(i, int(s))] = dict(h0=p.get("h0"), h2=p.get("h2"), oracle=p.get("oracle"), best_exact=best)
    return out


def rates(rows, ids, seeds):
    A = {a: np.array([[ok((rows.get((i, s)) or {}).get(a)) for s in seeds] for i in ids]) for a in ("h0", "h2", "oracle")}
    return A, {a: float(A[a].mean()) for a in A}


def freeze(t1_dir, out_root=None):
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    t1 = _read(Path(t1_dir) / "t1.json")
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_pkg_b"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_b", design="docs/DESIGN_E_SPEED.md 3", plan="docs/PLAN8_SPEED_B.md Görev 7",
              created_utc=_now().isoformat(), thresholds=T, ids=ids, seeds=[int(s) for s in TUNE_SEEDS],
              n_case_seeds=len(ids) * len(TUNE_SEEDS), t1_report=str(Path(t1_dir)), t1=t1,
              reference=dict(picks=str(REF_PICKS.relative_to(ROOT)), k3_runs=str(K3_RUNS.relative_to(ROOT))),
              run=dict(engine="rust", threads=THREADS, parallel=PARALLEL, runtime="package/runtime.wsl.json"),
              boot=dict(n=BOOT_N, seed=BOOT_SEED), success_A=SUCCESS_A,
              rules="hata ve eksik paydada başarısız; d için eksik -sonsuz; analiz tek seferlik")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def _row(base, ident, seed):
    out = base / "out" / f"{ident}_s{seed}"
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "kite_judge", "dock", "--prepared", str(base / "prepared" / ident), "--out", str(out),
                        "--seed", str(seed), "--threads", str(THREADS), "--engine", "rust", "--runtime",
                        str(ROOT / "package/runtime.wsl.json")], capture_output=True, text=True, cwd=ROOT,
                       env=dict(__import__("os").environ, PYTHONPATH=str(ROOT / "package")))
    row = dict(id=ident, seed=int(seed), rc=p.returncode, wall_s=round(time.perf_counter() - t0, 2), h0=None, h2=None,
               oracle=None, vina=None, rust_best=None, engine=None)
    try:
        r = _read(out / "dock_result.json")
        poses, order = r.get("poses") or [], r.get("order") or []
        row["engine"] = r.get("engine")
        k1 = [q for q in poses if q["src"] == "kite" and q["rank"] == 1]
        v1 = [q for q in poses if q["src"] == "vina" and q["rank"] == 1]
        row["h0"] = k1[0]["rmsd_ref"] if k1 else None
        row["vina"] = v1[0]["rmsd_ref"] if v1 else None
        row["h2"] = poses[order[0]]["rmsd_ref"] if order else None
        rms = [q["rmsd_ref"] for q in poses if q.get("rmsd_ref") is not None]
        row["oracle"] = min(rms) if rms else None
        kr = _read(out / "_ws/run/kite/run.json")
        row["rust_best"] = float(kr["poses"][0]["exact"]) if kr.get("poses") else None
    except (OSError, ValueError, KeyError, IndexError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def run(study):
    import prepared_from_pb1
    study = Path(study)
    fz = _read(study / "protocol_freeze.json")
    base = WORK / study.name
    for i in fz["ids"]:
        if not (base / "prepared" / i / "prep.json").exists():
            prepared_from_pb1.convert(i, base / "prepared" / i)
    rows_path = study / "rows.jsonl"
    done = {(r["id"], r["seed"]) for r in _jsonl(rows_path)} if rows_path.exists() else set()
    todo = [(i, s) for i in fz["ids"] for s in fz["seeds"] if (i, s) not in done]
    with open(rows_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(fz["run"]["parallel"]) as ex:
        for row in ex.map(lambda t: _row(base, *t), todo):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    rows = _jsonl(rows_path)
    print(json.dumps(dict(n=len(rows), n_rc0=sum(r["rc"] == 0 for r in rows))))
    return rows


def analyze(study):
    import kite_dev as KD
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = _read(study / "protocol_freeze.json")
    ids, seeds, th = fz["ids"], fz["seeds"], fz["thresholds"]
    t1 = fz["t1"]
    t1_ok = (bool(t1.get("passed_ab"))
             and all(r["max_abs"] <= th["term_tol"] for r in t1["terms"]) and all(r["max_abs"] <= th["xyz_tol"] for r in t1["build"])
             and all(r["n_evals_equal"] == r["n"] and r["hit_equal"] == r["n"] and r["max_abs_score"] <= th["refine_tol"]
                     and r["max_abs_x"] <= th["refine_tol"] for r in t1["refine"])
             and all(r["code_match"] >= th["decode_match_min"] for r in t1["decode"]))
    ref = reference(ids, seeds)
    _, ref_rates = rates(ref, ids, seeds)
    ref_ok = (abs(ref_rates["h0"] - th["h0_ref"]) < 0.0005 and abs(ref_rates["h2"] - th["h2_ref"]) < 0.0005
              and abs(ref_rates["oracle"] - th["oracle_ref"]) < 0.0005)
    rows = {}
    if (study / "rows.jsonl").exists():
        for r in _jsonl(study / "rows.jsonl"):
            rows[(r["id"], int(r["seed"]))] = r
    A, rs = rates(rows, ids, seeds)
    d = []
    for i in ids:
        for s in seeds:
            nb, rb = ref[(i, s)]["best_exact"], (rows.get((i, s)) or {}).get("rust_best")
            d.append(nb - rb if nb is not None and rb is not None else -np.inf)
    d_med = float(np.median(d))
    R, _ = rates(ref, ids, seeds)
    diff = A["h2"].mean(axis=1).astype(float) - R["h2"].mean(axis=1).astype(float)
    ci = KD._boot_ci(diff, fz["boot"]["n"], fz["boot"]["seed"])
    t2 = dict(h0=rs["h0"], h0_ok=abs(rs["h0"] - th["h0_ref"]) <= th["h0_tol"], d_median=d_med, d_ok=d_med >= th["d_median_min"])
    t3 = dict(h2=rs["h2"], h2_ok=rs["h2"] >= th["h2_ref"] - th["h2_drop"], diff=float(diff.mean()), ci95=ci,
              ci_ok=ci[0] > th["ci_low_min"], oracle=rs["oracle"], oracle_ok=abs(rs["oracle"] - th["oracle_ref"]) <= th["oracle_tol"])
    n_missing = sum((i, s) not in rows for i in ids for s in seeds)
    n_bad = sum(1 for r in rows.values() if r.get("rc") != 0)
    out = dict(passed=bool(t1_ok and ref_ok and t2["h0_ok"] and t2["d_ok"] and t3["h2_ok"] and t3["ci_ok"] and t3["oracle_ok"]),
               t1_ok=bool(t1_ok), reference=dict(ok=bool(ref_ok), rates=ref_rates), t2=t2, t3=t3, n_rows=len(rows),
               n_missing=n_missing, n_rc_nonzero=n_bad, analyzed_utc=_now().isoformat())
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=bool) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=bool))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").add_argument("--t1", required=True)
    sub.add_parser("run").add_argument("--study", required=True)
    sub.add_parser("analyze").add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.t1)
        return 0
    if ns.cmd == "run":
        rows = run(ns.study)
        return 0 if rows and all(r["rc"] == 0 for r in rows) else 4
    return 0 if analyze(ns.study)["passed"] else 4


if __name__ == "__main__":
    sys.exit(main())
