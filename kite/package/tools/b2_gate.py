"""Plan 8 Görev 7b: B2 eşdeğerlik kapısı (DESIGN_E 3b; kullanıcı onayı 10.10.2026). Eşikler koşudan önce
`protocol_freeze.json`'a yazılır; sonuca göre değişmez. B kapısı (3) kalmış sayılır; B2 ayrı bir kapıdır.

Veri: tune 124 vaka x hiç kullanılmamış tohumlar 20261101 ile 20261106; iki kol (numba, rust) aynı paket hattında
(`kite-judge dock --engine <kol> --threads 4`, 6 eşzamanlı). Test kümesi açılmaz.
T1: B kapısındaki çekirdek eşdeğerliği raporu, aynı eşiklerle.
E1: H2 top-1 Rust eksi Numba, vaka eşlemeli (vaka başına tohum ortalaması) bootstrap %95 GA alt sınırı > -0,04.
E2: H0 top-1 için aynı, alt sınır > -0,04.   E3: tavan için aynı, alt sınır > -0,03.
E4: vaka-tohum başına d = numba_best - rust_best ortancası >= -0,5 (eksik -sonsuz).
Hata ve eksik paydada başarısız; passed = T1 ve E1 ile E4; analiz tek seferlik.
Kullanım (KITE kökünden, WSL): b2_gate.py freeze | run --study S --engine numba|rust | analyze --study S"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "tools", ROOT / "package", ROOT / "package/tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

import b_gate  # noqa: E402
import b_noise  # noqa: E402

SEEDS = (20261101, 20261102, 20261103, 20261104, 20261105, 20261106)
T1_DIR = ROOT / "artifacts/20261009T182233Z_b_t1"
WORK = Path.home() / "kite_wsl/package/b2_gate"
T = dict(e1_h2_ci_low_min=-0.04, e2_h0_ci_low_min=-0.04, e3_oracle_ci_low_min=-0.03, e4_d_median_min=-0.5,
         term_tol=1e-6, xyz_tol=1e-9, refine_tol=1e-6, decode_match_min=0.999)
BOOT_N, BOOT_SEED = 10000, 20261004


def _now():
    return datetime.now(timezone.utc)


def t1_ok(t1, th):
    return bool(t1.get("passed_ab")
                and all(r["max_abs"] <= th["term_tol"] for r in t1.get("terms", []))
                and all(r["max_abs"] <= th["xyz_tol"] for r in t1.get("build", []))
                and all(r["n_evals_equal"] == r["n"] and r["hit_equal"] == r["n"] and r["max_abs_score"] <= th["refine_tol"]
                        and r["max_abs_x"] <= th["refine_tol"] for r in t1.get("refine", []))
                and all(r["code_match"] >= th["decode_match_min"] for r in t1.get("decode", [])))


def freeze(out_root=None, t1_dir=T1_DIR):
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    assert not set(SEEDS) & ({int(s) for s in TUNE_SEEDS} | set(b_noise.NEW_SEEDS))
    t1 = json.loads((Path(t1_dir) / "t1.json").read_text(encoding="utf-8"))
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_pkg_b2"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_b2", design="docs/DESIGN_E_SPEED.md 3b", plan="docs/PLAN8_SPEED_B.md Görev 7b",
              created_utc=_now().isoformat(), thresholds=T, ids=ids, seeds=list(SEEDS), n_case_seeds=len(ids) * len(SEEDS),
              t1_report=str(Path(t1_dir)), t1=t1,
              run=dict(threads=b_noise.THREADS, parallel=b_noise.PARALLEL, runtime="package/runtime.wsl.json", engines=["numba", "rust"]),
              boot=dict(n=BOOT_N, seed=BOOT_SEED), success_A=b_gate.SUCCESS_A,
              rules="hata ve eksik paydada başarısız; d için eksik -sonsuz; passed = T1 ve E1-E4; analiz tek seferlik")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def run(study, engine):
    import prepared_from_pb1
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if (study / "analysis.json").exists():
        raise SystemExit("analiz yapılmış; koşu kapalı")
    base = WORK / study.name
    for i in fz["ids"]:
        if not (base / "prepared" / i / "prep.json").exists():
            prepared_from_pb1.convert(i, base / "prepared" / i)
    rows_path = study / f"rows_{engine}.jsonl"
    done = {(r["id"], r["seed"]) for r in b_gate._jsonl(rows_path)} if rows_path.exists() else set()
    todo = [(i, s) for i in fz["ids"] for s in fz["seeds"] if (i, s) not in done]
    with open(rows_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(fz["run"]["parallel"]) as ex:
        for row in ex.map(lambda t: b_noise._row(base, t[0], t[1], engine), todo):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    rows = b_gate._jsonl(rows_path)
    print(json.dumps(dict(engine=engine, n=len(rows), n_rc0=sum(r["rc"] == 0 for r in rows))))
    return rows


def analyze(study):
    import kite_dev as KD
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    ids, seeds, th = fz["ids"], fz["seeds"], fz["thresholds"]
    N = b_noise._load_rows(study / "rows_numba.jsonl")
    R = b_noise._load_rows(study / "rows_rust.jsonl")
    AN, rn = b_gate.rates(N, ids, seeds)
    AR, rr = b_gate.rates(R, ids, seeds)
    ci = {}
    for m in ("h0", "h2", "oracle"):
        diff = AR[m].mean(axis=1).astype(float) - AN[m].mean(axis=1).astype(float)
        ci[m] = dict(diff=float(diff.mean()), ci95=KD._boot_ci(diff, fz["boot"]["n"], fz["boot"]["seed"]))
    d = []
    for i in ids:
        for s in seeds:
            nb, rb = (N.get((i, s)) or {}).get("best"), (R.get((i, s)) or {}).get("best")
            d.append(nb - rb if nb is not None and rb is not None else -np.inf)
    d_med = float(np.median(d))
    e = dict(t1=t1_ok(fz["t1"], th),
             e1=ci["h2"]["ci95"][0] > th["e1_h2_ci_low_min"], e2=ci["h0"]["ci95"][0] > th["e2_h0_ci_low_min"],
             e3=ci["oracle"]["ci95"][0] > th["e3_oracle_ci_low_min"], e4=d_med >= th["e4_d_median_min"])
    out = dict(passed=bool(all(e.values())), checks={k: bool(v) for k, v in e.items()}, diffs=ci, d_median=d_med,
               rates=dict(numba=rn, rust=rr),
               counts={k: dict(n_rows=len(v), n_missing=sum((i, s) not in v for i in ids for s in seeds),
                               n_rc_nonzero=sum(1 for r in v.values() if r.get("rc", 0) != 0)) for k, v in (("numba", N), ("rust", R))},
               analyzed_utc=_now().isoformat())
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("--study", required=True)
    r.add_argument("--engine", choices=("numba", "rust"), required=True)
    sub.add_parser("analyze").add_argument("--study", required=True)
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze()
        return 0
    if ns.cmd == "run":
        rows = run(ns.study, ns.engine)
        return 0 if rows and all(x["rc"] == 0 for x in rows) else 4
    return 0 if analyze(ns.study)["passed"] else 4


if __name__ == "__main__":
    sys.exit(main())
