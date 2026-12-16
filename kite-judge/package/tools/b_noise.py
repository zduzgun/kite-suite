"""Plan 8 B kapısı sonrası gürültü tanısı (kullanıcı onayı 10.10.2026: D1 + D2 + D3). Kapı değildir; B kapısı kalmış
sayılır, eşikleri değişmez. Yeni bir kapı ancak yeni ve önceden dondurulmuş bir tasarımla açılır.

Soru: Rust ile Numba arasındaki ~-0,03 top-1 farkı, aynı motorun farklı tohumlarla koşulmasından beklenen oynaklıktan
büyük mü? Yalnız tune vakaları (124); test kümesi açılmaz.
Kümeler (her biri 124 vaka x 3 tohum; hata ve eksik paydada başarısız):
  NR: Numba başvurusu, eski tohumlar (Kapı S2 picks ve K3; b_gate.reference).
  RG: Rust, eski tohumlar (B kapısı koşusu rows.jsonl).
  NN: Numba, yeni tohumlar (paket hattı: kite-judge dock --engine numba --threads 4, 6 eşzamanlı).  [D2]
  RN: Rust, yeni tohumlar (aynı koşul, --engine rust).                                               [D3]
Ölçütler: H0, H2, tavan (başarı RMSD <= 2 Å). Her karşılaştırma X eksi Y için: oran farkı, vaka eşlemeli bootstrap
%95 GA (BOOT_N 10000, BOOT_SEED 20261004) ve vaka içi permütasyon testi (her vakada 6 sonuç etiketleri karıştırılır;
PERM_N 10000, PERM_SEED 20261010; iki yönlü p = (1 + #|null| >= |gözlenen|) / (1 + PERM_N)).
Karşılaştırmalar: D1 RG-NR; D2 NN-NR; D3 RN-RG ve RN-NN; betimleyici olarak birleşik (RG+RN) - (NR+NN).
Önceden dondurulan yorum kuralı:
  gurultuyle_uyumlu: D1'de H0 ve H2 için p >= 0,05 VE D2 H2 GA'sı RG-NR H2 farkını (B kapısı t3.diff) içeriyor.
  sistematik_fark_isareti: D1'de H0 ya da H2 için p < 0,05 VE p < 0,05 olan her ölçütte RN-NN farkı < 0.
  belirsiz: diğer her durum.
Kullanım (KITE kökünden, WSL): b_noise.py freeze | run --study S --engine numba|rust | analyze --study S"""
import argparse
import json
import os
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

import b_gate  # noqa: E402

NEW_SEEDS = (20261010, 20261011, 20261012)
GATE_STUDY = ROOT / "artifacts/20261009T191547Z_pkg_b"
WORK = Path.home() / "kite_wsl/package/b_noise"
THREADS, PARALLEL = 4, 6
BOOT_N, BOOT_SEED = 10000, 20261004
PERM_N, PERM_SEED = 10000, 20261010
P_ALPHA = 0.05
METRICS = ("h0", "h2", "oracle")
COMPARISONS = dict(d1_rg_nr=("RG", "NR"), d2_nn_nr=("NN", "NR"), d3_rn_rg=("RN", "RG"), d3_rn_nn=("RN", "NN"))


def _now():
    return datetime.now(timezone.utc)


def perm_test(X, Y, n, seed):
    """X, Y: (vaka, tohum) bool matrisleri. İstatistik mean(X) - mean(Y); vaka içi etiket karıştırma."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    Z = np.concatenate([X, Y], axis=1)
    k = X.shape[1]
    obs = float(X.mean() - Y.mean())
    rng = np.random.default_rng(seed)
    null = np.empty(n)
    for j in range(n):
        idx = np.argsort(rng.random(Z.shape), axis=1)
        P = np.take_along_axis(Z, idx, axis=1)
        null[j] = P[:, :k].mean() - P[:, k:].mean()
    p = (1 + int(np.sum(np.abs(null) >= abs(obs) - 1e-12))) / (1 + n)
    return obs, float(p)


def compare(X, Y, boot_n=BOOT_N, boot_seed=BOOT_SEED, perm_n=PERM_N, perm_seed=PERM_SEED):
    import kite_dev as KD
    diff = np.asarray(X, float).mean(axis=1) - np.asarray(Y, float).mean(axis=1)
    obs, p = perm_test(X, Y, perm_n, perm_seed)
    return dict(diff=obs, ci95=KD._boot_ci(diff, boot_n, boot_seed), p_perm=p)


def interpret(res, gate_h2_diff, alpha=P_ALPHA):
    d1, d2, rn_nn = res["d1_rg_nr"], res["d2_nn_nr"], res["d3_rn_nn"]
    lo, hi = d2["h2"]["ci95"]
    sig = [m for m in ("h0", "h2") if d1[m]["p_perm"] < alpha]
    if not sig and lo <= gate_h2_diff <= hi:
        return "gurultuyle_uyumlu"
    if sig and all(rn_nn[m]["diff"] < 0 for m in sig):
        return "sistematik_fark_isareti"
    return "belirsiz"


def freeze(out_root=None):
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    assert not set(NEW_SEEDS) & {int(s) for s in TUNE_SEEDS}
    gate = json.loads((GATE_STUDY / "analysis.json").read_text(encoding="utf-8"))
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_pkg_b_noise"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_b_noise", plan="Plan 8 B kapısı sonrası tanı (kapı değil); kullanıcı onayı 10.10.2026 D1+D2+D3",
              created_utc=_now().isoformat(), ids=ids, ref_seeds=[int(s) for s in TUNE_SEEDS], new_seeds=list(NEW_SEEDS),
              gate_study=str(GATE_STUDY.relative_to(ROOT)), gate_h2_diff=gate["t3"]["diff"],
              run=dict(threads=THREADS, parallel=PARALLEL, runtime="package/runtime.wsl.json", engines=["numba", "rust"]),
              boot=dict(n=BOOT_N, seed=BOOT_SEED), perm=dict(n=PERM_N, seed=PERM_SEED), alpha=P_ALPHA,
              success_A=b_gate.SUCCESS_A, comparisons={k: list(v) for k, v in COMPARISONS.items()},
              rules=dict(gurultuyle_uyumlu="D1 H0 ve H2 p >= alpha VE D2 H2 GA gate_h2_diff'i içeriyor",
                         sistematik_fark_isareti="D1 H0 ya da H2 p < alpha VE anlamlı her ölçütte RN-NN farkı < 0",
                         belirsiz="diğer", hata="hata ve eksik paydada başarısız", analiz="tek seferlik; kapı değil"))
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def _row(base, ident, seed, engine):
    out = base / engine / f"{ident}_s{seed}"
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "kite_judge", "dock", "--prepared", str(base / "prepared" / ident), "--out", str(out),
                        "--seed", str(seed), "--threads", str(THREADS), "--engine", engine, "--runtime",
                        str(ROOT / "package/runtime.wsl.json")], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "package")))
    row = dict(id=ident, seed=int(seed), engine_req=engine, rc=p.returncode, wall_s=round(time.perf_counter() - t0, 2),
               h0=None, h2=None, oracle=None, vina=None, best=None, engine=None)
    try:
        r = json.loads((out / "dock_result.json").read_text(encoding="utf-8"))
        poses, order = r.get("poses") or [], r.get("order") or []
        row["engine"] = r.get("engine")
        k1 = [q for q in poses if q["src"] == "kite" and q["rank"] == 1]
        v1 = [q for q in poses if q["src"] == "vina" and q["rank"] == 1]
        row["h0"] = k1[0]["rmsd_ref"] if k1 else None
        row["vina"] = v1[0]["rmsd_ref"] if v1 else None
        row["h2"] = poses[order[0]]["rmsd_ref"] if order else None
        rms = [q["rmsd_ref"] for q in poses if q.get("rmsd_ref") is not None]
        row["oracle"] = min(rms) if rms else None
        kr = json.loads((out / "_ws/run/kite/run.json").read_text(encoding="utf-8"))
        row["best"] = float(kr["poses"][0]["exact"]) if kr.get("poses") else None
    except (OSError, ValueError, KeyError, IndexError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    return row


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
    todo = [(i, s) for i in fz["ids"] for s in fz["new_seeds"] if (i, s) not in done]
    with open(rows_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(fz["run"]["parallel"]) as ex:
        for row in ex.map(lambda t: _row(base, t[0], t[1], engine), todo):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    rows = b_gate._jsonl(rows_path)
    print(json.dumps(dict(engine=engine, n=len(rows), n_rc0=sum(r["rc"] == 0 for r in rows))))
    return rows


def _load_rows(path):
    out = {}
    if Path(path).exists():
        for r in b_gate._jsonl(path):
            out[(r["id"], int(r["seed"]))] = r
    return out


def analyze(study):
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    ids, rs, ns = fz["ids"], fz["ref_seeds"], fz["new_seeds"]
    src = dict(NR=(b_gate.reference(ids, rs), rs), RG=(_load_rows(ROOT / fz["gate_study"] / "rows.jsonl"), rs),
               NN=(_load_rows(study / "rows_numba.jsonl"), ns), RN=(_load_rows(study / "rows_rust.jsonl"), ns))
    M, per_seed, counts = {}, {}, {}
    for k, (rows, seeds) in src.items():
        A, rates = b_gate.rates(rows, ids, seeds)
        M[k] = A
        per_seed[k] = {m: [float(A[m][:, j].mean()) for j in range(len(seeds))] for m in METRICS}
        per_seed[k]["overall"] = rates
        counts[k] = dict(n_missing=sum((i, s) not in rows for i in ids for s in seeds),
                         n_rc_nonzero=sum(1 for r in rows.values() if r.get("rc", 0) != 0))
    b, pm = fz["boot"], fz["perm"]
    res = {name: {m: compare(M[x][m], M[y][m], b["n"], b["seed"], pm["n"], pm["seed"]) for m in METRICS}
           for name, (x, y) in fz["comparisons"].items()}
    pooled = {m: compare(np.concatenate([M["RG"][m], M["RN"][m]], 1), np.concatenate([M["NR"][m], M["NN"][m]], 1),
                         b["n"], b["seed"], pm["n"], pm["seed"]) for m in METRICS}
    out = dict(verdict=interpret(res, fz["gate_h2_diff"], fz["alpha"]), is_gate=False, comparisons=res,
               pooled_rust_minus_numba=pooled, rates=per_seed, counts=counts, gate_h2_diff=fz["gate_h2_diff"],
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
    analyze(ns.study)
    return 0


if __name__ == "__main__":
    sys.exit(main())
