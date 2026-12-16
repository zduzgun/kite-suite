"""DESIGN_F F3: iki aşamalı, tek seferlik analiz (docs/DESIGN_F_BENCHMARK.md bölüm 5 ve 6; değişiklik kaydı 4).

Bu betik hiçbir F2 sonucu görülmeden yazıldı ve test edildi; SHA256'sı `freeze` ile dondurulur.
Aşama A: docking kolları (P1, P2 ve ikincilleri) -> analysis_A.json. Aşama B: Boltz-2 (P3 ve ikincilleri) -> analysis_B.json.
Her aşama bir kez koşar; çıktı varsa reddeder. B, A dosyasına dokunmaz, yalnız SHA256'sını kaydeder.

Kurallar:
- Başarı: seçilen pozun RMSD'si <= 2,0 Å. Satırı olmayan, durumu "ok" olmayan ya da RMSD'si boş olan vaka-tohum başarısızdır
  (hazırlık hatası, zaman aşımı, eksik çıktı: hepsi paydada).
- Payda: F0 seçimi eksi G1 dışlamaları (DESIGN_F 3, değişiklik kaydı 3). Başka hiçbir dışlama yok.
- Vaka başına tohum ortalaması; vaka eşlemeli fark; bootstrap %95 GA (yüzdelik), BOOT_N 10000, BOOT_SEED 20261004
  (`kite_dev._boot_ci` ile aynı algoritma).
- P1: "Vina'yı geçer" yalnız H2 eksi Vina GA alt sınırı > 0 ise.
- P2, P3: üç olasılık: geçer (alt sınır > 0), altında (üst sınır < 0), ayırt edilemez (diğer). Eşdeğerlik iddiası yok.
- Girdi satırı (`rows.jsonl`): {"pdb_id", "arm", "seed", "status", "rmsd", "pb_valid", "score"}; status "ok" ya da hata kodu.
"""
import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "docs/DESIGN_F_BENCHMARK.md"

SUCCESS_A = 2.0
SEEDS = (20261201, 20261202, 20261203)
BOOT_N, BOOT_SEED = 10000, 20261004
AFFINITY_MIN_N = 20
AFFINITY_TYPES = ("Kd", "Ki")
STAGE_ARMS = {"A": ("h2", "h1", "h0", "vina", "gnina", "gnina_pool", "ceiling"), "B": ("boltz2",)}
ALL_ARMS = STAGE_ARMS["A"] + STAGE_ARMS["B"]
# (ad, a, b, ifade türü, ifadeler: (alt sınır > 0, üst sınır < 0, diğer))
PRIMARY = {"A": (("P1", "h2", "vina", "two", ("Vina'yı geçer", None, "Vina'yı geçtiği gösterilemedi")),
                 ("P2", "h2", "gnina", "three", ("GNINA'yı geçer", "GNINA'nın altında", "ayırt edilemez"))),
           "B": (("P3", "h2", "boltz2", "three", ("Boltz-2'yi geçer", "Boltz-2'nin altında", "ayırt edilemez")),)}
SECONDARY_DIFFS = {"A": (("gnina_pool", "gnina"),), "B": ()}
TASK_NOTE = {"A": None,
             "B": "Görev farkı: Boltz-2 cebi bilmeden tahmin eder, docking kolları cebi bilir; eşdeğer görev iddiası yapılmaz (DESIGN_F 4)."}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boot_ci(diff, n_boot=BOOT_N, seed=BOOT_SEED):
    """kite_dev._boot_ci ile aynı: vaka yeniden örnekleme, ortalamaların %2,5 ve %97,5 yüzdelikleri."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def statement(kind, lo, hi, texts):
    better, worse, other = texts
    if lo > 0:
        return better
    if kind == "three" and hi < 0:
        return worse
    return other


def load_cases(cases_path, exclude_path):
    rows = [json.loads(l) for l in Path(cases_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    excl = set(Path(exclude_path).read_text(encoding="utf-8").split()) if exclude_path else set()
    by_id = {r["pdb_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("vaka kümesinde yinelenen pdb_id")
    unknown = excl - set(by_id)
    if unknown:
        raise ValueError(f"dışlama listesinde kümede olmayan kimlik: {sorted(unknown)}")
    ids = sorted(set(by_id) - excl)
    return ids, by_id, sorted(excl)


def load_sensitivity(path):
    """Kapsam şartsız katmanlar: {pdb_id: stratum} sözlüğü ya da F1 `sensitivity_records.json` listesi
    (her kayıtta pdb_id ve stratum_c0)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {r["pdb_id"]: r["stratum_c0"] for r in data}
    return dict(data)


def load_rows(rows_path, ids, arms):
    """(pdb_id, arm, seed) -> satır; yalnız verilen kollar. Bilinmeyen kol, küme dışı kimlik, yinelenen anahtar: hata."""
    idset, out = set(ids), {}
    for n, line in enumerate(Path(rows_path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["arm"] not in ALL_ARMS:
            raise ValueError(f"satır {n}: bilinmeyen kol {r['arm']!r}")
        if r["arm"] not in arms:
            continue
        if r["pdb_id"] not in idset:
            raise ValueError(f"satır {n}: payda dışı kimlik {r['pdb_id']!r}")
        if int(r["seed"]) not in SEEDS:
            raise ValueError(f"satır {n}: bilinmeyen tohum {r['seed']!r}")
        key = (r["pdb_id"], r["arm"], int(r["seed"]))
        if key in out:
            raise ValueError(f"satır {n}: yinelenen anahtar {key}")
        out[key] = r
    return out


def is_success(r):
    if r is None or r.get("status") != "ok" or r.get("rmsd") is None:
        return False
    v = float(r["rmsd"])
    return math.isfinite(v) and v <= SUCCESS_A


def success_matrix(rows, ids, arm):
    return np.array([[is_success(rows.get((i, arm, s))) for s in SEEDS] for i in ids], dtype=bool)


def pb_matrix(rows, ids, arm):
    return np.array([[bool((rows.get((i, arm, s)) or {}).get("pb_valid") is True) for s in SEEDS] for i in ids], dtype=bool)


def paired(A, B):
    diff = A.mean(axis=1).astype(float) - B.mean(axis=1).astype(float)
    lo, hi = boot_ci(diff) if len(diff) else [float("nan"), float("nan")]
    x, y = A.ravel(), B.ravel()
    return dict(n_cases=int(len(diff)), diff=round(float(diff.mean()), 5) if len(diff) else None,
                ci95=[round(lo, 5), round(hi, 5)], only_a=int((x & ~y).sum()), only_b=int((y & ~x).sum())), lo, hi


def rankdata(x):
    """Ortalama sıra (eşitlikte ortalama), 1'den başlar."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def affinity_p(case):
    """Kd/Ki, aynı ligand, nM; ortanca; p = 9 - log10(nM). Yoksa None."""
    vals = [float(a["value"]) for a in case.get("binding_affinity") or []
            if a.get("type") in AFFINITY_TYPES and a.get("comp_id") == case.get("component_id")
            and a.get("unit") == "nM" and a.get("value") is not None and float(a["value"]) > 0]
    return 9.0 - math.log10(float(np.median(vals))) if vals else None


def affinity_block(rows, ids, by_id, arms):
    pk = {i: affinity_p(by_id[i]) for i in ids}
    sub = [i for i in ids if pk[i] is not None]
    out = dict(n_with_affinity=len(sub), min_n=AFFINITY_MIN_N, types=list(AFFINITY_TYPES), per_arm={})
    for arm in arms:
        pairs = []
        for i in sub:
            sc = [float(r["score"]) for s in SEEDS for r in [rows.get((i, arm, s))]
                  if r is not None and r.get("status") == "ok" and r.get("score") is not None]
            if sc:
                pairs.append((float(np.mean(sc)), pk[i]))
        n = len(pairs)
        rho = spearman([p[0] for p in pairs], [p[1] for p in pairs]) if n >= AFFINITY_MIN_N else None
        out["per_arm"][arm] = dict(n=n, spearman=None if rho is None else round(rho, 4),
                                   computed=bool(n >= AFFINITY_MIN_N),
                                   note=None if n >= AFFINITY_MIN_N else "n < 20: hesaplanmadı (DESIGN_F 5)")
    return out


def summarize(stage, rows, ids, by_id, strata_sens=None):
    arms = STAGE_ARMS[stage]
    need = arms + (("h2",) if stage == "B" else ())
    M = {a: success_matrix(rows, ids, a) for a in need}
    out = dict(stage=stage, n_cases=len(ids), seeds=list(SEEDS), success_A=SUCCESS_A,
               n_rows={a: int(sum(1 for k in rows if k[1] == a)) for a in arms},
               n_missing={a: int(len(ids) * len(SEEDS) - sum(1 for k in rows if k[1] == a)) for a in arms},
               n_not_ok={a: int(sum(1 for k, r in rows.items() if k[1] == a and r.get("status") != "ok")) for a in arms},
               rate={a: round(float(M[a].mean()), 5) for a in need}, primary={}, secondary={}, task_note=TASK_NOTE[stage])
    for name, a, b, kind, other in PRIMARY[stage]:
        res, lo, hi = paired(M[a], M[b])
        res.update(arms=[a, b], statement=statement(kind, lo, hi, other))
        out["primary"][name] = res
    for a, b in SECONDARY_DIFFS[stage]:
        out["secondary"][f"{a}-{b}"] = paired(M[a], M[b])[0]
    # Katmanlar: birincil tanım (F0 stratum) ve duyarlılık (kapsam şartsız), her biri için birincil farklar.
    defs = {"primary_cov0.5": {i: by_id[i].get("stratum") for i in ids}}
    if strata_sens is not None:
        defs["sensitivity_cov0"] = {i: strata_sens.get(i) for i in ids}
    strata = {}
    for dname, m in defs.items():
        strata[dname] = {}
        for st in sorted({v for v in m.values() if v is not None}):
            idx = np.array([m[i] == st for i in ids])
            block = dict(n_cases=int(idx.sum()))
            for name, a, b, kind, other in PRIMARY[stage]:
                res, lo, hi = paired(M[a][idx], M[b][idx])
                res.update(statement=statement(kind, lo, hi, other))
                block[name] = res
            strata[dname][st] = block
        missing = sum(1 for i in ids if m[i] is None)
        if missing:
            strata[dname]["_missing_stratum"] = missing
    out["secondary"]["strata"] = strata
    pb_arms = tuple(a for a in arms if a != "ceiling")
    out["secondary"]["pb_valid"] = {a: dict(rate=round(float(pb_matrix(rows, ids, a).mean()), 5),
                                            success_and_pb_valid=round(float((M[a] & pb_matrix(rows, ids, a)).mean()), 5))
                                    for a in pb_arms}
    if stage == "A":
        out["secondary"]["ceiling_rate"] = out["rate"]["ceiling"]
    out["secondary"]["affinity"] = affinity_block(rows, ids, by_id, pb_arms)
    return out


def freeze(cases, exclude, strata_sens=None, study=None):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    study = Path(study) if study else ROOT / "artifacts" / f"{stamp}_bench_f3"
    study.mkdir(parents=True, exist_ok=False)
    ids, _, excl = load_cases(cases, exclude)
    fz = dict(kind="bench_f3", created_utc=datetime.now(timezone.utc).isoformat(),
              tool=str(Path(__file__).resolve()), tool_sha256=sha256_file(Path(__file__).resolve()),
              design_sha256=sha256_file(DESIGN) if DESIGN.exists() else None,
              cases=str(Path(cases).resolve()), cases_sha256=sha256_file(cases),
              exclude=str(Path(exclude).resolve()) if exclude else None, exclude_ids=excl,
              strata_sensitivity=str(Path(strata_sens).resolve()) if strata_sens else None,
              strata_sensitivity_sha256=sha256_file(strata_sens) if strata_sens else None,
              n_cases=len(ids), ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
              constants=dict(SUCCESS_A=SUCCESS_A, SEEDS=list(SEEDS), BOOT_N=BOOT_N, BOOT_SEED=BOOT_SEED,
                             AFFINITY_MIN_N=AFFINITY_MIN_N, AFFINITY_TYPES=list(AFFINITY_TYPES),
                             STAGE_ARMS={k: list(v) for k, v in STAGE_ARMS.items()}),
              rules="iki aşama, her biri tek seferlik; eksik/hata paydada başarısız; P1 iki, P2 ve P3 üç olasılıklı ifade")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def analyze(study, stage, rows_path):
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    out_path = study / f"analysis_{stage}.json"
    if out_path.exists():
        raise RuntimeError(f"{out_path.name} zaten var: aşama tek seferliktir")
    if fz["tool_sha256"] != sha256_file(Path(__file__).resolve()):
        raise RuntimeError("betik dondurmadan sonra değişti")
    if fz["design_sha256"] != (sha256_file(DESIGN) if DESIGN.exists() else None):
        raise RuntimeError("DESIGN_F dondurmadan sonra değişti")
    if fz["cases_sha256"] != sha256_file(fz["cases"]):
        raise RuntimeError("vaka kümesi dondurmadan sonra değişti")
    ids, by_id, _ = load_cases(fz["cases"], fz["exclude"])
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != fz["ids_sha256"]:
        raise RuntimeError("payda kimlikleri değişti")
    sens = None
    if fz["strata_sensitivity"]:
        if sha256_file(fz["strata_sensitivity"]) != fz["strata_sensitivity_sha256"]:
            raise RuntimeError("duyarlılık katman dosyası değişti")
        sens = load_sensitivity(fz["strata_sensitivity"])
    arms = STAGE_ARMS[stage] + (("h2",) if stage == "B" else ())
    rows = load_rows(rows_path, ids, arms)
    res = summarize(stage, rows, ids, by_id, sens)
    res.update(created_utc=datetime.now(timezone.utc).isoformat(), rows=str(Path(rows_path).resolve()),
               rows_sha256=sha256_file(rows_path), freeze_sha256=sha256_file(study / "protocol_freeze.json"))
    if stage == "B":
        a = study / "analysis_A.json"
        res["analysis_A_sha256"] = sha256_file(a) if a.exists() else None
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ANALYSIS", stage, out_path)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--cases", required=True)
    f.add_argument("--exclude", required=True)
    f.add_argument("--strata-sensitivity")
    a = sub.add_parser("analyze")
    a.add_argument("--study", required=True)
    a.add_argument("--stage", choices=("A", "B"), required=True)
    a.add_argument("--rows", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        freeze(args.cases, args.exclude, args.strata_sensitivity)
    else:
        analyze(args.study, args.stage, args.rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
