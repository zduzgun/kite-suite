"""Plan 8 gürültü tanısından sonra hat denetimi (kullanıcı onayı 10.10.2026; kapı değil).

Soru: paket hattı (`kite-judge dock --engine numba`) eski tune tohumlarında (20260926-28) araştırma hattının kayıtlarını
(K3 `run.json` kesin skorları, Kapı S2 `picks.jsonl`) yeniden üretiyor mu? Gürültü tanısında Numba yeni tohumlarla
H2 0,559 verdi, başvuru 0,613. Bu denetim farkın (a) tohuma özgü iyimserlikten mi (b) hat farkından mı geldiğini ayırır.
Koşu: 124 tune vakası x 3 eski tohum, `--engine numba --threads 4`, 6 eşzamanlı. Test kümesi açılmaz.
Vaka-tohum başına bileşenler: best (KITE en iyi kesin skor; tolerans 1e-6), h0, vina, h2, oracle (RMSD; tolerans 1e-4 Å).
Eksik, hata ya da bir tarafta None olan değer eşleşmez sayılır.
Önceden dondurulan yorum kuralı:
  hat_ayni: beş bileşenin her birinde eşleşme oranı >= 0,99 VE paket oranları H0, H2, tavan başvurudan en çok 0,0005 farklı.
  hat_farkli: diğer her durum; hangi bileşenin ayrıştığı ayrıca raporlanır (ilk ayrışan bileşen sırası best, h0, vina, h2).
Kullanım (KITE kökünden, WSL): b_pipe.py freeze | run --study S | analyze --study S"""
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

import b_gate  # noqa: E402
import b_noise  # noqa: E402

WORK = Path.home() / "kite_wsl/package/b_pipe"
TOL = dict(best=1e-6, h0=1e-4, vina=1e-4, h2=1e-4, oracle=1e-4)
MATCH_MIN, RATE_TOL = 0.99, 0.0005
COMPONENTS = ("best", "h0", "vina", "h2", "oracle")


def _now():
    return datetime.now(timezone.utc)


def reference(ids, seeds):
    ref = b_gate.reference(ids, seeds)
    picks = {(r["id"], int(r["seed"])): r for r in b_gate._jsonl(b_gate.REF_PICKS)}
    return {k: dict(best=v["best_exact"], h0=v["h0"], vina=picks.get(k, {}).get("vina"), h2=v["h2"], oracle=v["oracle"])
            for k, v in ref.items()}


def same(a, b, tol):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def compare(ref, rows, ids, seeds, tol=TOL):
    keys = [(i, int(s)) for i in ids for s in seeds]
    match = {c: [same(ref[k].get(c), (rows.get(k) or {}).get(c), tol[c]) for k in keys] for c in COMPONENTS}
    frac = {c: sum(v) / len(keys) for c, v in match.items()}
    first = {}
    for n, k in enumerate(keys):
        for c in ("best", "h0", "vina", "h2"):
            if not match[c][n]:
                first[c] = first.get(c, 0) + 1
                break
    mism = [dict(id=k[0], seed=k[1], **{c: [ref[k].get(c), (rows.get(k) or {}).get(c)] for c in COMPONENTS})
            for n, k in enumerate(keys) if not all(match[c][n] for c in COMPONENTS)]
    flips = {c: sum(b_gate.ok(ref[k].get(c)) != b_gate.ok((rows.get(k) or {}).get(c)) for k in keys) for c in ("h0", "h2", "oracle")}
    return frac, first, mism, flips


def verdict(frac, ref_rates, pkg_rates, match_min=MATCH_MIN, rate_tol=RATE_TOL):
    ok = all(frac[c] >= match_min for c in COMPONENTS) and all(abs(pkg_rates[m] - ref_rates[m]) <= rate_tol for m in ("h0", "h2", "oracle"))
    return "hat_ayni" if ok else "hat_farkli"


def freeze(out_root=None):
    from kite_judge_common import TUNE_SEEDS
    from kitedock import evalkit
    ids = sorted(evalkit.load_ids("tune"))
    study = Path(out_root or ROOT / "artifacts") / f"{_now().strftime('%Y%m%dT%H%M%SZ')}_pkg_b_pipe"
    study.mkdir(parents=True, exist_ok=False)
    fz = dict(kind="pkg_b_pipe", plan="Plan 8 hat denetimi (kapı değil); kullanıcı onayı 10.10.2026",
              created_utc=_now().isoformat(), ids=ids, seeds=[int(s) for s in TUNE_SEEDS],
              reference=dict(picks=str(b_gate.REF_PICKS.relative_to(ROOT)), k3_runs=str(b_gate.K3_RUNS.relative_to(ROOT))),
              run=dict(engine="numba", threads=b_noise.THREADS, parallel=b_noise.PARALLEL, runtime="package/runtime.wsl.json"),
              tol=TOL, match_min=MATCH_MIN, rate_tol=RATE_TOL, success_A=b_gate.SUCCESS_A,
              rules=dict(hat_ayni="her bileşende eşleşme >= match_min VE H0, H2, tavan oranları başvurudan <= rate_tol",
                         hat_farkli="diğer", eksik="eşleşmez", analiz="tek seferlik; kapı değil"))
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(study)
    return study


def run(study):
    import prepared_from_pb1
    study = Path(study)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if (study / "analysis.json").exists():
        raise SystemExit("analiz yapılmış; koşu kapalı")
    base = WORK / study.name
    for i in fz["ids"]:
        if not (base / "prepared" / i / "prep.json").exists():
            prepared_from_pb1.convert(i, base / "prepared" / i)
    rows_path = study / "rows.jsonl"
    done = {(r["id"], r["seed"]) for r in b_gate._jsonl(rows_path)} if rows_path.exists() else set()
    todo = [(i, s) for i in fz["ids"] for s in fz["seeds"] if (i, s) not in done]
    with open(rows_path, "a", encoding="utf-8") as fh, ThreadPoolExecutor(fz["run"]["parallel"]) as ex:
        for row in ex.map(lambda t: b_noise._row(base, t[0], t[1], "numba"), todo):
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    rows = b_gate._jsonl(rows_path)
    print(json.dumps(dict(n=len(rows), n_rc0=sum(r["rc"] == 0 for r in rows))))
    return rows


def analyze(study):
    study = Path(study)
    if (study / "analysis.json").exists():
        raise SystemExit("analysis.json var; analiz tek seferlik")
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    ids, seeds = fz["ids"], fz["seeds"]
    ref = reference(ids, seeds)
    rows = b_noise._load_rows(study / "rows.jsonl")
    _, ref_rates = b_gate.rates(ref, ids, seeds)
    _, pkg_rates = b_gate.rates(rows, ids, seeds)
    frac, first, mism, flips = compare(ref, rows, ids, seeds, fz["tol"])
    out = dict(verdict=verdict(frac, ref_rates, pkg_rates, fz["match_min"], fz["rate_tol"]), is_gate=False,
               match_frac=frac, first_divergence=first, success_flips=flips, ref_rates=ref_rates, pkg_rates=pkg_rates,
               n_mismatch=len(mism), mismatches=mism[:40], n_missing=sum((i, int(s)) not in rows for i in ids for s in seeds),
               n_rc_nonzero=sum(1 for r in rows.values() if r.get("rc", 0) != 0), analyzed_utc=_now().isoformat())
    (study / "analysis.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "mismatches"}, indent=1, ensure_ascii=False))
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
        rows = run(ns.study)
        return 0 if rows and all(x["rc"] == 0 for x in rows) else 4
    analyze(ns.study)
    return 0


if __name__ == "__main__":
    sys.exit(main())
