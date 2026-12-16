"""KITE2 dev koşularının değerlendirilmesi ve raporu (Plan 2 Görev 9; eval_venv).

Her `kite2_run.py` çıktısı (`rows.jsonl`) için görevler docking kollarıyla aynı yoldan değerlendirilir
(`kite2.eval.kite2_rows`), satırlar TSV'ye yazılır ve betimleyici rapor üretilir: başarı (≤ 2 Å ve PB), yalnız
≤ 2 Å, PB oranı, RMSD dağılımı, hata kodları, süzgeç ret nedenleri, sabitleme tanısı, süre ve aşama dökümü;
aynı vakalarda ve aynı tohumda Vina ve GNINA satırlarıyla eşleşik fark (yalnız betimleyici; küçük örnekten
üstünlük iddiası yazılmaz).

  pilot_report.py --runs RUN_A RUN_B --arms kite2_inpaint kite2_free --out DIR
"""
import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kite2.eval import compare  # noqa: E402
from kite2.eval.baselines import load_rows, success_pb  # noqa: E402

BASELINE = ROOT / "baselines/bench_f/results/tum_gorevler.tsv"
INPUTS = ROOT / "data/bench_f/inputs"


def _dist(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    return {"n": len(v), "median": round(st.median(v), 3), "p90": round(v[int(0.9 * (len(v) - 1))], 3),
            "min": round(v[0], 3), "max": round(v[-1], 3)}


def evaluate_run(run_dir: Path, arm: str, baseline: dict, pb) -> list:
    from kite2.eval.kite2_rows import evaluate

    meta = {}
    for (pdb, _arm, _seed), row in baseline.items():
        meta.setdefault(pdb, (row.stratum, row.primary_1478))
    out = []
    for line in (Path(run_dir) / "rows.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        stratum, primary = meta[r["pdb_id"]]
        row, wall = evaluate(r["pdb_id"], Path(r["run_dir"]), r["seed"], arm, INPUTS / r["pdb_id"], stratum, primary,
                             pb_checker=pb, wall_s=r["wall_s"])
        out.append((row, wall, r))
    return out


def summarize(evaluated: list, arm: str, baseline: dict) -> dict:
    rows = {(row.pdb_id, row.arm, row.seed): row for row, _, _ in evaluated}
    ids = sorted({row.pdb_id for row, _, _ in evaluated})
    seeds = tuple(sorted({row.seed for row, _, _ in evaluated}))
    timed = [r for _, _, r in evaluated if not r["no_input"]]
    stage = collections.defaultdict(list)
    filters, fixed = collections.Counter(), []
    for _, _, r in evaluated:
        for k, v in (r.get("timings_s") or {}).items():
            stage[k].append(v)
        res = json.loads((Path(r["run_dir"]) / "result.json").read_text(encoding="utf-8"))
        for s in res.get("samples", []):
            filters[s["filter"]] += 1
            if s.get("fixed_x0_rmsd") is not None:
                fixed.append(s["fixed_x0_rmsd"])
    ok = [row for row, _, _ in evaluated if row.status == "ok"]
    k2 = compare.case_values(rows, ids, arm, success_pb, seeds)
    report = {
        "arm": arm, "n_cases": len(ids), "seeds": list(seeds),
        "success_pb_rate": float(k2.mean()),
        "success_2a_rate": float(compare.case_values(rows, ids, arm, compare.success_2a, seeds).mean()),
        "pb_valid_rate_among_ok": round(sum(r.pb_valid for r in ok) / len(ok), 4) if ok else None,
        "status": dict(collections.Counter(row.status for row, _, _ in evaluated)),
        "rmsd": _dist([r.rmsd for r in ok]),
        "rmsd_le_1_2_5": [round(sum(r.rmsd <= t for r in ok if r.rmsd is not None) / len(ids), 4) for t in (1, 2, 5)],
        "filter_reasons_all_samples": dict(filters),
        "fixed_x0_rmsd_all_samples": _dist(fixed),
        "wall_s": _dist([r["wall_s"] for r in timed]),
        "wall_in_process_s": _dist([r.get("wall_s_in_process") for r in timed]),
        "stage_median_s": {k: round(st.median(v), 3) for k, v in stage.items()},
        "tokens": _dist([r.get("tokens") for r in timed]),
        "paired_same_seed": {},
    }
    for other in ("vina", "gnina"):
        b = compare.case_values(baseline, ids, other, success_pb, seeds)
        report["paired_same_seed"][f"{arm}-{other}"] = compare.paired_bootstrap(k2, b)
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if len(a.runs) != len(a.arms):
        raise SystemExit("E_ARGS: --runs ve --arms aynı uzunlukta olmalı")
    from kite2.eval.kite2_rows import write_tsv
    from kite2.eval.pb import PBChecker

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    baseline = load_rows(BASELINE)
    pb = PBChecker()
    reports, all_rows = {}, {}
    for run, arm in zip(a.runs, a.arms):
        ev = evaluate_run(Path(run), arm, baseline, pb)
        write_tsv(out / f"rows_{arm}.tsv", [(row, wall) for row, wall, _ in ev])
        reports[arm] = summarize(ev, arm, baseline)
        all_rows.update({(row.pdb_id, row.arm, row.seed): row for row, _, _ in ev})
    if len(a.arms) == 2:
        x, y = a.arms
        ids = sorted({k[0] for k in all_rows})
        seeds = tuple(sorted({k[2] for k in all_rows}))
        reports[f"{x}-{y}"] = compare.paired_bootstrap(compare.case_values(all_rows, ids, x, success_pb, seeds),
                                                       compare.case_values(all_rows, ids, y, success_pb, seeds))
    (out / "report.json").write_text(json.dumps(reports, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reports, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
