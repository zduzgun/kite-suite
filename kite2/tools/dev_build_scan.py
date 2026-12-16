"""Dev vakalarında yalnız yapı kurma taraması (Plan 2 Görev 3 Adım 3; boltz_venv).

Çıkarım yok, kristal ligand okunmaz. Her vaka için hata kodu, bileşenler, serbest atomlar, belirteç tahmini ve
kurma süresi. `dev_build_scan.py --out artifacts/<damga>_dev_build_scan`
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import boltz_profile as bp
from kite2.engine import inputs, structure
from kite2.engine.driver import EngineError

SEED = 20261201


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from boltz.data.mol import load_canonicals

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    canonicals = load_canonicals(bp.CACHE / "mols")
    rows = []
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for pdb_id in bp.dev_ids():
            t = time.perf_counter()
            row = {"pdb_id": pdb_id}
            try:
                case = inputs.from_case_dir(bp.INPUTS / pdb_id)
                kt = structure.build_target(case, SEED, bp.CACHE / "mols", canonicals=canonicals)
                rep = kt.report
                row.update(status="ok", tokens=rep["total_tokens_estimate"], atoms=rep["total_atoms"],
                           protein_residues=rep["protein_residues"], chains=len(rep["protein_chains"]),
                           query_heavy_atoms=rep["query_heavy_atoms"], free_atoms=rep["free_template_atoms"],
                           dropped_pdb_atoms=rep["dropped_pdb_atoms"],
                           components_kept=[c["name"] for c in rep["components_kept"]],
                           components_dropped=[c["name"] for c in rep["components_dropped"]],
                           dropped_residues=rep["dropped_residues"])
            except EngineError as e:
                row.update(status=e.code, error=str(e)[:300])
            row["build_s"] = round(time.perf_counter() - t, 3)
            rows.append(row)
            f.write(json.dumps(row) + "\n")
    ok = [r for r in rows if r["status"] == "ok"]
    tokens = sorted(r["tokens"] for r in ok)
    summary = {
        "cases": len(rows),
        "status": collections.Counter(r["status"] for r in rows),
        "tokens_median": tokens[len(tokens) // 2] if tokens else None,
        "tokens_max": tokens[-1] if tokens else None,
        "tokens_over_900": sum(t > 900 for t in tokens),
        "query_heavy_max": max((r["query_heavy_atoms"] for r in ok), default=None),
        "cases_with_free_atoms": sum(r["free_atoms"] > 0 for r in ok),
        "cases_with_dropped_pdb_atoms": sum(r["dropped_pdb_atoms"] > 0 for r in ok),
        "components_kept": collections.Counter(c for r in ok for c in r["components_kept"]),
        "components_dropped": collections.Counter(c for r in ok for c in r["components_dropped"]),
        "cases_with_dropped_residues": sum(bool(r["dropped_residues"]) for r in ok),
        "build_s_median": sorted(r["build_s"] for r in ok)[len(ok) // 2] if ok else None,
        "build_s_max": max((r["build_s"] for r in ok), default=None),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
