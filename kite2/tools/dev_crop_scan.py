"""Dev vakalarında kurma, kırpma ve öznitelik taraması (Plan 2 Görev 4 Adım 3; boltz_venv, CPU).

Çıkarım yok, kristal ligand okunmaz. Varsayılan `EngineConfig` (kaynak `AffinityCropper` değerleri).
`dev_crop_scan.py --out artifacts/<damga>_dev_crop_scan`
"""
import argparse
import collections
import json
import statistics as st
import sys
import time
from pathlib import Path

import boltz_profile as bp
from kite2.engine import crop, featurize, inputs, structure
from kite2.engine.config import EngineConfig
from kite2.engine.driver import EngineError

SEED = 20261201


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from boltz.data.mol import load_canonicals

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = EngineConfig()
    mols_dir = bp.CACHE / "mols"
    canonicals = load_canonicals(mols_dir)
    rows = []
    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for pdb_id in bp.dev_ids():
            row = {"pdb_id": pdb_id}
            t0 = time.perf_counter()
            try:
                case = inputs.from_case_dir(bp.INPUTS / pdb_id)
                kt = structure.build_target(case, SEED, mols_dir, canonicals=canonicals)
                t1 = time.perf_counter()
                cropped, rep = crop.pocket_crop(kt, inputs.load_box(case.box_json), cfg)
                t2 = time.perf_counter()
                feats = featurize.featurize(cropped, SEED, featurize.molecules_for(cropped, canonicals, mols_dir))
                t3 = time.perf_counter()
                row.update(status="ok", **rep, fixed_atoms=int(feats.fixed_mask.sum()),
                           atom_pad=int(feats.fixed_mask.shape[1]), build_s=round(t1 - t0, 3),
                           crop_s=round(t2 - t1, 3), featurize_s=round(t3 - t2, 3))
            except EngineError as e:
                row.update(status=e.code, error=str(e)[:300])
            rows.append(row)
            f.write(json.dumps(row) + "\n")
    ok = [r for r in rows if r["status"] == "ok"]

    def dist(key):
        v = sorted(r[key] for r in ok)
        return {"median": st.median(v), "p90": v[int(0.9 * (len(v) - 1))], "max": v[-1], "min": v[0]} if v else None

    summary = {
        "cases": len(rows),
        "config": cfg.__dict__,
        "status": collections.Counter(r["status"] for r in rows),
        "tokens_before": dist("tokens_before"),
        "tokens_after": dist("tokens_after"),
        "protein_tokens_after": dist("protein_tokens_after"),
        "atoms_after": dist("atoms_after"),
        "max_selected_box_dist_A": dist("max_selected_box_dist_A"),
        "hit_protein_limit": sum(r["protein_tokens_after"] >= cfg.crop_max_tokens_protein for r in ok),
        "near_token_limit": sum(r["tokens_after"] > cfg.crop_max_tokens - cfg.crop_neighborhood for r in ok),
        "uncropped": sum(r["tokens_after"] == r["tokens_before"] for r in ok),
        "cases_with_components_in_crop": sum(bool(r["components_after"]) for r in ok),
        "build_s": dist("build_s"),
        "crop_s": dist("crop_s"),
        "featurize_s": dist("featurize_s"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
