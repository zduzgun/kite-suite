"""Hızlandırılmış üçgen çekirdekleri denetimi (Plan 2 Görev 10 Adım 4; boltz_venv, GPU). Betimleyici.

Pilot vakalarının ilk 10'u (girdisi olanlar), `pilot_v0_inpaint`, tohum 20261201. Aynı süreçte önce çekirdeksiz,
sonra çekirdekli model (`fastload.load_fast(use_kernels=...)`) ile `dock.run_dock`. Karşılaştırma iki tahmin
arasında, kristalsiz: top-1 örnek indeksi, top-1 ligand koordinat farkı (reseptör çerçevesi, atom sırası aynı),
süzgeç sonuçlarının uyumu, aşama süreleri. Benimseme kararı Plan 3'teki ayar seçimine bırakılır.

  kernels_check.py --ids PILOT/ids.txt --out artifacts/<damga>_kernels_check
"""
import argparse
import gc
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

import boltz_profile as bp

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261201
N = 10


def top1_xyz(run: Path):
    from rdkit import Chem
    poses = run / "poses.sdf"
    if not poses.is_file():
        return None
    mol = next(iter(Chem.SDMolSupplier(str(poses), removeHs=False)))
    return mol.GetConformer().GetPositions()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=str(ROOT / "configs/pilot_v0_inpaint.json"))
    a = p.parse_args(argv)
    import torch
    from boltz.data.mol import load_canonicals

    from kite2.engine import dock, fastload, inputs
    from kite2.engine.config import load_config

    ids = [i for i in Path(a.ids).read_text().split() if (bp.INPUTS / i / inputs.QUERY_NAME).is_file()][:N]
    assert set(ids) <= set(bp.dev_ids())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    work = bp.ENVROOT / "work" / out.name
    cfg = load_config(Path(a.config))
    canon = load_canonicals(dock.MOL_DIR)
    results = {}
    for kernels in (False, True):
        model = fastload.load_fast(settings=cfg.inference_settings(), use_kernels=kernels)
        for i in ids:
            d = work / ("kernels" if kernels else "plain") / i
            rc = dock.run_dock(inputs.from_case_dir(bp.INPUTS / i), cfg, SEED, d, model=model, canonicals=canon)
            results[(kernels, i)] = (rc, json.loads((d / "result.json").read_text()), d)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    rows = []
    for i in ids:
        (rc0, r0, d0), (rc1, r1, d1) = results[(False, i)], results[(True, i)]
        x0, x1 = top1_xyz(d0), top1_xyz(d1)
        diff = None if x0 is None or x1 is None else float(np.abs(x0 - x1).max())
        rmsd = None if x0 is None or x1 is None else float(np.sqrt(((x0 - x1) ** 2).sum(1).mean()))
        rows.append({"pdb_id": i, "status": [r0["status"], r1["status"]],
                     "top1_sample": [r0.get("top1_sample"), r1.get("top1_sample")],
                     "filters": [[s["filter"] for s in r.get("samples", [])] for r in (r0, r1)],
                     "top1_max_abs_diff_A": diff, "top1_rmsd_between_A": rmsd,
                     "predict_s": [r0.get("timings_s", {}).get("predict"), r1.get("timings_s", {}).get("predict")],
                     "tokens": (r0.get("crop") or {}).get("tokens_after")})
        print(json.dumps(rows[-1]), flush=True)
    both = [r for r in rows if None not in r["predict_s"]]
    summary = {
        "n": len(rows), "config": a.config, "seed": SEED,
        "status_agree": sum(r["status"][0] == r["status"][1] for r in rows),
        "top1_sample_agree": sum(r["top1_sample"][0] == r["top1_sample"][1] for r in rows),
        "filters_agree": sum(r["filters"][0] == r["filters"][1] for r in rows),
        "top1_rmsd_between_A": [r["top1_rmsd_between_A"] for r in rows],
        "predict_median_s_plain": st.median(r["predict_s"][0] for r in both) if both else None,
        "predict_median_s_kernels": st.median(r["predict_s"][1] for r in both) if both else None,
    }
    (out / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
