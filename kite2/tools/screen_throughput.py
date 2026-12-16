"""Tarama kipi verim ölçümü (Plan 2 Görev 7 Adım 3; boltz_venv). Betimleyici; kapı değil, poz kalitesi bakılmaz.

Hedef 9PSQ (reseptör ve kutu); ligandlar dev vakalarından `random.Random(20261021).sample(..., 50)` ile seçilen
`query.sdf` dosyaları (yalnız teknik yük). `screen_throughput.py --out artifacts/<damga>_screen_throughput`
"""
import argparse
import json
import os
import random
import shutil
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import boltz_profile as bp
from kite2.engine import inputs, screen

ROOT = Path(__file__).resolve().parents[1]
TARGET = "9PSQ"
N = 50
SAMPLE_SEED = 20261021
SEED = 20261201


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=str(ROOT / "configs/pilot_v0_inpaint.json"))
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    work = bp.ENVROOT / "work" / out.name
    ligs = work / "ligands"
    ligs.mkdir(parents=True)
    pool = sorted(i for i in bp.dev_ids() if (bp.INPUTS / i / inputs.QUERY_NAME).is_file())
    chosen = sorted(random.Random(SAMPLE_SEED).sample(pool, N))
    for i in chosen:
        shutil.copy(bp.INPUTS / i / inputs.QUERY_NAME, ligs / f"{i}.sdf")
    (out / "ligands.txt").write_text("\n".join(chosen) + "\n", encoding="utf-8")
    case = bp.INPUTS / TARGET
    cmd = [sys.executable, "-m", "kite2.engine.cli", "screen", "--receptor", str(case / inputs.RECEPTOR_NAME),
           "--box", str(case / inputs.BOX_NAME), "--ligands", str(ligs), "--config", a.config,
           "--seed", str(SEED), "--out", str(work / "screen")]
    t = time.time()
    rc = subprocess.run(cmd, env=dict(os.environ, **bp.CHILD_ENV)).returncode
    total = time.time() - t
    rows = [json.loads(x) for x in (work / "screen" / screen.SUMMARY).read_text().splitlines()]
    shutil.copy(work / "screen" / screen.SUMMARY, out / screen.SUMMARY)
    lig = [r for r in rows if r.get("event") == "ligand"]
    walls = [r["wall_s"] for r in lig]
    header = rows[0]
    summary = {
        "target": TARGET, "ligands": len(lig), "config": a.config, "exit_code": rc,
        "process_total_s": round(total, 2), "setup_s": header.get("setup_s"),
        "ligands_per_hour": round(3600 * len(lig) / total, 1) if total > 0 else None,
        "per_ligand_median_s": round(st.median(walls), 2) if walls else None,
        "first_ligand_s": walls[0] if walls else None,
        "rest_median_s": round(st.median(walls[1:]), 2) if len(walls) > 1 else None,
        "status": {s: sum(r["status"] == s for r in lig) for s in sorted({r["status"] for r in lig})},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
