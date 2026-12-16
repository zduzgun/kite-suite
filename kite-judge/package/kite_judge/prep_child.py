"""Hazırlık çocuğu (hazırlık ortamında koşar): tek vaka için dondurulmuş `kite_judge_prep.prepare_judge_case`.

Girdi `--src` klasöründe `<id>_protein.pdb` ve `<id>_ligand.sdf`. Çıktı `--folder` (yeni klasör) ve `result.json`.
Vaka hatası `result.json` içindedir; çıkış kodu 0. LIPDock modülleri `KITE_LIPDOCK_ROOT` altından (paket: vendor)."""
import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--ccd-cache", required=True)
    ns = ap.parse_args(argv)
    import kite_judge_prep as KP
    res = KP.prepare_judge_case(Path(ns.src), ns.id, Path(ns.folder), ccd_cache=Path(ns.ccd_cache))
    KP._write_result(Path(ns.folder), res)
    print(res["status"], res.get("stage"), res.get("reason", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
