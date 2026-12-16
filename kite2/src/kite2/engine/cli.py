"""KITE2 komut satırı.

  python -m kite2.engine.cli dock --receptor R.pdb --box box.json --ligand query.sdf --config C.json \
      --seed 20261201 --out DIR
  python -m kite2.engine.cli screen --receptor R.pdb --box box.json --ligands LIGS.sdf|DIR --config C.json \
      --seed 20261201 --out DIR

Çıkış kodları: 0 başarılı, 2 girdi hatası, 3 geçerli örnek yok, 4 bellek taşması, 5 diğer. `result.json` her
durumda yazılır.
"""
import time

T0 = time.time()  # süreç içi başlangıç; içe aktarmalardan önce

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def _dock(a) -> int:
    from kite2.engine import dock
    from kite2.engine.config import load_config
    from kite2.engine.driver import EngineError
    from kite2.engine.inputs import CaseInputs

    out = Path(a.out)
    try:
        cfg = load_config(Path(a.config))
    except EngineError as e:
        out.mkdir(parents=True, exist_ok=True)
        from kite2.engine import writer
        writer.write_result(out, {"status": e.code, "error": str(e), "exit_code": 2})
        return 2
    inputs = CaseInputs(Path(a.receptor), Path(a.box), Path(a.ligand))
    for p in (inputs.receptor_pdb, inputs.box_json, inputs.query_sdf):
        if not p.is_file():
            out.mkdir(parents=True, exist_ok=True)
            from kite2.engine import writer
            writer.write_result(out, {"status": "E_INPUT_MISSING", "error": str(p), "exit_code": 2})
            return 2
    return dock.run_dock(inputs, cfg, a.seed, out, t0=T0, features=a.features)


def _screen(a) -> int:
    from kite2.engine import screen
    from kite2.engine.config import load_config

    return screen.run_screen(Path(a.receptor), Path(a.box), Path(a.ligands), load_config(Path(a.config)), a.seed,
                             Path(a.out), t0=T0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="kite2", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dock", help="tek görev")
    d.add_argument("--receptor", required=True)
    d.add_argument("--box", required=True)
    d.add_argument("--ligand", required=True)
    d.add_argument("--config", required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--features", action="store_true",
                   help="aday öznitelikleri: features.jsonl, candidates.sdf, trunk.npy (Plan 4 Görev 3)")
    s = sub.add_parser("screen", help="bir hedefe çok ligand (model bir kez yüklenir)")
    s.add_argument("--receptor", required=True)
    s.add_argument("--box", required=True)
    s.add_argument("--ligands", required=True, help="çok kayıtlı SDF ya da SDF klasörü")
    s.add_argument("--config", required=True)
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "dock":
        return _dock(a)
    if a.cmd == "screen":
        return _screen(a)
    return 5


if __name__ == "__main__":
    sys.exit(main())
