"""Ara kapı (a) için tam sayı denetimi (Plan 4; kullanıcı kararı 22.10.2026, ADR-K2-11).

`dev_gate.py check` oranları kayan noktayla karşılaştırır; `kite2_v1` kapısında iki eşit oran (331/684) toplama
sırası farkıyla 1 ulp ayrıştı ve "kesin büyük" kuralı beraberlikte true verdi. Bu araç dondurulmuş `dev_gate.py`'ye
dokunmadan aynı girdilerle kapıyı yeniden uygular: (a) başarı sayıları tam sayı olarak karşılaştırılır (vaka x tohum
paydası iki kolda aynı; satırı olmayan görev başarısız); (b) ve dondurulmuş dosya denetimi `dev_gate.check`'ten
aynen alınır. Vina sayısının dondurmadaki oranla tutarlılığı denetlenir (`float(k / n)` bayt eşit olmalı).
Kapı kararı `pass_exact`tır; `dev_gate.py check` çıktısı yanında kayda geçer.

  dev_gate_exact.py --freeze DIR/protocol_freeze.json --rows R1.tsv R2.tsv R3.tsv --timing RUN/rows.jsonl
"""
import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import dev_gate  # noqa: E402
from kite2.eval import compare  # noqa: E402
from kite2.eval.baselines import load_rows, success_pb  # noqa: E402


def success_count(rows: dict, ids, arm: str) -> int:
    return sum(bool(rows.get((i, arm, s)) is not None and success_pb(rows[(i, arm, s)]))
               for i in ids for s in compare.SEEDS)


def check(freeze_path: Path, rows_paths: list[Path], timing_path: Path) -> dict:
    from kite2.eval.kite2_rows import read_tsv

    res = dev_gate.check(freeze_path, rows_paths, timing_path)
    doc = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    ids = dev_gate.dev_ids()
    n = len(ids) * len(compare.SEEDS)
    rows = {}
    for p in rows_paths:
        rows.update({key: row for key, (row, _) in read_tsv(p).items()})
    k = success_count(rows, ids, res["arm"])
    k_vina = success_count(load_rows(dev_gate.BASELINE), ids, "vina")
    if float(Fraction(k_vina, n)) != doc["vina_dev_rate"]:
        raise SystemExit(f"E_FREEZE_MISMATCH: vina {k_vina}/{n} dondurmadaki {doc['vina_dev_rate']} ile uyuşmuyor")
    out = dict(res, n_tasks=n, kite2_k=k, vina_k=k_vina, gate_a_float=res["gate_a"], gate_a_exact=k > k_vina)
    out["pass_exact"] = bool(out["gate_a_exact"] and res["gate_b"] and not res["frozen_files_changed"])
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--freeze", required=True)
    p.add_argument("--rows", nargs=3, required=True)
    p.add_argument("--timing", required=True)
    a = p.parse_args(argv)
    res = check(Path(a.freeze), [Path(x) for x in a.rows], Path(a.timing))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["pass_exact"] else 3


if __name__ == "__main__":
    sys.exit(main())
