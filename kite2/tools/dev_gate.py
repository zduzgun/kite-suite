"""Ara kapı (DESIGN bölüm 7 aşama 5) dondurması ve uygulanması (eval_venv).

Kapı, seçilen son ayar için geliştirme diliminde (228 vaka):
  (a) Başarı (RMSD ≤ 2 Å ve PoseBusters geçerli; vaka değeri üç tohumun ortalaması; oran vaka ortalaması;
      girdisi ya da satırı olmayan vaka başarısız) Vina'nın aynı vakalardaki nokta tahmininden YÜKSEK.
      Vina değeri dondurmada `tum_gorevler.tsv` `vina` satırlarından hesaplanır ve sayı olarak yazılır.
  (b) Görev başına uçtan uca süre ortancası < 30 s; dizüstü, `tools/kite2_run.py` düzeni, tohum 20261201;
      girdisi olmayan vakalar zamanlamaya girmez; zaman aşımı ve hata veren görevler süreleriyle girer.
Eşikler sonuca bakılarak değiştirilmez. Geçilmezse nihai kümeye geçilmez; durulur ve kullanıcıyla tartışılır.

  dev_gate.py freeze --out artifacts/<damga>_dev_gate
  dev_gate.py check --freeze DIR/protocol_freeze.json --rows R1.tsv R2.tsv R3.tsv --timing RUN/rows.jsonl
"""
import argparse
import hashlib
import json
import statistics as st
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kite2.eval import compare  # noqa: E402
from kite2.eval.baselines import load_rows, success_pb  # noqa: E402

DEV_IDS = ROOT / "splits/dev_ids.txt"
BASELINE = ROOT / "baselines/bench_f/results/tum_gorevler.tsv"
SPEED_LIMIT_S = 30.0
TIMING_SEED = 20261201
FROZEN_FILES = ("tools/dev_gate.py", "tools/kite2_run.py", "tools/pilot_report.py", "src/kite2/eval/compare.py",
                "src/kite2/eval/kite2_rows.py", "src/kite2/eval/rmsd.py", "src/kite2/eval/pb.py",
                "src/kite2/eval/baselines.py", "src/legacy_eval/evalkit.py", "src/legacy_eval/f3_mapping.py",
                "src/legacy_eval/errors.py", "splits/dev_ids.txt", "baselines/bench_f/results/tum_gorevler.tsv")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dev_ids() -> list[str]:
    return DEV_IDS.read_text(encoding="utf-8").split()


def baseline_rates(ids: list[str]) -> dict:
    rows = load_rows(BASELINE)
    return {arm: float(compare.case_values(rows, ids, arm, success_pb).mean())
            for arm in ("vina", "gnina", "gnina_pool", "h2", "h0")}


def freeze(out: Path) -> dict:
    ids = dev_ids()
    rates = baseline_rates(ids)
    env = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions())
    doc = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design_ref": "docs/DESIGN.md bölüm 6 ve 7 (aşama 5 ara kapı); docs/PLAN2_FORK.md Görev 8",
        "dev_n_cases": len(ids),
        "success": "status ok, RMSD <= 2.0 A (mapped_rmsd), PoseBusters 0.6.5 dock geçerli; vaka değeri tohum ortalaması",
        "seeds_accuracy": list(compare.SEEDS),
        "seed_timing": TIMING_SEED,
        "rule_a": "kite2_rate > vina_dev_rate (kesin büyük)",
        "rule_b": f"median(wall_s, girdisi olan dev vakaları) < {SPEED_LIMIT_S} s",
        "vina_dev_rate": rates["vina"],
        "descriptive_dev_rates": {k: v for k, v in rates.items() if k != "vina"},
        "frozen_sha256": {f: sha256(ROOT / f) for f in FROZEN_FILES},
        "eval_env": env,
    }
    out.mkdir(parents=True, exist_ok=False)
    path = out / "protocol_freeze.json"
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    return doc


def check(freeze_path: Path, rows_paths: list[Path], timing_path: Path) -> dict:
    from kite2.eval.kite2_rows import read_tsv

    doc = json.loads(Path(freeze_path).read_text(encoding="utf-8"))
    changed = {f: s for f, s in doc["frozen_sha256"].items() if sha256(ROOT / f) != s}
    ids = dev_ids()
    rows, arms = {}, set()
    for p in rows_paths:
        for key, (row, _) in read_tsv(p).items():
            rows[key] = row
            arms.add(row.arm)
    if len(arms) != 1:
        raise SystemExit(f"E_ARMS: tek kol bekleniyordu, {sorted(arms)}")
    arm = arms.pop()
    seeds = sorted({k[2] for k in rows})
    if tuple(seeds) != tuple(compare.SEEDS):
        raise SystemExit(f"E_SEEDS: {seeds}")
    rate = float(compare.case_values(rows, ids, arm, success_pb).mean())
    timing = [json.loads(x) for x in Path(timing_path).read_text(encoding="utf-8").splitlines() if x.strip()]
    walls = [r["wall_s"] for r in timing if not r["no_input"] and r["seed"] == doc["seed_timing"]]
    med = st.median(walls) if walls else float("inf")
    result = {"arm": arm, "kite2_dev_rate": rate, "vina_dev_rate": doc["vina_dev_rate"],
              "gate_a": rate > doc["vina_dev_rate"], "median_wall_s": med, "n_timed": len(walls),
              "gate_b": med < SPEED_LIMIT_S, "frozen_files_changed": changed}
    result["pass"] = bool(result["gate_a"] and result["gate_b"] and not changed)
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--freeze", required=True)
    c.add_argument("--rows", nargs=3, required=True)
    c.add_argument("--timing", required=True)
    a = p.parse_args(argv)
    if a.cmd == "freeze":
        print(json.dumps({k: v for k, v in freeze(Path(a.out)).items() if k != "eval_env"}, indent=1,
                         ensure_ascii=False))
        return 0
    res = check(Path(a.freeze), [Path(x) for x in a.rows], Path(a.timing))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
