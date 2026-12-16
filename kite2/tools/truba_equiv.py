"""Plan 4 Görev 2: TRUBA eşdeğerlik değerlendirmesi (eval_venv, dizüstünde).

TRUBA koşusunun görev klasörleri (`result.json`, `poses.sdf`) dizüstüne kopyalandıktan sonra her görev docking
kollarıyla aynı yoldan değerlendirilir (`kite2.eval.kite2_rows.evaluate`: top-1 `mapped_rmsd`, PoseBusters) ve
referans satırlarla (dizüstü dev kapısı, aynı tohum) karşılaştırılır. Dondurulmuş ölçüt (PLAN4 Görev 2):
top-1 RMSD farkı ≤ 0,5 Å en az 18/20 vakada ve başarı sınıflaması ("≤ 2 Å ve PB") 20/20 aynı. Bir tarafta RMSD
yoksa (görev başarısız) o vaka RMSD ölçütünde başarısız sayılır, iki tarafta da yoksa geçer.

  truba_equiv.py --rows TRUBA_RUN/rows.jsonl --tasks DIR --ref REF.tsv --out DIR
`--tasks`: kopyalanan görev klasörlerinin kökü (<id>_<tohum> alt klasörleri).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

INPUTS = ROOT / "data/bench_f/inputs"
RMSD_TOL_A = 0.5
MIN_RMSD_OK = 18


def main(argv=None) -> int:
    from kite2.eval.baselines import success_pb
    from kite2.eval.kite2_rows import evaluate, read_tsv, write_tsv
    from kite2.eval.pb import PBChecker

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    ref = {k[0]: row for k, (row, _) in read_tsv(Path(a.ref)).items()}
    pb = PBChecker()
    evaluated, cases = [], []
    for line in Path(a.rows).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        ident, seed = r["pdb_id"], r["seed"]
        base = ref[ident]
        row, wall = evaluate(ident, Path(a.tasks) / f"{ident}_{seed}", seed, "kite2_v1_truba", INPUTS / ident,
                             base.stratum, base.primary_1478, pb_checker=pb, wall_s=r["wall_s"])
        evaluated.append((row, wall))
        if row.rmsd is None and base.rmsd is None:
            rmsd_ok, diff = True, None
        elif row.rmsd is None or base.rmsd is None:
            rmsd_ok, diff = False, None
        else:
            diff = round(row.rmsd - base.rmsd, 4)
            rmsd_ok = abs(diff) <= RMSD_TOL_A
        cases.append(dict(id=ident, truba_status=row.status, ref_status=base.status, truba_rmsd=row.rmsd,
                          ref_rmsd=base.rmsd, rmsd_diff=diff, rmsd_ok=rmsd_ok, truba_success=success_pb(row),
                          ref_success=success_pb(base), class_same=success_pb(row) == success_pb(base),
                          truba_wall_s=wall))
    write_tsv(out / "rows_truba.tsv", evaluated)
    n_rmsd = sum(c["rmsd_ok"] for c in cases)
    n_class = sum(c["class_same"] for c in cases)
    res = dict(n=len(cases), n_rmsd_within_0_5=n_rmsd, n_class_same=n_class,
               truba_success=sum(c["truba_success"] for c in cases), ref_success=sum(c["ref_success"] for c in cases),
               rule=f"|ΔRMSD| <= {RMSD_TOL_A} Å en az {MIN_RMSD_OK}/20 ve başarı sınıfı 20/20 aynı",
               passed=len(cases) == 20 and n_rmsd >= MIN_RMSD_OK and n_class == len(cases), cases=cases)
    (out / "equiv.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=1, ensure_ascii=False))
    for c in cases:
        print(c["id"], c["truba_status"], c["truba_rmsd"], c["ref_rmsd"], c["rmsd_diff"], c["truba_success"],
              c["ref_success"])
    return 0 if res["passed"] else 3


if __name__ == "__main__":
    sys.exit(main())
