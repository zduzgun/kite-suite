"""Ayar taraması özeti (Plan 3 Görev 4; herhangi bir ortam). Her aday klasöründeki `report/report.json` okunur;
DESIGN bölüm 5 seçim kuralı: hız kapısını (görev başına uçtan uca ortanca < 30 s) sağlayan adaylar içinde
"≤ 2 Å ve PB" başarısı en yüksek olan, eşitlikte daha hızlı olan.

  sweep_summary.py --runs DIR1 DIR2 ... --out summary.json
"""
import argparse
import json
import sys
from pathlib import Path

SPEED_LIMIT_S = 30.0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    rows = []
    for d in a.runs:
        rep = json.loads((Path(d) / "report/report.json").read_text(encoding="utf-8"))
        arm, r = next(iter(rep.items()))
        rows.append({"run": str(d), "arm": arm, "success_pb": r["success_pb_rate"], "success_2a": r["success_2a_rate"],
                     "pb_among_ok": r["pb_valid_rate_among_ok"], "median_wall_s": r["wall_s"]["median"],
                     "median_predict_s": r["stage_median_s"].get("predict"), "status": r["status"],
                     "speed_ok": r["wall_s"]["median"] < SPEED_LIMIT_S,
                     "vs_vina": r["paired_same_seed"].get(f"{arm}-vina")})
    eligible = [r for r in rows if r["speed_ok"]]
    best = min(eligible, key=lambda r: (-r["success_pb"], r["median_wall_s"])) if eligible else None
    out = {"rule": "hız kapısını sağlayanlar içinde en yüksek success_pb; eşitlikte daha hızlı", "candidates": rows,
           "selected": best["arm"] if best else None}
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in sorted(rows, key=lambda r: -r["success_pb"]):
        print(f"{r['arm']:<28} pb={r['success_pb']:.3f} 2A={r['success_2a']:.3f} pbOK={r['pb_among_ok']} "
              f"wall={r['median_wall_s']:.1f} pred={r['median_predict_s']} speed_ok={r['speed_ok']}")
    print("SELECTED", out["selected"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
