"""Nükleik asitle temaslı kompleksler: kol başarı oranları ve kompleks düzeyinde bootstrap %95 GA.

Kullanım: nukleik_asit_ga.py <KITE kökü> <adim2 gorev_2x2_kati.tsv> <nukleik_asit.json> <çıktı.json>

Stage A kolları tum_gorevler.tsv'den (n = 1512 kompleks); Boltz-2 Stage B kümesinden (n = 1478),
dondurulmuş (E00, desen[0]) ve sonradan düzeltilmiş (E11, desen[3]) değerlendirmeyle.
Bootstrap: kompleksler yerine koyarak 10000 kez, tohum 20261025.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ("h2", "h1", "h0", "vina", "gnina", "gnina_pool", "ceiling")
B, SEED = 10000, 20261025


def rate_ci(per_complex, rng):
    ids = sorted(per_complex)
    s = np.array([sum(per_complex[i]) for i in ids], dtype=float)
    n = np.array([len(per_complex[i]) for i in ids], dtype=float)
    idx = rng.integers(0, len(ids), size=(B, len(ids)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return dict(complexes=len(ids), tasks=int(n.sum()), successes=int(s.sum()), rate=round(s.sum() / n.sum(), 6),
                ci95=[round(float(np.percentile(boot, 2.5)), 6), round(float(np.percentile(boot, 97.5)), 6)])


def main():
    root, kati, na_json, out = map(Path, sys.argv[1:5])
    na = json.loads(na_json.read_text())
    contact = {c["pdb_id"] for c in na["complexes"] if c.get("min_distance_A", 1e9) <= 4.0}
    rng = np.random.default_rng(SEED)

    arms = defaultdict(lambda: defaultdict(list))
    with open(root / "BENCH_F_KOMPLEKSLER/03_SONUCLAR/tum_gorevler.tsv") as f:
        for t in csv.DictReader(f, delimiter="\t"):
            if t["kol"] in ARMS:
                arms[t["kol"]][t["pdb_id"]].append(int(t["basari_2A"] == "1"))
    boltz = {"frozen": defaultdict(list), "corrected": defaultdict(list)}
    with open(kati) as f:
        for t in csv.DictReader(f, delimiter="\t"):
            boltz["frozen"][t["pdb_id"]].append(int(t["desen"][0]))
            boltz["corrected"][t["pdb_id"]].append(int(t["desen"][3]))
    totals = {k: sum(map(sum, v.values())) for k, v in boltz.items()}
    assert totals == {"frozen": 1396, "corrected": 2162}, totals
    assert sum(len(v) for v in boltz["frozen"].values()) == 4434

    res = {}
    for name, table in [(a, arms[a]) for a in ARMS] + [("boltz2_" + k, v) for k, v in boltz.items()]:
        res[name] = dict(contact=rate_ci({i: table[i] for i in contact if i in table}, rng),
                         rest=rate_ci({i: v for i, v in table.items() if i not in contact}, rng))
    res["_contact_ids_in_stage_b"] = sorted(i for i in contact if i in boltz["frozen"])
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, v in res.items():
        print(k, v if k.startswith("_") else (v["contact"], v["rest"]["rate"], v["rest"]["ci95"]))


if __name__ == "__main__":
    main()
