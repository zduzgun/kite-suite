"""BENCH_F: ilk biyolojik birimde DNA/RNA bulunan kompleksler ve liganda uzaklıkları.

Kullanım: nukleik_asit_sayimi.py <KITE kökü> <çıktı.json>

Ham assembly1 (model 1) dosyasından nükleik asit polimer zincirleri (DNA, RNA, DNA/RNA melezi)
bulunur; seçilen ligand örneğinin ağır atomlarına en yakın nükleik asit ağır atomu ölçülür.
Sonuç tablosu (tum_gorevler.tsv) ile birleştirilip eşiğe göre kol başarı oranları verilir.
Salt okunur.
"""
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

NA_TYPES = {gemmi.PolymerType.Dna, gemmi.PolymerType.Rna, gemmi.PolymerType.DnaRnaHybrid}
THRESHOLDS = (4.0, 6.0, 10.0)
ARMS = ("h0", "h1", "h2", "vina", "gnina", "gnina_pool", "ceiling", "boltz2")


def measure(root, row):
    with gzip.open(root / row["files"]["assembly1"]["file"], "rt", encoding="utf-8") as fh:
        st = gemmi.make_structure_from_block(gemmi.cif.read_string(fh.read()).sole_block())
    st.setup_entities()
    na_sub = {sub: ent.polymer_type.name for ent in st.entities if ent.polymer_type in NA_TYPES for sub in ent.subchains}
    asym, comp, seq, auth = row["assembly_copy_id"].split(":")
    lig, na, kinds = [], [], set()
    for chain in st[0]:
        for res in chain:
            heavy = [list(a.pos) for a in res if not a.element.is_hydrogen]
            if res.subchain == asym and res.name == comp and str(res.seqid.num) == seq and chain.name == auth:
                lig += heavy
            elif res.subchain in na_sub:
                na += heavy
                kinds.add(na_sub[res.subchain])
    out = dict(pdb_id=row["pdb_id"], na_present=bool(na), na_kinds=sorted(kinds), na_heavy_atoms=len(na))
    if na and lig:
        tree = cKDTree(np.array(na))
        d, _ = tree.query(np.array(lig))
        out["min_distance_A"] = round(float(d.min()), 3)
        out["na_atoms_within_6A"] = len({i for p in lig for i in tree.query_ball_point(p, 6.0)})
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    pkg = set(p.name for p in (root / "BENCH_F_KOMPLEKSLER/00_HAM_GIRDILER").iterdir())
    rows = [json.loads(l) for l in open(root / "data/bench_f/selected.jsonl") if l.strip()]
    res = {r["pdb_id"]: measure(root, r) for r in rows if r["pdb_id"] in pkg}

    tasks = defaultdict(list)
    with open(root / "BENCH_F_KOMPLEKSLER/03_SONUCLAR/tum_gorevler.tsv") as f:
        for t in csv.DictReader(f, delimiter="\t"):
            tasks[t["pdb_id"]].append(t)
    for pid, r in res.items():
        r["prepared"] = (root / "BENCH_F_KOMPLEKSLER/00_HAM_GIRDILER" / pid / "docking_girdileri").is_dir()

    def group(pred):
        ids = [p for p, r in res.items() if pred(r)]
        rates = {}
        for arm in ARMS:
            xs = [int(t["basari_2A"] == "1") for p in ids for t in tasks[p] if t["kol"] == arm]
            rates[arm] = round(sum(xs) / len(xs), 4) if xs else None
        return dict(complexes=len(ids), prepared=sum(res[p]["prepared"] for p in ids), success_rate=rates)

    summary = dict(
        complexes=len(res),
        na_present=sum(r["na_present"] for r in res.values()),
        na_kinds={k: sum(k in r["na_kinds"] for r in res.values()) for k in ("Dna", "Rna", "DnaRnaHybrid")},
        within={str(t): sum(r.get("min_distance_A", 1e9) <= t for r in res.values()) for t in THRESHOLDS},
        groups={
            "na_within_4A": group(lambda r: r.get("min_distance_A", 1e9) <= 4.0),
            "na_4_to_10A": group(lambda r: 4.0 < r.get("min_distance_A", 1e9) <= 10.0),
            "na_absent_or_beyond_10A": group(lambda r: r.get("min_distance_A", 1e9) > 10.0),
            "all": group(lambda r: True),
        },
        within_4A_ids=sorted((r["min_distance_A"], p) for p, r in res.items() if r.get("min_distance_A", 1e9) <= 4.0),
    )
    out.write_text(json.dumps(dict(summary=summary, complexes=list(res.values())), indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False)[:8000])


if __name__ == "__main__":
    main()
