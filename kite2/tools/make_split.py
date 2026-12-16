"""BENCH_F geliştirme/nihai bölmesini üretir ve dondurur (Plan 1 Görev 3, DESIGN bölüm 4).

Evren: data/bench_f/inputs altındaki klasör adları (1512). cluster_id ve stratum:
data/bench_f/selection/selected.jsonl. Hiçbir sonuç dosyası (baselines/) açılmaz.
Var olan çıktı dosyalarının üzerine yazmaz.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from kite2.split import DEV_FRACTION, SALT, STRATUM_ORDER, cluster_stratum, make_split

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/bench_f/inputs"
SELECTED = ROOT / "data/bench_f/selection/selected.jsonl"
# selected.jsonl'da olup docking evreninde olmayan kayıtlar ve nedeni (legacy_kite/docs/STATE.md, BENCH_F F1).
EXCLUDED = {i: "BENCH_F F1 G1 graf kapısı dışlaması (E_G1_GRAPH); legacy_kite/docs/STATE.md 10.10.2026 F1 kayıtları"
            for i in ("8YX5", "9AWX", "9BKQ")}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_cases():
    universe = sorted(p.name for p in INPUTS.iterdir() if p.is_dir())
    records = {}
    for line in SELECTED.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["pdb_id"] in records:
            raise ValueError(f"E_SELECTED_DUPLICATE: {r['pdb_id']}")
        records[r["pdb_id"]] = (r["cluster_id"], r["stratum"])
    outside = sorted(set(records) - set(universe))
    missing = sorted(set(universe) - set(records))
    if outside != sorted(EXCLUDED) or missing:
        raise ValueError(f"E_UNIVERSE: outside={outside} missing={missing}")
    return universe, {i: records[i] for i in universe}


def write_new(path, text):
    if path.exists():
        raise FileExistsError(f"E_EXISTS: {path}")
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    universe, cases = load_cases()
    dev, holdout = make_split(cases)
    dev_text = "".join(i + "\n" for i in dev)
    holdout_text = "".join(i + "\n" for i in holdout)

    members = defaultdict(list)
    for ident, (cid, s) in cases.items():
        members[cid].append(s)
    cluster_s = {cid: cluster_stratum(ss) for cid, ss in members.items()}
    dev_set = set(dev)
    strata = {}
    for s in STRATUM_ORDER:
        cids = [c for c, cs in cluster_s.items() if cs == s]
        ids = [i for i, (c, _) in cases.items() if cluster_s[c] == s]
        strata[s] = dict(cases=len(ids), clusters=len(cids), dev_cases=sum(i in dev_set for i in ids),
                         dev_clusters=sum(all(i in dev_set for i, (c, _) in cases.items() if c == cid) for cid in cids))
    receipt = dict(
        id="KITE2-P1-T3", purpose="BENCH_F yüzde 15 geliştirme ve yüzde 85 kilitli nihai bölme (DESIGN bölüm 4, ADR-K2-2)",
        created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        rule=dict(unit="cluster_id", salt=SALT, dev_fraction=DEV_FRACTION, stratum_order=list(STRATUM_ORDER),
                  order="sha256(salt + cluster_id) artan; katman dev sayısı hedefe ulaşana ya da ilk kez aşana kadar"),
        n_cases=len(cases), n_clusters=len(members), n_dev=len(dev), n_holdout=len(holdout),
        record_strata=dict(Counter(s for _, s in cases.values())), cluster_strata=strata,
        mixed_stratum_clusters=sorted(c for c, ss in members.items() if len(set(ss)) > 1),
        sources=dict(selected_jsonl_sha256=sha256_bytes(SELECTED.read_bytes()),
                     universe_listing_sha256=sha256_bytes("".join(i + "\n" for i in universe).encode())),
        excluded_from_universe=EXCLUDED,
        outputs=dict(dev_ids_sha256=sha256_bytes(dev_text.encode()), holdout_ids_sha256=sha256_bytes(holdout_text.encode())),
        results_opened=False)
    write_new(out / "dev_ids.txt", dev_text)
    write_new(out / "holdout_ids.txt", holdout_text)
    write_new(out / "split_receipt.json", json.dumps(receipt, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: receipt[k] for k in ("n_cases", "n_clusters", "n_dev", "n_holdout", "cluster_strata", "outputs")},
                     indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
