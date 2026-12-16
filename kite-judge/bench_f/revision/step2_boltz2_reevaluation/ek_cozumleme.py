"""cozumle.py'ye ek: makale metni için gereken ayrıntılar.
(1) E11 ile E11ca'nın farklı permütasyon seçtiği görevlerde cep C-alfa farkı (ligand-min seçimin C-alfa'sı eksi en küçük C-alfa);
(2) P3 (KITE-Judge eksi Boltz-2) E11, E11ca, tol0.25 için: tekil görev sayıları, kompleks ve küme (976) bootstrap'ı,
    1478 birincil ve 1512 duyarlılık kümesi (34 koşulmamış kompleks Boltz-2 başarısızlığı);
(3) PoseBusters: dondurulmuş ok satırlarında geçerlilik, E00 ve E11 RMSD'siyle ortak oran,
    KITE-Judge ile eşleşik ortak (RMSD <= 2 Å ve PB geçerli) fark.
Bootstrap: 10000, tohum 20261025.
Kullanım: python ek_cozumleme.py <DOCKING_ALGORITHM_PROJECT kökü> <gorevler.jsonl> <çıktı klasörü>"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT, SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
RES = ROOT / "KITE/BENCH_F_KOMPLEKSLER/03_SONUCLAR"
G = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, SRC.open(encoding="utf-8"))}
TAM = SRC.parent / "pb_tamamlama.jsonl"
for d in map(json.loads, TAM.open(encoding="utf-8")):
    G[(d["pdb_id"], d["seed"])]["PB"] = d["PB"]
assert len(G) == 4434

ok = lambda e: e is not None and e.get("status") == "ok" and e.get("rmsd") is not None


def tol_rmsd(g, tol):
    e = g.get("E11lig")
    if not ok(e):
        return None
    if "perms" not in e:
        return e["rmsd"]
    best = min(p[1] for p in e["perms"])
    c = [p[2] for p in e["perms"] if p[1] <= best + tol and p[2] is not None]
    return min(c) if c else None


boltz = {
    "E00": {k: ok(g.get("E00")) and g["E00"]["rmsd"] <= 2 for k, g in G.items()},
    "E11": {k: ok(g.get("E11")) and g["E11"]["rmsd"] <= 2 for k, g in G.items()},
    "E11ca": {k: ok(g.get("E11ca")) and g["E11ca"]["rmsd"] <= 2 for k, g in G.items()},
    "tol0.25": {k: (tol_rmsd(g, 0.25) or 99) <= 2 for k, g in G.items()},
}
pbv = {k: bool(g.get("PB", {}).get("pb_valid", False)) for k, g in G.items()}
boltz["E11_PB"] = {k: boltz["E11"][k] and pbv[k] for k in G}
boltz["E00_PB"] = {k: boltz["E00"][k] and pbv[k] for k in G}

# (1) C-alfa farkı
gaps = []
for g in G.values():
    e, c = g.get("E11lig"), g.get("E11ca")
    if ok(e) and ok(c) and "perms" in e and e["perm"] != c["perm"]:
        gaps.append(e["ca"] - min(p[1] for p in e["perms"]))
gaps = np.array(gaps)
changed = [k for k in G if boltz["E11"][k] != boltz["E11ca"][k]]
changed_gap = []
for k in changed:
    e = G[k]["E11lig"]
    if ok(e) and "perms" in e:
        changed_gap.append(e["ca"] - min(p[1] for p in e["perms"]))
changed_gap = np.array(changed_gap)

# KITE-Judge satırları (1512 kompleks)
kj, kj_pb, prim = {}, {}, set()
for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
    if r["kol"] == "h2":
        k = (r["pdb_id"], int(r["tohum"]))
        kj[k] = r["basari_2A"] == "1"
        kj_pb[k] = r["basari_2A"] == "1" and r["pb_gecerli"] == "1"
        if r["birincil_1478"] == "1":
            prim.add(r["pdb_id"])
assert len(kj) == 4536 and len(prim) == 1478
cmap = json.load(open(ROOT / "KITE/artifacts/20261010T093951Z_bench_f_select/cluster_map.json", encoding="utf-8"))
rng = np.random.default_rng(20261025)


def p3(a, b, keys):
    pdbs = sorted({k[0] for k in keys})
    by_a, by_b = defaultdict(list), defaultdict(list)
    for k in keys:
        by_a[k[0]].append(a[k])
        by_b[k[0]].append(b.get(k, False))
    d = np.array([np.mean(by_a[p]) - np.mean(by_b[p]) for p in pdbs])
    cl = defaultdict(list)
    for i, p in enumerate(pdbs):
        cl[cmap.get(p, p)].append(i)
    cl = list(cl.values())
    ix = rng.integers(0, len(pdbs), (10000, len(pdbs)))
    m = d[ix].mean(1)
    cm = []
    for row in rng.integers(0, len(cl), (10000, len(cl))):
        idx = np.concatenate([cl[j] for j in row])
        cm.append(d[idx].mean())
    return dict(n_complex=len(pdbs), n_cluster=len(cl), kj=float(np.mean([a[k] for k in keys])),
                boltz=float(np.mean([b.get(k, False) for k in keys])), diff=float(d.mean()),
                ci95_complex=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))],
                ci95_cluster=[float(np.percentile(cm, 2.5)), float(np.percentile(cm, 97.5))],
                kj_only=sum(1 for k in keys if a[k] and not b.get(k, False)),
                boltz_only=sum(1 for k in keys if b.get(k, False) and not a[k]))


keys1478 = [k for k in kj if k[0] in prim]
keys1512 = list(kj)
assert set(keys1478) == set(G)
res = {}
for n in ("E00", "E11", "E11ca", "tol0.25"):
    res[n] = dict(n1478=p3(kj, boltz[n], keys1478), n1512=p3(kj, boltz[n], keys1512))
res["joint_E11_PB"] = dict(n1478=p3(kj_pb, boltz["E11_PB"], keys1478))

frozen_ok = [k for k, g in G.items() if g["frozen_status"] == "ok"]
ozet = dict(
    ca_farki_farkli_permutasyon=dict(n=int(len(gaps)), median=float(np.median(gaps)), p90=float(np.percentile(gaps, 90)),
                                     max=float(gaps.max()), le_0_25=int((gaps <= 0.25).sum())),
    ca_farki_basarisi_degisen=dict(n=int(len(changed_gap)), median=float(np.median(changed_gap)),
                                   max=float(changed_gap.max()), le_0_25=int((changed_gap <= 0.25).sum()),
                                   E11_basari_E11ca_degil=sum(1 for k in changed if boltz["E11"][k]),
                                   E11ca_basari_E11_degil=sum(1 for k in changed if boltz["E11ca"][k])),
    P3=res,
    posebusters=dict(
        e11_degerlendirilebilir=sum(1 for g in G.values() if "pb_valid" in g.get("PB", {})),
        gecerli=sum(pbv.values()),
        dondurulmus_ok=len(frozen_ok), dondurulmus_ok_gecerli=sum(pbv[k] for k in frozen_ok),
        E00_basari_ve_gecerli=sum(boltz["E00_PB"].values()), E11_basari_ve_gecerli=sum(boltz["E11_PB"].values()),
        kj_basari_ve_gecerli_1478=sum(kj_pb[k] for k in keys1478)),
)
E10s = {k: ok(g.get("E10s")) and g["E10s"]["rmsd"] <= 2 for k, g in G.items()}
with open(OUT / "gorev_2x2_kati.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(["pdb_id", "tohum", "desen", "E11ca", "tol0.25", "pb_gecerli"])
    for k in sorted(G):
        e01 = ok(G[k].get("E01")) and G[k]["E01"]["rmsd"] <= 2
        desen = "".join("1" if x else "0" for x in (boltz["E00"][k], E10s[k], e01, boltz["E11"][k]))
        w.writerow([k[0], k[1], desen, int(boltz["E11ca"][k]), int(boltz["tol0.25"][k]), int(pbv[k])])
pdbs1478 = sorted(prim)


def rate_ci(v):
    by = defaultdict(list)
    for k in keys1478:
        by[k[0]].append(v.get(k, False))
    r = np.array([np.mean(by[p]) for p in pdbs1478])
    m = r[rng.integers(0, len(r), (10000, len(r)))].mean(1)
    return dict(rate=float(r.mean()), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])


ozet["boltz_oran_1478"] = {n: rate_ci(v) for n, v in (("E10s", E10s), ("E11ca", boltz["E11ca"]), ("tol0.25", boltz["tol0.25"]),
                                                      ("E11_PB", boltz["E11_PB"]))}
ozet["P3"]["E10s"] = dict(n1478=p3(kj, E10s, keys1478))
json.dump(ozet, open(OUT / "ek_cozumleme.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(ozet, ensure_ascii=False, indent=1))
