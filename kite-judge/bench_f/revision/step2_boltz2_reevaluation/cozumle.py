"""yeniden_degerlendir.py çıktısının çözümlemesi.
(1) yeniden üretim: E00 dondurulmuş kayıtla, E11 KAYIT24 ile görev görev; (2) katı 2 x 2 (E00, E10s, E01, E11);
(3) zincir eşdeğerlik kümesi duyarlılığı: permütasyonlar arasında cep C-alfa RMSD'si en iyiye tol Å yakın olanlar
eşdeğer sayılır, ligand RMSD'si bu küme içinde en küçük olan alınır (tol 0, 0.25, 0.5, 1.0; sonsuz = E11);
(4) PoseBusters: E11 altında; (5) P3 farkları (KITE-Judge eksi Boltz-2 varyantı), kompleks bootstrap 10000, tohum 20261025.
Kullanım: python cozumle.py <DOCKING_ALGORITHM_PROJECT kökü> <gorevler.jsonl> <çıktı klasörü>"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT, SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "KITE/BENCH_F_KOMPLEKSLER/03_SONUCLAR"
G = [json.loads(l) for l in SRC.open(encoding="utf-8")]
assert len(G) == 4434, len(G)
# pb_tamamla.py çıktısı (zincir adı PDB'ye sığmayan görevlerde yeniden koşulan PoseBusters) varsa birleştirilir
TAM = SRC.parent / "pb_tamamlama.jsonl"
if TAM.exists():
    tam = {(d["pdb_id"], d["seed"]): d["PB"] for d in map(json.loads, TAM.open(encoding="utf-8"))}
    for g in G:
        if (g["pdb_id"], g["seed"]) in tam:
            assert "pb_valid" not in g["PB"]
            g["PB"] = tam[(g["pdb_id"], g["seed"])]
K24 = {(d["pdb_id"], int(d["seed"])): d for d in map(json.loads, open(RES / "KAYIT24_SONRADAN_DUZELTME/rows_boltz2_kayit24.jsonl", encoding="utf-8"))}
H2 = {}
for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
    if r["kol"] == "h2":
        H2[(r["pdb_id"], int(r["tohum"]))] = r["basari_2A"] == "1"

ok = lambda e: e is not None and e.get("status") == "ok" and e.get("rmsd") is not None
succ = lambda e: ok(e) and e["rmsd"] <= 2.0

# (1) yeniden üretim
rep = Counter()
for g in G:
    fz_ok = g["frozen_status"] == "ok"
    e00 = g.get("E00")
    if e00 is None:
        rep["E00_degerlendirilmedi_dondurulmus_" + g["frozen_status"][:12]] += 0
        continue
    if fz_ok:
        rep["E00_ok_eslesme" if ok(e00) and abs(e00["rmsd"] - float(g["frozen_rmsd"])) < 6e-5 else "E00_ok_FARK"] += 1
    else:
        rep["E00_hata_eslesme" if e00.get("status") == g["frozen_status"] else "E00_hata_FARK"] += 1
    k = K24[(g["pdb_id"], g["seed"])]
    e11 = g.get("E11")
    if k["status"] == "ok":
        rep["E11_ok_eslesme" if ok(e11) and abs(e11["rmsd"] - k["rmsd"]) < 1e-6 else "E11_ok_FARK"] += 1
    else:
        rep["E11_hata_eslesme" if e11 and e11.get("status") == k["status"] else "E11_hata_FARK"] += 1


def e11_tol(g, tol):
    e = g.get("E11lig")
    if not ok(e):
        return None
    if "perms" not in e:
        return e["rmsd"]
    ps = [p for p in e["perms"]]
    best_ca = min(p[1] for p in ps)
    cand = [p[2] for p in ps if p[1] <= best_ca + tol and p[2] is not None]
    return min(cand) if cand else float("inf")


def variant(name):
    out = {}
    for g in G:
        key = (g["pdb_id"], g["seed"])
        if name.startswith("tol"):
            v = e11_tol(g, float(name[3:])) if g.get("E11lig") else None
            out[key] = v is not None and v <= 2.0
        else:
            out[key] = succ(g.get(name))
    return out


V = {n: variant(n) for n in ("E00", "E10s", "E01", "E11", "E11ca", "tol0", "tol0.25", "tol0.5", "tol1.0")}
counts = {n: sum(v.values()) for n, v in V.items()}
pat = Counter("".join("1" if V[n][(g["pdb_id"], g["seed"])] else "0" for n in ("E00", "E10s", "E01", "E11")) for g in G)
multi = [g for g in G if ok(g.get("E11lig")) and g["E11lig"].get("n_perm", 1) > 1]
changed_ca = sum(1 for g in multi if V["E11ca"][(g["pdb_id"], g["seed"])] != V["E11"][(g["pdb_id"], g["seed"])])

# (4) PoseBusters
pb = [g for g in G if "PB" in g]
pb_ok = [g for g in pb if "pb_valid" in g["PB"]]
fails = Counter(c for g in pb_ok for c in g["PB"]["pb_failed"])
pbv = {(g["pdb_id"], g["seed"]): g["PB"].get("pb_valid", False) for g in pb}
joint = sum(1 for g in G if V["E11"][(g["pdb_id"], g["seed"])] and pbv.get((g["pdb_id"], g["seed"]), False))
# kesif_pb_pdb ile uyum (dondurulmuş ok satırlar)
old = {}
for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
    if r["kol"] == "boltz2" and r["birincil_1478"] == "1" and r["kesif_pb_pdb"] in ("True", "False"):
        old[(r["pdb_id"], int(r["tohum"]))] = r["kesif_pb_pdb"] == "True"
agree = Counter((old[k], pbv[k]) for k in old if k in pbv)

# (5) P3 farkları
pdbs = sorted({k[0] for k in V["E11"]})
rng_idx = np.random.default_rng(20261025).integers(0, len(pdbs), (10000, len(pdbs)))


def cmean(d):
    by = defaultdict(list)
    for (p, s), v in d.items():
        by[p].append(v)
    return np.array([np.mean(by[p]) for p in pdbs])


h2 = cmean({k: H2[k] for k in V["E11"]})
p3 = {}
for n, v in V.items():
    d = h2 - cmean(v)
    m = d[rng_idx].mean(1)
    p3[n] = dict(boltz_rate=float(np.mean(list(v.values()))), diff=float(d.mean()),
                 ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])

ozet = dict(yeniden_uretim=dict(rep), basari_sayilari=counts, desen_E00_E10s_E01_E11=dict(sorted(pat.items())),
            coklu_permutasyonlu_gorev=len(multi), E11ca_E11den_farkli_basari=changed_ca,
            P3_KITEJudge_eksi_Boltz2=p3,
            posebusters=dict(degerlendirilen=len(pb_ok), hata=len(pb) - len(pb_ok),
                             gecerli=sum(1 for g in pb_ok if g["PB"]["pb_valid"]),
                             gecerli_oran_4434=sum(1 for g in pb_ok if g["PB"]["pb_valid"]) / 4434,
                             gecerli_oran_degerlendirilen=sum(1 for g in pb_ok if g["PB"]["pb_valid"]) / max(len(pb_ok), 1),
                             zincir_adi_kisaltilan=sum(1 for g in pb_ok if g["PB"].get("chain_names_shortened")),
                             E11_basari_ve_gecerli=joint, oran_4434=joint / 4434,
                             en_sik_basarisiz_kontrol=fails.most_common(8),
                             kesif_pb_pdb_uyumu={f"{a}->{b}": n for (a, b), n in agree.items()}))
json.dump(ozet, open(OUT / "cozumleme.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(ozet, ensure_ascii=False, indent=1))
