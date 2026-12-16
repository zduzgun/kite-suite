"""Google derin incelemesi önerisi (sonradan / post hoc; yeni koşu yok): hazırlanmış komplekslerde koşullu başarı oranları.
Ana paydalar (Stage A 1512 kompleks / 4536 görev; Stage B 1478 / 4434) önceden belirlenmiştir ve değişmez; bu tablo yalnız
hazırlama kayıplarını yöntem doğruluğundan ayırmak için verilir. Hazırlanmış kompleks: 00_HAM_GIRDILER/<PDB>/docking_girdileri
klasörü olan (docking girdileri üretilmiş) kompleks. Kaynaklar: tum_gorevler.tsv (dondurulmuş kollar), gorev_2x2_kati.tsv
(düzeltilmiş Boltz-2 E11 ve PoseBusters), pb_vina14_gorevler.tsv.gz (GNINA, Vina ilk 14).
Bootstrap: kompleks içi tohum ortalaması, eşleşik kompleks, 10000 örnek, tohum 20261025.
Kullanım: python hazir_altkume.py <DOCKING_ALGORITHM_PROJECT kökü> <çıktı klasörü>"""
import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BF = ROOT / "KITE/BENCH_F_KOMPLEKSLER"
A2 = ROOT / "KITE2/artifacts"
OUT.mkdir(parents=True, exist_ok=True)

T = defaultdict(dict)
for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
    T[(r["pdb_id"], r["tohum"])][r["kol"]] = r
B = {(r["pdb_id"], r["tohum"]): r for r in csv.DictReader(
    open(A2 / "20261025T210000Z_kite1_revizyon_adim2/sonuc_cozumleme/gorev_2x2_kati.tsv", encoding="utf-8"), delimiter="\t")}
G = {(r["pdb_id"], r["seed"]): r for r in csv.DictReader(
    gzip.open(A2 / "20261026T135218Z_pb_vina14/sonuc/pb_vina14_gorevler.tsv.gz", "rt"), delimiter="\t") if r["kol"] == "G_V14"}
tasksA = sorted(k for k, v in T.items() if "h2" in v)
assert len(tasksA) == 4536
prepared = {p for p in {t[0] for t in tasksA} if (BF / "00_HAM_GIRDILER" / p / "docking_girdileri").is_dir()}
assert len(prepared) == 1396, len(prepared)
tasksB = [t for t in tasksA if T[t]["h2"]["birincil_1478"] == "1"]


def val(t, kol, f):
    if kol == "G_V14":
        r = G[t]
        return (r["basari_2A"] == "1") if f == "geo" else (r["ortak_basari"] == "1")
    if kol == "boltz2_E11":
        r = B[t]
        return (r["desen"][3] == "1") if f == "geo" else (r["desen"][3] == "1" and r["pb_gecerli"] == "1")
    r = T[t][kol]
    if f == "geo":
        return r["basari_2A"] == "1"
    return None if kol == "boltz2" else (r["basari_2A"] == "1" and r["pb_gecerli"] == "1")


def cvec(tasks, kol, f):
    by = defaultdict(list)
    for t in tasks:
        by[t[0]].append(val(t, kol, f))
    return np.array([np.mean(by[p]) for p in sorted(by)], dtype=float)


def ci(v):
    rng = np.random.default_rng(20261025)
    m = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


out = dict(not_="Sonradan; önceden belirlenmiş paydalar değişmez.", hazir_kompleks=len(prepared), oranlar={}, farklar={})
sets = {"A_tum": tasksA, "A_hazir": [t for t in tasksA if t[0] in prepared],
        "B_tum": tasksB, "B_hazir": [t for t in tasksB if t[0] in prepared]}
out["gorev_sayisi"] = {k: len(v) for k, v in sets.items()}
out["kompleks_sayisi"] = {k: len({t[0] for t in v}) for k, v in sets.items()}
armsA = ("ceiling", "gnina_pool", "G_V14", "gnina", "h2", "h1", "vina", "h0")
for s in ("A_tum", "A_hazir"):
    for kol in armsA:
        for f in ("geo", "joint"):
            if kol == "ceiling" and f == "joint":
                continue
            v = cvec(sets[s], kol, f)
            out["oranlar"][f"{s}:{kol}:{f}"] = dict(oran=round(float(v.mean()), 3), ci95=ci(v))
for s in ("B_tum", "B_hazir"):
    for kol in ("h2", "boltz2", "boltz2_E11"):
        for f in ("geo", "joint"):
            if kol == "boltz2" and f == "joint":
                continue
            v = cvec(sets[s], kol, f)
            out["oranlar"][f"{s}:{kol}:{f}"] = dict(oran=round(float(v.mean()), 3), ci95=ci(v))
for name, s, a, b in (("P1", "A", "h2", "vina"), ("P2", "A", "h2", "gnina"), ("ikincil", "A", "gnina_pool", "gnina"),
                      ("A4_eksi_G_V14", "A", "gnina_pool", "G_V14"), ("P3_dondurulmus", "B", "h2", "boltz2"),
                      ("P3_duzeltilmis", "B", "h2", "boltz2_E11")):
    for part in ("tum", "hazir"):
        d = cvec(sets[f"{s}_{part}"], a, "geo") - cvec(sets[f"{s}_{part}"], b, "geo")
        out["farklar"][f"{name}:{part}"] = dict(fark=round(float(d.mean()), 3), ci95=ci(d))
(OUT / "hazir_altkume_ozet.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
