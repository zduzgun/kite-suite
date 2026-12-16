"""EVAL-02: Boltz-2 değerlendirme düzeltmesinin 2 x 2 muhasebesi (Stage B birincil, 1478 kompleks, 4434 görev).
Dört değerlendirici aynı tahmin koordinatları üzerinde, kayıtlardan:
  E00 dondurulmuş (tum_gorevler.tsv rmsd_A, durum)
  E10 yalnız P etiketi temizliği, zincir eşlemesi sabit: E00 + P_pseudo_only sınıfı E_MAPPING satırlarında
      kesif_rmsd_stereosuz (dondurulmuş make_figures.py boltz2_P kuralı)
  E11 P temizliği + özdeş zincir permütasyonu: KAYIT24 rows_boltz2_kayit24.jsonl
  E01 yalnız zincir permütasyonu: dondurulmuş 'ok' satırlarında E11, E_MAPPING satırlarında başarısız.
      Varsayım: P temizliği zaten eşlenebilen satırların RMSD'sini değiştirmez. Sınama: özdeş zinciri olmayan
      (permütasyonun mümkün olmadığı) komplekslerde E00 'ok' satırlarının E11 RMSD'si E00 ile aynı olmalı.
Çıktı: gorev_2x2.tsv (görev başına dört sonuç ve 4 bitlik desen), ozet_2x2.json.
Kullanım: python duzeltme_2x2.py <BENCH_F_KOMPLEKSLER> <çıktı klasörü>"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

B, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
R = B / "03_SONUCLAR"
F = {(r["pdb_id"], r["tohum"]): r for r in csv.DictReader(open(R / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t")
     if r["kol"] == "boltz2" and r["birincil_1478"] == "1"}
K = {(d["pdb_id"], str(d["seed"])): d for d in map(json.loads, open(R / "KAYIT24_SONRADAN_DUZELTME/rows_boltz2_kayit24.jsonl", encoding="utf-8"))}
assert len(F) == 4434 and all(k in K for k in F)


def has_identical_chains(pdb):
    f = B / "00_HAM_GIRDILER" / pdb / "boltz_girdi.yaml"
    if not f.exists():          # hazırlanamayan kompleks: Boltz-2 girdisi yok, satırları zaten başarısız
        return None
    y = yaml.safe_load(open(f, encoding="utf-8"))
    seqs = []
    for s in y.get("sequences", []):
        p = s.get("protein")
        if p:
            ids = p["id"] if isinstance(p["id"], list) else [p["id"]]
            seqs += [p["sequence"]] * len(ids)
    return len(seqs) != len(set(seqs))


ident = {pdb: has_identical_chains(pdb) for pdb in {k[0] for k in F}}

rows, check = [], Counter()
for (pdb, seed), r in sorted(F.items()):
    k = K[(pdb, seed)]
    ok0 = r["durum"] == "ok" and r["rmsd_A"] != ""
    e00 = float(r["rmsd_A"]) if ok0 else None
    e11 = k["rmsd"] if k["status"] == "ok" and k["rmsd"] is not None else None
    if ok0:
        e10, e01 = e00, e11
        if ident[pdb] is False:
            check["tek_zincir_ok"] += 1
            if e11 is None or abs(e11 - e00) > 1e-3:
                check["tek_zincir_fark"] += 1
        if e11 is not None and e11 > e00 + 1e-3:
            check["e11_buyuk"] += 1
    elif r["durum"] == "E_MAPPING":
        x = r["kesif_rmsd_stereosuz"]
        e10 = float(x) if r["kesif_emapping_sinifi"] == "P_pseudo_only" and x not in ("", "nan") else None
        e01 = None
    else:
        e10 = e01 = None
        if e11 is not None:
            check["e00_hata_e11_ok_diger"] += 1
    s = [v is not None and v <= 2.0 for v in (e00, e10, e01, e11)]
    rows.append(dict(pdb_id=pdb, seed=seed, durum_dondurulmus=r["durum"], emapping_sinifi=r["kesif_emapping_sinifi"],
                     coklu_ozdes_zincir="" if ident[pdb] is None else int(ident[pdb]),
                     rmsd_E00=e00, rmsd_E10=e10, rmsd_E01=e01, rmsd_E11=e11,
                     desen="".join("1" if b else "0" for b in s)))

with open(OUT / "gorev_2x2.tsv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader()
    for x in rows:
        w.writerow({k: ("" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)) for k, v in x.items()})

pat = Counter(x["desen"] for x in rows)
n = {e: sum(int(x["desen"][i]) for x in rows) for i, e in enumerate(("E00", "E10", "E01", "E11"))}
ozet = dict(
    n_gorev=len(rows), basari_sayisi=n, basari_orani={e: v / 4434 for e, v in n.items()},
    desenler_E00_E10_E01_E11=dict(sorted(pat.items())),
    baslangicta_basarili=n["E00"],
    yalniz_P_ile_kurtarilan=sum(v for p, v in pat.items() if p[0] == "0" and p[1] == "1"),
    yalniz_zincir_ile_kurtarilan=sum(v for p, v in pat.items() if p[0] == "0" and p[2] == "1"),
    ancak_ikisi_birlikte=sum(v for p, v in pat.items() if p[0] == "0" and p[1] == "0" and p[2] == "0" and p[3] == "1"),
    basari_kaybi_E11=sum(v for p, v in pat.items() if p[0] == "1" and p[3] == "0"),
    varsayim_sinamasi=dict(check),
    not_="E01 dondurulmuş E_MAPPING satırlarında tanım gereği başarısızdır (P etiketi temizlenmeden eşleme yapılamaz).")
json.dump(ozet, open(OUT / "ozet_2x2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(ozet, ensure_ascii=False, indent=1))
