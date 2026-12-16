"""vina14_tavan.py çıktısının çözümlemesi: doğrulama (modeller 1-5 ve dondurulmuş havuz), eşit aday sayılı tavanlar,
eşleşik farklar. Payda 4536 Stage A görevi; havuzu olmayan görev başarısız. Bootstrap havuz_kontrolleri.py ile aynı:
kompleks düzeyi ve 976 küme, 10000 örnek, tohum 20261025.
Kollar (tavan = havuzda RMSD ≤ 2 Å poz var):
  C14 karma havuz (KITE-GA 9 + Vina 5; dondurulmuş)   C_K9 yalnız KITE-GA 9   C_V5 yalnız Vina 5 (dondurulmuş)
  C_V5r, C_V9, C_V14, C_V20: Vina'nın ilk k modeli (ham PDBQT)   C_K9V14: KITE-GA 9 + Vina 14 (23 poz)
Kullanım: python vina14_cozumle.py <DOCKING_ALGORITHM_PROJECT kökü> <vina20_rmsd.jsonl> <çıktı klasörü>"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT, SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
K = ROOT / "KITE"
RES = K / "BENCH_F_KOMPLEKSLER/03_SONUCLAR"
SEED = 20261025

tasks = sorted({(r["pdb_id"], r["tohum"]) for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t")
                if r["kol"] == "h2"})
assert len(tasks) == 4536
P = defaultdict(list)
for r in csv.DictReader(open(K / "artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv", encoding="utf-8"), delimiter="\t"):
    P[(r["pdb_id"], r["seed"])].append(dict(src=r["src"], er=int(r["engine_rank"]),
                                            rmsd=float(r["rmsd"]) if r["rmsd"] not in ("", "nan") else None))
assert len(P) == 4187
V = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, SRC.open(encoding="utf-8"))}
assert set(V) == set(P)
ok = lambda x: x is not None and x <= 2.0

# ---- doğrulama
st = Counter(d["status"] for d in V.values())
diff, cls_diff, none_diff, devmax, mapmax = [], 0, 0, [], []
for key, d in V.items():
    if d["status"] != "ok":
        continue
    mapmax.append(d["map_max_A"])
    devmax += d["pool_coord_dev_A"]
    pool_v = {p["er"]: p["rmsd"] for p in P[key] if p["src"] == "vina"}
    for k, pr in pool_v.items():
        rr = d["rmsd"][k - 1] if k - 1 < len(d["rmsd"]) else None
        if (pr is None) != (rr is None):
            none_diff += 1
        elif pr is not None:
            diff.append(abs(pr - rr))
            cls_diff += ok(pr) != ok(rr)
nmod = Counter(min(d.get("n_models", 0), 20) for d in V.values())


def raw_ok(key, k):
    d = V.get(key)
    if d is None or d["status"] != "ok":
        return False
    return any(ok(x) for x in d["rmsd"][:k])


S = {}
S["C14"] = {t: any(ok(p["rmsd"]) for p in P.get(t, [])) for t in tasks}
S["C_K9"] = {t: any(ok(p["rmsd"]) for p in P.get(t, []) if p["src"] == "kite") for t in tasks}
S["C_V5"] = {t: any(ok(p["rmsd"]) for p in P.get(t, []) if p["src"] == "vina") for t in tasks}
for k in (5, 9, 14, 20):
    S[f"C_V{k}" + ("r" if k == 5 else "")] = {t: raw_ok(t, k) for t in tasks}
S["C_K9V14"] = {t: S["C_K9"][t] or S["C_V14"][t] for t in tasks}

pdbs = sorted({t[0] for t in tasks})
cmap = json.load(open(K / "artifacts/20261010T093951Z_bench_f_select/cluster_map.json", encoding="utf-8"))
cl = defaultdict(list)
for i, p in enumerate(pdbs):
    cl[cmap.get(p, p)].append(i)
cl = list(cl.values())


def cvec(a):
    by = defaultdict(list)
    for t in tasks:
        by[t[0]].append(S[a][t])
    return np.array([np.mean(by[p]) for p in pdbs])


def boot(d, cluster=False, n=10000):
    rng = np.random.default_rng(SEED)
    if not cluster:
        m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    else:
        sums = np.array([d[g].sum() for g in cl])
        cnts = np.array([len(g) for g in cl])
        idx = rng.integers(0, len(cl), (n, len(cl)))
        m = sums[idx].sum(1) / cnts[idx].sum(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def comp(a, b):
    d = cvec(a) - cvec(b)
    return dict(rate_a=round(float(np.mean(cvec(a))), 4), rate_b=round(float(np.mean(cvec(b))), 4),
                diff=round(float(d.mean()), 4), ci95_complex=boot(d), ci95_cluster=boot(d, True),
                only_a=sum(S[a][t] and not S[b][t] for t in tasks), only_b=sum(S[b][t] and not S[a][t] for t in tasks))


rates = {a: dict(rate=round(float(np.mean(cvec(a))), 4), ci95=boot(cvec(a))) for a in S}
comps = {"C14_minus_C_V14 (eşit 14 aday)": comp("C14", "C_V14"),
         "C_K9_minus_C_V9 (eşit 9 aday)": comp("C_K9", "C_V9"),
         "C_K9V14_minus_C_V14 (KITE-GA'nın Vina 14 üstüne katkısı)": comp("C_K9V14", "C_V14"),
         "C_V14_minus_C_V5": comp("C_V14", "C_V5"),
         "C14_minus_C_V5 (adım 1 ile aynı)": comp("C14", "C_V5"),
         "C_V20_minus_C14": comp("C_V20", "C14")}
ozet = dict(note="Ek analiz (sonradan; BENCH_F görülmüş veri). Yalnız tavan (oracle); seçici koşulmadı. Yeni docking yok.",
            dogrulama=dict(durum=dict(st), havuz_vina_poz_karsilastirma=len(diff) + none_diff,
                           rmsd_mutlak_fark_max=round(max(diff), 5), rmsd_mutlak_fark_medyan=round(float(np.median(diff)), 6),
                           basari_sinifi_farki=cls_diff, eslenebilirlik_farki=none_diff,
                           koordinat_sapmasi_max_A=round(max(devmax), 4), pdbqt_sablon_eslesme_max_A=round(max(mapmax), 4),
                           C_V5_dondurulmus_ile_ham_fark=sum(S["C_V5"][t] != S["C_V5r"][t] for t in tasks)),
            vina_model_sayisi_dagilimi=dict(sorted(nmod.items())),
            vina_14ten_az_model=sum(v for k, v in nmod.items() if k < 14),
            oranlar=rates, karsilastirmalar=comps,
            bootstrap=dict(replicates=10000, seed=SEED, n_complexes=len(pdbs), n_clusters=len(cl)))
json.dump(ozet, open(OUT / "vina14_ozet.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(ozet, ensure_ascii=False, indent=1))
