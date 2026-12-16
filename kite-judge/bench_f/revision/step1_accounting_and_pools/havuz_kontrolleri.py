"""ABL-01 (ek, sonradan; yeni koşu yok) ve STAT-01: mevcut havuz kayıtlarından ayırıcı kontroller, kayıp dökümü,
protein kümesine göre bootstrap duyarlılığı. BENCH_F Stage A (1512 kompleks x 3 tohum = 4536 görev); havuzu olmayan
görev başarısızdır (dondurulmuş payda kuralı).
Kaynaklar (salt okunur): KITE/artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv (4187 görevin 14 pozluk havuzu:
poz başına src, engine_rank, h2, cnn, rmsd), BENCH_F 03_SONUCLAR/tum_gorevler.tsv, analiz JSON'ları, KAYIT24,
KITE/artifacts/20261010T093951Z_bench_f_select/cluster_map.json (MMseqs2 %30 küme temsilcisi).
Kollar:
  A0 Vina ilk pozu (engine_rank 1)            A1 KITE-Judge, 14 poz (en yüksek h2)
  A3 GNINA yeniden puanlama, yalnız Vina 5    A4 GNINA yeniden puanlama, 14 poz (en yüksek cnn)
  J_V KITE-Judge yalnız Vina 5 pozu arasında (çıkarım; havuz bağlam öznitelikleri 14 pozluk havuzdan, yeniden eğitim yok)
  J_K KITE-Judge yalnız KITE-GA 9 pozu arasında (aynı uyarı)
  tavanlar: C14, C_V5, C_K9
Bootstrap: kompleks düzeyi, eşleşik, 10000 örnek, tohum 20261025; küme duyarlılığı: küme düzeyinde yeniden örnekleme.
Kullanım: python havuz_kontrolleri.py <DOCKING_ALGORITHM_PROJECT kökü> <çıktı klasörü>"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
K = ROOT / "KITE"
RES = K / "BENCH_F_KOMPLEKSLER/03_SONUCLAR"
rng_seed = 20261025

# ---- görevler ve dondurulmuş kollar
T = defaultdict(dict)                     # (pdb, seed) -> kol -> başarı
B1478 = {}
for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
    T[(r["pdb_id"], r["tohum"])][r["kol"]] = r["basari_2A"] == "1"
    if r["kol"] == "boltz2":
        B1478[(r["pdb_id"], r["tohum"])] = r["birincil_1478"] == "1"
tasks = sorted(k for k, v in T.items() if "h2" in v)
assert len(tasks) == 4536
K24 = {(d["pdb_id"], str(d["seed"])): d["status"] == "ok" and d["rmsd"] is not None and d["rmsd"] <= 2.0
       for d in map(json.loads, open(RES / "KAYIT24_SONRADAN_DUZELTME/rows_boltz2_kayit24.jsonl", encoding="utf-8"))}

# ---- havuzlar
P = defaultdict(list)
for r in csv.DictReader(open(K / "artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv", encoding="utf-8"), delimiter="\t"):
    P[(r["pdb_id"], r["seed"])].append(dict(src=r["src"], er=int(r["engine_rank"]), h2=float(r["h2"]),
                                            cnn=float(r["cnn"]) if r["cnn"] not in ("", "nan") else float("-inf"),
                                            ok=float(r["rmsd"]) <= 2.0 if r["rmsd"] not in ("", "nan") else False))
assert len(P) == 4187


def pick(pool, key, src=None):
    c = [p for p in pool if src is None or p["src"] == src]
    if not c:
        return False
    return max(c, key=lambda p: p[key])["ok"]


ARMS = dict(
    A0=lambda p: any(x["ok"] for x in p if x["src"] == "vina" and x["er"] == 1),
    A1=lambda p: pick(p, "h2"), A3=lambda p: pick(p, "cnn", "vina"), A4=lambda p: pick(p, "cnn"),
    J_V=lambda p: pick(p, "h2", "vina"), J_K=lambda p: pick(p, "h2", "kite"),
    C14=lambda p: any(x["ok"] for x in p), C_V5=lambda p: any(x["ok"] for x in p if x["src"] == "vina"),
    C_K9=lambda p: any(x["ok"] for x in p if x["src"] == "kite"))
S = {a: {t: (f(P[t]) if t in P else False) for t in tasks} for a, f in ARMS.items()}
for a in ("gnina", "vina", "h2", "gnina_pool", "ceiling", "h0"):
    S["frozen_" + a] = {t: T[t].get(a, False) for t in tasks}
# dondurulmuş kollarla tutarlılık (kayıtlar aynı hesaptan gelmeli)
chk = {a: sum(S[a][t] != S["frozen_" + b][t] for t in tasks)
       for a, b in (("A0", "vina"), ("A1", "h2"), ("A4", "gnina_pool"), ("C14", "ceiling"))}

pdbs = sorted({t[0] for t in tasks})
cmap = json.load(open(K / "artifacts/20261010T093951Z_bench_f_select/cluster_map.json", encoding="utf-8"))
clusters = defaultdict(list)
for i, p in enumerate(pdbs):
    clusters[cmap.get(p, p)].append(i)
cl_idx = list(clusters.values())


def cvec(arm, keep=None):
    by = defaultdict(list)
    for t in tasks:
        if keep is None or keep(t):
            by[t[0]].append(S[arm][t])
    return np.array([np.mean(by[p]) if by[p] else np.nan for p in pdbs])


def boot(d, cluster=False, n=10000):
    rng = np.random.default_rng(rng_seed)
    d = np.asarray(d)
    ok = ~np.isnan(d)
    if not cluster:
        x = d[ok]
        m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    else:
        groups = [[i for i in g if ok[i]] for g in cl_idx]
        groups = [g for g in groups if g]
        sums = np.array([d[g].sum() for g in groups])
        cnts = np.array([len(g) for g in groups])
        idx = rng.integers(0, len(groups), (n, len(groups)))
        m = sums[idx].sum(1) / cnts[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def comp(a, b, keep=None):
    va, vb = cvec(a, keep), cvec(b, keep)
    d = va - vb
    ta = [t for t in tasks if keep is None or keep(t)]
    return dict(rate_a=float(np.nanmean(va)), rate_b=float(np.nanmean(vb)), diff=float(np.nanmean(d)),
                ci95_complex=boot(d), ci95_cluster=boot(d, cluster=True),
                only_a=sum(S[a][t] and not S[b][t] for t in ta), only_b=sum(S[b][t] and not S[a][t] for t in ta),
                n_complexes=int((~np.isnan(d)).sum()))


rates = {a: dict(rate=float(np.mean([S[a][t] for t in tasks])), ci95_complex=boot(cvec(a))) for a in ARMS}
comps = {
    "A1_KITE-Judge_minus_A0_Vina (P1)": comp("A1", "A0"),
    "A1_KITE-Judge_minus_GNINA (P2)": comp("A1", "frozen_gnina"),
    "A4_GNINA-pool14_minus_GNINA (secondary)": comp("A4", "frozen_gnina"),
    "A4_GNINA-pool14_minus_A3_GNINA-Vina5": comp("A4", "A3"),
    "A3_GNINA-Vina5_minus_GNINA": comp("A3", "frozen_gnina"),
    "A3_GNINA-Vina5_minus_A0_Vina": comp("A3", "A0"),
    "A1_KITE-Judge14_minus_J_V_KITE-Judge-Vina5": comp("A1", "J_V"),
    "J_V_KITE-Judge-Vina5_minus_A0_Vina": comp("J_V", "A0"),
    "A4_GNINA-pool14_minus_A1_KITE-Judge14": comp("A4", "A1"),
}
# P3 kompleks ve küme bootstrap'ı (Stage B birincil 1478)
for t in tasks:
    S.setdefault("boltz_frozen", {})[t] = T[t].get("boltz2", False)
    S.setdefault("boltz_post", {})[t] = K24.get(t, False)
inB = lambda t: B1478.get(t, False)
comps["P3_frozen_KITE-Judge_minus_Boltz2 (1478)"] = comp("A1", "boltz_frozen", inB)
comps["P3_posthoc_KITE-Judge_minus_Boltz2 (1478)"] = comp("A1", "boltz_post", inB)

# kayıp dökümü (Stage A): hazırlık/çıktı yok, havuzda yakın-doğal yok, var ama ilk sırada değil, başarı
dec = dict(no_pool=sum(t not in P for t in tasks),
           pool_without_near_native=sum(t in P and not S["C14"][t] for t in tasks),
           near_native_not_ranked_first=sum(S["C14"][t] and not S["A1"][t] for t in tasks),
           near_native_ranked_first=sum(S["A1"][t] for t in tasks))
assert sum(dec.values()) == 4536
nopool_status = defaultdict(int)
for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
    if r["kol"] == "h2" and (r["pdb_id"], r["tohum"]) not in P:
        nopool_status[r["durum"]] += 1

out = dict(note="Ek analiz (sonradan, BENCH_F görülmüş veri). Yeni docking veya eğitim yok. J_V ve J_K yeniden eğitilmemiş "
                "KITE-Judge'ın alt havuzda çıkarımıdır; havuz bağlam öznitelikleri 14 pozluk havuzdan hesaplanmıştır.",
           n_tasks=4536, n_complexes=len(pdbs), n_clusters=len(cl_idx), dondurulmus_tutarlilik_fark=chk,
           rates=rates, comparisons=comps, loss_decomposition=dec,
           loss_decomposition_fraction={k: v / 4536 for k, v in dec.items()}, no_pool_status=dict(nopool_status),
           bootstrap=dict(unit="complex (cluster for ci95_cluster)", replicates=10000, seed=rng_seed))
json.dump(out, open(OUT / "havuz_kontrolleri.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
