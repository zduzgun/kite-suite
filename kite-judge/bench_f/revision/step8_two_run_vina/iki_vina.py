"""Google derin incelemesi önerisi (sonradan / post hoc; yeni docking yok, yeni GNINA koşusu yok): eşit hesap süresine
yaklaşan kontrol. Her Stage A görevinde (kompleks, tohum s) AutoDock Vina havuzu, aynı girdilerle aynı ayarlarla koşulmuş
iki bağımsız Vina çalıştırmasından kurulur: tohum s ve döngüsel komşu tohum s' (20261201 -> 20261202 -> 20261203 -> 20261201).
  V7x2  : s'nin ilk 7 modu + s''nün ilk 7 modu (en çok 14 poz, iki Vina koşusu)
  V14x2 : s'nin ilk 14 modu + s''nün ilk 14 modu (en çok 28 poz, iki Vina koşusu)
Arama süresi (özetteki arama_suresi, görev başına toplamlar): üretim kampanyasında iki Vina koşusu da ölçülmüştür ve
karma havuzun aramalarının (KITE-GA + Vina) yaklaşık 1,5 katı toplam süre kullanır. Yani bu kontrol Vina'ya karma havuzdan
daha çok arama süresi verir. Önceki sürümdeki 73,8 s ve 101,4 s ortancaların toplamıydı (23,1 + 50,7 ve 2 x 50,7).
GNINA: gnina_vina14 'kos' adımındaki CNNscore'lar (Vina modları 1-14, üç tohum; --score_only her pozu ayrı puanlar).
Seçim: en yüksek CNNscore; eşitlikte kendi tohumu, sonra küçük Vina sırası. RMSD: vina20_rmsd (dondurulmuş RMSD işlevi).
PoseBusters: pb_vina14 ile aynı ayarlar (0.6.5, dock, reseptör reseptor_hazirlanmis.pdb, safe_load_mol bir kez); var olan
PB satırları yeniden kullanılır, eksikler hesaplanır. Poz kaynağı: sıra <= 5 havuz SDF'i, 6-14 pose_mol ile yeniden kurulmuş.
Karşılaştırma: dondurulmuş A4 (GNINA, karma 14 havuz) ile eşleşik; paydalar 4536 görev / 1512 kompleks; bootstrap tohum
20261025, 10000 örnek, kompleks ve küme düzeyi. Bir görevin kendi Vina poz yoksa başarısız; yalnız komşunun Vina pozu
yoksa yalnız kendi pozları kullanılır (sayısı raporlanır).
Kullanım (WSL, eval_venv):
  python iki_vina.py kos     <kök> <gnina_vina14 iş> <pb_vina14 iş> <vina20_rmsd.jsonl.gz> <iş klasörü> [işçi]
  python iki_vina.py cozumle <kök> <gnina_vina14 iş> <pb_vina14 iş> <vina20_rmsd.jsonl.gz> <iş klasörü> <çıktı>"""
import csv
import gzip
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODE, ROOT = sys.argv[1], Path(sys.argv[2])
GW, PBW, V20, WORK = Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
SEEDS = ["20261201", "20261202", "20261203"]
PARTNER = {s: SEEDS[(i + 1) % 3] for i, s in enumerate(SEEDS)}
VARIANTS = {"V7x2": 7, "V14x2": 14}
RNG_SEED = 20261025


def cnn(pdb, seed):
    f = GW / "skor" / f"{pdb}_{seed}.tsv"
    if not f.exists():
        return None
    return {int(r["vina_rank"]): float(r["CNNscore"]) for r in csv.DictReader(open(f), delimiter="\t")}


def tasks_all():
    T = defaultdict(dict)
    for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
        T[(r["pdb_id"], r["tohum"])][r["kol"]] = r
    tasks = sorted(k for k, v in T.items() if "h2" in v)
    assert len(tasks) == 4536
    return T, tasks


def select(pdb, seed, cap):
    """(cnn, seçilen tohum, sıra) ya da None; aday sayıları"""
    own, oth = cnn(pdb, seed), cnn(pdb, PARTNER[seed])
    if not own:
        return None, 0, 0
    c = [(-v, 0, k, seed) for k, v in own.items() if k <= cap]
    n_oth = 0
    if oth:
        c += [(-v, 1, k, PARTNER[seed]) for k, v in oth.items() if k <= cap]
        n_oth = sum(1 for k in oth if k <= cap)
    best = min(c)
    return (best[3], best[2]), sum(1 for k in own if k <= cap), n_oth


def pb_key(pdb, seed, rank):
    return (pdb, seed, "havuz" if rank <= 5 else "yeniden", "vina", rank)


def load_pb():
    out = {}
    for f in (PBW / "pb_satirlari.jsonl", WORK / "pb_ek.jsonl"):
        if f.exists():
            for r in map(json.loads, open(f)):
                out[(r["pdb_id"], r["seed"], r["kaynak"], r["motor"], r["sira"])] = r
    return out


def init():
    import logging
    from rdkit import RDLogger
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog("rdApp.*")
    import posebusters
    if posebusters.__version__ != "0.6.5":
        raise RuntimeError("E_PB_VERSION")
    global PB
    PB = posebusters.PoseBusters(config="dock", max_workers=0)
    for m in PB.config["modules"]:
        if m.get("function") == "energy_ratio":
            m.setdefault("parameters", {})["num_threads"] = 1


def run_pdb(arg):
    from posebusters.tools.loading import safe_load_mol
    from rdkit import Chem
    pdb, keys = arg
    rec = BF / "00_HAM_GIRDILER" / pdb / "reseptor_hazirlanmis.pdb"
    rec_mol = safe_load_mol(path=rec, **PB.config.get("loading", {}).get("mol_cond", {}))
    out = []
    for _, seed, kind, _, rank in keys:
        if kind == "havuz":
            ms = [m for m in Chem.SDMolSupplier(str(BF / "05_HAM_CIKTILAR" / pdb / seed / "KITE_VINA_HAVUZ/ranked_poses.sdf"),
                                                removeHs=False) if m is not None]
            mol = {(m.GetProp("KITE_JUDGE_SOURCE"), int(m.GetProp("KITE_JUDGE_ENGINE_RANK"))): m for m in ms}.get(("vina", rank))
        else:
            ms = [m for m in Chem.SDMolSupplier(str(GW / "poz" / f"{pdb}_{seed}.sdf"), removeHs=False) if m is not None]
            mol = {int(m.GetProp("VINA_RANK")): m for m in ms}.get(rank)
        row = dict(pdb_id=pdb, seed=seed, kaynak=kind, motor="vina", sira=rank)
        if mol is None:
            out.append(dict(row, durum="POZ_YOK", pb_gecerli=None, basarisiz_testler=None))
            continue
        try:
            table = PB.bust(mol_pred=mol, mol_cond=Chem.Mol(rec_mol) if rec_mol is not None else rec, mol_true=None,
                            full_report=False)
            if len(table) != 1 or not len(table.columns):
                raise RuntimeError("E_PB_REPORT_SCHEMA")
            flags = table.fillna(False).astype(bool).iloc[0]
            out.append(dict(row, durum="ok", pb_gecerli=bool(flags.all()),
                            basarisiz_testler=[str(c) for c, v in flags.items() if not v]))
        except Exception as e:  # noqa: BLE001
            out.append(dict(row, durum=f"PB_HATA {type(e).__name__}: {e}"[:200], pb_gecerli=None, basarisiz_testler=None))
    return out


R20 = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, gzip.open(V20, "rt"))}


def rmsd_of(pdb, seed, rank):
    d = R20.get((pdb, seed))
    return d["rmsd"][rank - 1] if d and rank - 1 < len(d["rmsd"]) else None


def arama_suresi():
    """Görev başına arama süresi: karma havuz (KITE-GA + Vina, görev tohumu) ve iki Vina koşusu (görev ve komşu tohum).
    Üretim (4188 görev, heterojen düğümler) iki koşuyu da ölçmüştür; 60 komplekslik iş istasyonu ölçümü tek tohumdur,
    ikinci koşunun süresi birincininki kabul edilir."""
    t = {}
    with open(BF / "03_SONUCLAR/tum_motorlar_hiz_tablosu.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            t[(r["pdb_id"], r["seed"])] = (float(r["kite_h0_ga_s"]), float(r["vina_s"]))
    havuz = [g + v for g, v in t.values()]
    iki = [v + t[(p, PARTNER[s])][1] for (p, s), (g, v) in t.items()]
    ist = json.load(open(K / "artifacts/20261019T053000Z_fair_timing_v2/timing_rows.json", encoding="utf-8"))
    ist_havuz = [r["kite_judge"]["kite_s"] + r["kite_judge"]["vina_s"] for r in ist]
    ist_iki = [2 * r["kite_judge"]["vina_s"] for r in ist]

    def oz(x):
        return dict(ortanca_s=round(float(np.median(x)), 2), toplam_saat=round(sum(x) / 3600, 2))

    return dict(uretim=dict(n_gorev=len(t), karma_havuz_aramalari=oz(havuz), iki_vina=oz(iki),
                            toplam_orani=round(sum(iki) / sum(havuz), 3)),
                istasyon_60=dict(n_kompleks=len(ist), karma_havuz_aramalari=oz(ist_havuz), iki_vina_varsayim=oz(ist_iki),
                                 toplam_orani=round(sum(ist_iki) / sum(ist_havuz), 3)))


if MODE == "kos":
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 12
    WORK.mkdir(parents=True, exist_ok=True)
    T, tasks = tasks_all()
    have = load_pb()
    need = defaultdict(set)
    for pdb, seed in tasks:
        for cap in VARIANTS.values():
            sel, _, _ = select(pdb, seed, cap)
            if sel and rmsd_of(pdb, sel[0], sel[1]) is not None:      # eşleme hatasında PB koşulmaz (f3_rows)
                k = pb_key(pdb, sel[0], sel[1])
                if k not in have:
                    need[pdb].add(k)
    todo = sorted((p, sorted(v)) for p, v in need.items())
    print("eksik PB pozu", sum(len(v) for _, v in todo), "kompleks", len(todo), flush=True)
    with open(WORK / "pb_ek.jsonl", "a") as f, ProcessPoolExecutor(workers, initializer=init) as ex:
        for i, rows in enumerate(ex.map(run_pdb, todo, chunksize=1), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, flush=True)
    print("kos bitti", flush=True)

elif MODE == "cozumle":
    OUT = Path(sys.argv[7])
    OUT.mkdir(parents=True, exist_ok=True)
    T, tasks = tasks_all()
    PBR = load_pb()
    S = defaultdict(dict)
    rows, n_only_own = [], defaultdict(int)
    for t in tasks:
        pdb, seed = t
        for name, cap in VARIANTS.items():
            sel, n_own, n_oth = select(pdb, seed, cap)
            if sel and n_oth == 0:
                n_only_own[name] += 1
            ceil = False
            for s_, n_ in ((seed, n_own), (PARTNER[seed], n_oth)):
                for k in range(1, n_ + 1):
                    v = rmsd_of(pdb, s_, k)
                    ceil = ceil or (v is not None and v <= 2.0)
            if sel is None:
                geo, pb, durum = False, False, "GOREV_BASARISIZ"
            else:
                v = rmsd_of(pdb, sel[0], sel[1])
                if v is None:
                    geo, pb, durum = False, False, "E_MAPPING"
                else:
                    p = PBR.get(pb_key(pdb, sel[0], sel[1]))
                    if p is None or p["durum"] != "ok":
                        raise RuntimeError(f"PB eksik {t} {name} {sel}")
                    geo, pb, durum = v <= 2.0, bool(p["pb_gecerli"]), "ok"
            S[name][t] = dict(geo=geo, joint=geo and pb, ceil=ceil)
            rows.append(dict(pdb_id=pdb, seed=seed, kol=name, secilen_tohum=sel[0] if sel else "",
                             vina_sira=sel[1] if sel else "", kendi_poz=n_own, komsu_poz=n_oth, durum=durum,
                             basari_2A=int(geo), ortak_basari=int(geo and pb), tavan=int(ceil)))
        a4 = T[t]["gnina_pool"]
        S["A4"][t] = dict(geo=a4["basari_2A"] == "1", joint=a4["basari_2A"] == "1" and a4["pb_gecerli"] == "1",
                          ceil=T[t]["ceiling"]["basari_2A"] == "1")
    pdbs = sorted({t[0] for t in tasks})
    cmap = json.load(open(K / "artifacts/20261010T093951Z_bench_f_select/cluster_map.json", encoding="utf-8"))
    cl = defaultdict(list)
    for i, p in enumerate(pdbs):
        cl[cmap.get(p, p)].append(i)
    cl_idx = list(cl.values())

    def cvec(a, f):
        by = defaultdict(list)
        for t in tasks:
            by[t[0]].append(S[a][t][f])
        return np.array([np.mean(by[p]) for p in pdbs], dtype=float)

    def boot(d, cluster=False, n=10000):
        rng = np.random.default_rng(RNG_SEED)
        if not cluster:
            m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
        else:
            sums = np.array([d[g].sum() for g in cl_idx])
            cnts = np.array([len(g) for g in cl_idx])
            idx = rng.integers(0, len(cl_idx), (n, len(cl_idx)))
            m = sums[idx].sum(1) / cnts[idx].sum(1)
        return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

    def comp(a, b, f):
        d = cvec(a, f) - cvec(b, f)
        return dict(fark=float(d.mean()), ci95_complex=boot(d), ci95_cluster=boot(d, True),
                    only_a=sum(S[a][t][f] and not S[b][t][f] for t in tasks),
                    only_b=sum(S[b][t][f] and not S[a][t][f] for t in tasks))

    res = dict(not_="Sonradan; iki bağımsız AutoDock Vina koşusunun havuzu (yeni docking yok), GNINA --score_only seçimi.",
               arama_suresi=arama_suresi(),
               yalniz_kendi_pozlari=dict(n_only_own), n_gorev=len(tasks), n_kompleks=len(pdbs),
               oranlar={a: {f: float(np.mean([S[a][t][f] for t in tasks])) for f in ("geo", "joint", "ceil")}
                        for a in ("A4", *VARIANTS)},
               karsilastirmalar={f"A4_eksi_{v}_{f}": comp("A4", v, f) for v in VARIANTS for f in ("geo", "joint", "ceil")})
    (OUT / "iki_vina_ozet.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with gzip.open(OUT / "iki_vina_gorevler.tsv.gz", "wt") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(res, indent=1, ensure_ascii=False))
