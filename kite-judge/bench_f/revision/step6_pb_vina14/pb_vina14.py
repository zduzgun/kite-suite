"""v3 revizyon talimatı 26.10.2026, R2 (sonradan / post hoc; yeni docking, yeni seçim ya da yeni skor yok): GNINA'nın Vina'nın
kendi ilk 14 pozu (G_V14) ve ilk 5 pozu (G_V5) üzerinden seçtiği top-1 pozların PoseBusters geçerliliği ve ortak başarı
(RMSD <= 2 Å ve PoseBusters geçerli); karma 14 pozluk havuzun dondurulmuş GNINA kolu (A4 = gnina_pool) ile eşleşik karşılaştırma.

Seçim kuralları gnina_vina14.py ile aynıdır (en yüksek CNNscore, eşitlikte küçük Vina sırası); geçersiz seçilmiş pozun yerine
başka poz konmaz, minimizasyon yok.
PoseBusters çağrısı dondurulmuş Stage A ile aynı (KITE/tools/bench_f/f3_rows.py initialize_worker ve pose_result): sürüm 0.6.5,
config="dock", mol_true=None, max_workers=0, energy_ratio num_threads=1; reseptör F2 prepared/repaired.pdb (arşivde
00_HAM_GIRDILER/<PDB>/reseptor_hazirlanmis.pdb, build_kompleks.py copy2 ile); molekül SDMolSupplier(removeHs=False);
geçerli = raporun bütün sütunları doğru (NaN yanlış). Eşleme başarısız (RMSD yok) pozda PB koşulmaz ve geçersiz sayılır (f3_rows).
Poz kaynağı: Vina sırası <= 5 ise havuzdaki ranked_poses.sdf pozu (dondurulmuş PB'nin aldığı molekülün kendisi); 6-14 ise
gnina_vina14 'hazirla' adımında pose_mol ile yeniden kurulmuş poz (gnina_vina14 iş klasörü poz/<PDB>_<tohum>.sdf, VINA_RANK).
Doğrulama kapıları: (1) dondurulmuş vina kolunun pozunda (havuz SDF'si, motor ve MOTOR_ICI_SIRA ile) yeni PB kararı
  tum_gorevler.tsv pb_gecerli ile her görevde aynı; (2) aynı Vina sırasının yeniden kurulmuş pozunda PB = havuz pozunda PB.
Payda: Stage A 4536 görev (1512 kompleks x 3 tohum); havuzu ya da Vina pozu olmayan görev başarısız.
Bootstrap: gnina_vina14.py ile aynı (kompleks içi tohum ortalaması, eşleşik kompleks bootstrap'ı 10000 örnek, tohum 20261025;
  küme duyarlılığı küme toplamları / küme sayımları).
Kullanım (WSL, eval_venv):
  python pb_vina14.py kos     <DOCKING_ALGORITHM_PROJECT kökü> <gnina_vina14 iş klasörü> <iş klasörü> [işçi] [sınır]
  python pb_vina14.py cozumle <DOCKING_ALGORITHM_PROJECT kökü> <gnina_vina14 iş klasörü> <vina20_rmsd.jsonl.gz> <iş klasörü> <çıktı>"""
import csv
import gzip
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MODE, ROOT = sys.argv[1], Path(sys.argv[2])
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
G14 = ROOT / "KITE2/artifacts/20261026T103054Z_gnina_vina14/sonuc/gnina_vina14_gorevler.tsv.gz"
RNG_SEED = 20261025
MOTOR = {"AutoDock Vina": "vina", "KITE-GA": "kite"}


def frozen_rows():
    T = defaultdict(dict)
    for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
        T[(r["pdb_id"], r["tohum"])][r["kol"]] = r
    return T


def cnn_scores(gwork, key):
    f = Path(gwork) / "skor" / f"{key[0]}_{key[1]}.tsv"
    if not f.exists():
        return None
    return [dict(rank=int(r["vina_rank"]), cnn=float(r["CNNscore"])) for r in csv.DictReader(open(f), delimiter="\t")]


def pick(rows, ranks):
    c = [r for r in rows if r["rank"] in ranks]
    return min(c, key=lambda r: (-r["cnn"], r["rank"]))["rank"] if c else None


def sdf_prop(path, name):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(">") and f"<{name}>" in line:
            return lines[i + 1].strip()
    return None


def plan():
    """Görev başına PB'si gereken pozlar: kapı (havuz ve yeniden kurulmuş vina kolu pozu), G_V14 ve G_V5 seçimleri."""
    T = frozen_rows()
    sel = {(r["pdb_id"], r["seed"]): r for r in csv.DictReader(gzip.open(G14, "rt"), delimiter="\t")}
    assert len(sel) == 4536
    gwork = Path(sys.argv[3])
    jobs = defaultdict(list)
    for key, s in sel.items():
        rows = cnn_scores(gwork, key)
        if not rows:
            continue
        need = {}
        v = T[key]["vina"]
        if v["durum"] == "ok":
            src = MOTOR[v["poz_ureten_motor"]]
            r = int(sdf_prop(BF / v["ligand_sdf"], "MOTOR_ICI_SIRA"))
            need[("havuz", src, r)] = "kapi_dondurulmus_vina"
            if src == "vina" and r <= len(rows):
                need[("yeniden", "vina", r)] = "kapi_yeniden_kurulum"
        k14 = int(s["gnina_vina14_rank"])
        need.setdefault(("havuz", "vina", k14) if k14 <= 5 else ("yeniden", "vina", k14), "G_V14")
        k5 = pick(rows, set(range(1, 6)))
        need.setdefault(("havuz", "vina", k5), "G_V5")
        jobs[key[0]].append(dict(seed=key[1], need=[list(n) for n in need]))
    return jobs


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
    pdb, tasks, gwork = arg
    rec = BF / "00_HAM_GIRDILER" / pdb / "reseptor_hazirlanmis.pdb"
    # PB.bust Path verildiğinde reseptörü her çağrıda safe_load_mol(config loading.mol_cond) ile yükler; burada aynı çağrı
    # kompleks başına bir kez yapılır ve her pozda kopyası verilir (/mnt/d okuma maliyeti; sonuç kapı 1 ile denetlenir)
    rec_mol = safe_load_mol(path=rec, **PB.config.get("loading", {}).get("mol_cond", {}))
    out = []
    for t in tasks:
        seed = t["seed"]
        pool = [m for m in Chem.SDMolSupplier(str(BF / "05_HAM_CIKTILAR" / pdb / seed / "KITE_VINA_HAVUZ/ranked_poses.sdf"),
                                              removeHs=False) if m is not None]
        pool = {(m.GetProp("KITE_JUDGE_SOURCE"), int(m.GetProp("KITE_JUDGE_ENGINE_RANK"))): m for m in pool}
        rebuilt = {int(m.GetProp("VINA_RANK")): m for m in
                   Chem.SDMolSupplier(str(Path(gwork) / "poz" / f"{pdb}_{seed}.sdf"), removeHs=False) if m is not None}
        for kind, src, rank in t["need"]:
            mol = pool.get((src, rank)) if kind == "havuz" else rebuilt.get(rank)
            row = dict(pdb_id=pdb, seed=seed, kaynak=kind, motor=src, sira=rank)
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
    return pdb, out


if MODE == "kos":
    gwork, WORK = Path(sys.argv[3]), Path(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    WORK.mkdir(parents=True, exist_ok=True)
    jobs = plan()
    res = WORK / "pb_satirlari.jsonl"
    done = {json.loads(l)["pdb_id"] for l in open(res)} if res.exists() else set()
    todo = [(p, jobs[p], str(gwork)) for p in sorted(jobs) if p not in done][:limit]
    print(f"plan: {len(jobs)} kompleks, {sum(len(v) for v in jobs.values())} görev, "
          f"{sum(len(t['need']) for v in jobs.values() for t in v)} poz; kalan {len(todo)} kompleks", flush=True)
    with open(res, "a") as f, ProcessPoolExecutor(workers, initializer=init) as ex:
        for i, (pdb, rows) in enumerate(ex.map(run_pdb, todo, chunksize=1), 1):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i, "kompleks", flush=True)
    print("kos bitti", flush=True)

elif MODE == "cozumle":
    gwork, v20, WORK, OUT = Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6])
    OUT.mkdir(parents=True, exist_ok=True)
    T = frozen_rows()
    sel = {(r["pdb_id"], r["seed"]): r for r in csv.DictReader(gzip.open(G14, "rt"), delimiter="\t")}
    tasks = sorted(sel)
    assert len(tasks) == 4536
    R20 = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, gzip.open(v20, "rt"))}
    PBR = {}
    for r in map(json.loads, open(WORK / "pb_satirlari.jsonl")):
        PBR[(r["pdb_id"], r["seed"], r["kaynak"], r["motor"], r["sira"])] = r
    errors = [r for r in PBR.values() if r["durum"] != "ok"]

    # kapı 1 ve 2
    g1 = dict(n=0, uyusmayan=[])
    g2 = dict(n=0, uyusmayan=[])
    for t in tasks:
        v = T[t]["vina"]
        if v["durum"] != "ok" or not cnn_scores(gwork, t):
            continue
        src, r = MOTOR[v["poz_ureten_motor"]], int(sdf_prop(BF / v["ligand_sdf"], "MOTOR_ICI_SIRA"))
        a = PBR.get((t[0], t[1], "havuz", src, r))
        g1["n"] += 1
        if a is None or a["pb_gecerli"] != (v["pb_gecerli"] == "1"):
            g1["uyusmayan"].append([t[0], t[1], None if a is None else a["pb_gecerli"], v["pb_gecerli"]])
        b = PBR.get((t[0], t[1], "yeniden", "vina", r))
        if src == "vina" and b is not None:
            g2["n"] += 1
            if a is None or b["pb_gecerli"] != a["pb_gecerli"]:
                g2["uyusmayan"].append([t[0], t[1], r])

    S = defaultdict(dict)       # kol -> görev -> dict(geo, pb, ortak)
    task_rows = []
    for t in tasks:
        rows, rm = cnn_scores(gwork, t), R20.get(t)
        for arm, ranks in (("G_V14", range(1, 15)), ("G_V5", range(1, 6))):
            k = pick(rows, set(ranks)) if rows else None
            rmsd = rm["rmsd"][k - 1] if (k and rm) else None
            if k is None:
                durum, pb = "GOREV_BASARISIZ", False
            elif rmsd is None:
                durum, pb = "E_MAPPING", False          # f3_rows: eşleme hatasında PB koşulmaz
            else:
                kind = "havuz" if k <= 5 else "yeniden"
                p = PBR.get((t[0], t[1], kind, "vina", k))
                if p is None or p["durum"] != "ok":
                    raise RuntimeError(f"PB sonucu eksik: {t} {arm} {k}")
                durum, pb = "ok", p["pb_gecerli"]
            geo = rmsd is not None and rmsd <= 2.0
            S[arm][t] = dict(geo=geo, pb=bool(pb), ortak=bool(geo and pb), var=durum in ("ok", "E_MAPPING"))
            task_rows.append(dict(pdb_id=t[0], seed=t[1], kol=arm, vina_sira=k, poz_kaynagi=(None if k is None else
                                  ("havuz" if k <= 5 else "yeniden_kurulum")), durum=durum,
                                  rmsd_A=None if rmsd is None else round(rmsd, 4), basari_2A=int(geo),
                                  pb_gecerli=int(bool(pb)), ortak_basari=int(geo and pb),
                                  pb_basarisiz_testler=";".join(PBR[(t[0], t[1], "havuz" if k <= 5 else "yeniden", "vina", k)]
                                                                ["basarisiz_testler"]) if durum == "ok" else ""))
        for arm, kol in (("A4", "gnina_pool"), ("A0", "vina")):
            r = T[t][kol]
            geo, pb = r["basari_2A"] == "1", r["pb_gecerli"] == "1"
            S[arm][t] = dict(geo=geo, pb=pb, ortak=geo and pb, var=r["durum"] in ("ok", "E_MAPPING"))

    pdbs = sorted({t[0] for t in tasks})
    cmap = json.load(open(K / "artifacts/20261010T093951Z_bench_f_select/cluster_map.json", encoding="utf-8"))
    clusters = defaultdict(list)
    for i, p in enumerate(pdbs):
        clusters[cmap.get(p, p)].append(i)
    cl_idx = list(clusters.values())

    def cvec(arm, f):
        by = defaultdict(list)
        for t in tasks:
            by[t[0]].append(S[arm][t][f])
        return np.array([np.mean(by[p]) for p in pdbs])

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
        return dict(diff=float(d.mean()), ci95_complex=boot(d), ci95_cluster=boot(d, cluster=True),
                    only_a=sum(S[a][t][f] and not S[b][t][f] for t in tasks),
                    only_b=sum(S[b][t][f] and not S[a][t][f] for t in tasks), n_complexes=len(pdbs))

    arms = ("G_V14", "A4", "G_V5", "A0")
    rates = {a: dict(geometrik=float(np.mean([S[a][t]["geo"] for t in tasks])),
                     pb_gecerli_tum_gorevler=float(np.mean([S[a][t]["pb"] for t in tasks])),
                     pb_gecerli_pozu_olan=float(np.mean([S[a][t]["pb"] for t in tasks if S[a][t]["var"]])),
                     n_pozu_olan=int(sum(S[a][t]["var"] for t in tasks)),
                     ortak=float(np.mean([S[a][t]["ortak"] for t in tasks])),
                     ortak_ci95_complex=boot(cvec(a, "ortak"))) for a in arms}
    fail_hist = defaultdict(int)
    for r in task_rows:
        if r["kol"] == "G_V14" and r["durum"] == "ok" and not r["pb_gecerli"]:
            for c in r["pb_basarisiz_testler"].split(";"):
                fail_hist[c] += 1
    res = dict(
        not_="Sonradan (post hoc) ek analiz; BENCH_F sonuçları görülmüştü. Yeni docking/seçim/skor yok; yalnız PoseBusters 0.6.5.",
        n_gorev=len(tasks), n_kompleks=len(pdbs), pb_hata=len(errors),
        kapi1_dondurulmus_vina_pb=dict(n=g1["n"], uyusmayan=len(g1["uyusmayan"]), ornek=g1["uyusmayan"][:10]),
        kapi2_yeniden_kurulum_pb=dict(n=g2["n"], uyusmayan=len(g2["uyusmayan"]), ornek=g2["uyusmayan"][:10]),
        oranlar=rates,
        karsilastirmalar={"A4_eksi_G_V14_ortak": comp("A4", "G_V14", "ortak"),
                          "A4_eksi_G_V14_geometrik": comp("A4", "G_V14", "geo"),
                          "G_V14_eksi_G_V5_ortak": comp("G_V14", "G_V5", "ortak"),
                          "A4_eksi_G_V5_ortak": comp("A4", "G_V5", "ortak")},
        G_V14_pb_basarisiz_test_dagilimi=dict(sorted(fail_hist.items(), key=lambda x: -x[1])),
        bootstrap=dict(ornek=10000, tohum=RNG_SEED, yontem="kompleks içi tohum ortalaması, eşleşik kompleks; küme duyarlılığı"),
    )
    (OUT / "pb_vina14_ozet.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with gzip.open(OUT / "pb_vina14_gorevler.tsv.gz", "wt") as f:
        w = csv.DictWriter(f, fieldnames=list(task_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(task_rows)
    print(json.dumps(res, indent=1, ensure_ascii=False))
