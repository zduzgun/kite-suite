"""Revizyon talimatı 26.10.2026, madde 4 (P1, tür A, sonradan; yeni docking yok): GNINA 1.3.3 yeniden puanlamasının
Vina'nın kendi ilk 14 pozu üzerinde seçimi, karma 14 pozluk havuzun (KITE-GA 9 + Vina 5) GNINA seçimiyle eşleşik karşılaştırma.
Soru: karma havuzun GNINA ile ulaştığı ilk poz başarısı, eşit üst sınırlı (en çok 14) Vina havuzunun GNINA seçimine göre korunuyor mu?

Kaynaklar (salt okunur):
  KITE/BENCH_F_KOMPLEKSLER/05_HAM_CIKTILAR/<PDB>/<tohum>/VINA_HAM_PDBQT/poses.pdbqt   Vina 1.2.7, en çok 20 mod (aynı koşu)
  .../KITE_VINA_HAVUZ/ranked_poses.sdf    havuz; Vina 1. pozu molekül şablonu (H dahil, kite_judge pose_mol)
  KITE/BENCH_F_KOMPLEKSLER/00_HAM_GIRDILER/<PDB>/docking_girdileri/receptor.pdbqt      üretimdeki reseptör
  KITE/artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv   havuz pozlarının dondurulmuş CNN skoru ve RMSD'si
  KITE/BENCH_F_KOMPLEKSLER/03_SONUCLAR/tum_gorevler.tsv              dondurulmuş kollar (gnina_pool = A4)
  kite-judge bench_f/revision/step3_equal_size_pool/task_level/vina20_rmsd.jsonl.gz   20 modun RMSD'si (f3_rows.mapped_rmsd)
  KITE/artifacts/20261010T093951Z_bench_f_select/cluster_map.json    protein kümeleri (küme bootstrap'ı)
Poz kurulumu: üretimdeki havuz SDF'iyle aynı kurgu (kite_judge dock_pipeline.pose_mol ve kite_lib.model_params, burada
kopyalandı): sorgu ligandı (query.sdf, query.pdbqt) PDBQT ağır atomlarına burulmalarla uydurulur, apolar H'ler bu iç
geometriden, polar H'ler PDBQT'den gelir; uydurma 0,05 Å'u ya da polar H bağ sapması 0,1 Å'u aşarsa yalnız ağır atomlar.
GNINA CNN skoru H konumlarına duyarlıdır (H'leri RDKit ile yeniden kurmak skoru değiştirir; tanı 26.10.2026, README).
GNINA: üretimdeki havuz yeniden puanlamasıyla aynı ikili (SHA256 3340c1f4...), aynı komut
  gnina -r receptor.pdbqt -l <pozlar.sdf> --score_only --cpu 1 --no_gpu   (CNN ve diğer ayarlar varsayılan, minimizasyon yok)
  ve aynı çıktı ayrıştırma (f2_arms.rescore_rows). Seçim: en yüksek CNNscore, eşitlikte en küçük Vina sırası.
Doğrulama kapıları: (1) Vina 1-5 pozlarında yeni CNNscore, dondurulmuş pool_rows CNN değeriyle aynı (|fark| <= 1e-4);
  (2) yalnız Vina 1-5 üzerinden yeni seçim, dondurulmuş A3 kolunu (0.536) görev görev yeniden üretir.
Payda: Stage A 4536 görev (1512 kompleks x 3 tohum); havuzu ya da Vina pozu olmayan görev başarısız.
Bootstrap: kompleks içinde üç tohum ortalanır, eşleşik kompleks bootstrap'ı 10000 örnek, tohum 20261025;
  küme duyarlılığı havuz_kontrolleri.py ile aynı (küme toplamları / küme sayımları).
Kullanım (WSL, eval_venv):
  python gnina_vina14.py hazirla <DOCKING_ALGORITHM_PROJECT kökü> <iş klasörü> [işçi]
  python gnina_vina14.py kos     <DOCKING_ALGORITHM_PROJECT kökü> <iş klasörü> <gnina ikilisi> [işçi] [sınır]
  python gnina_vina14.py cozumle <DOCKING_ALGORITHM_PROJECT kökü> <iş klasörü> <vina20_rmsd.jsonl.gz> <çıktı klasörü>"""
import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

MODE, ROOT, WORK = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
NMAX = 14
GNINA_SHA = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"
RNG_SEED = 20261025


def pool_keys():
    P = defaultdict(list)
    for r in csv.DictReader(open(K / "artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv", encoding="utf-8"),
                            delimiter="\t"):
        P[(r["pdb_id"], r["seed"])].append(r)
    assert len(P) == 4187
    return P


FIT_MAX_A, H_BOND_TOL = 0.05, 0.1      # KITE/tools/kite_lib.py ile aynı


def model_params(lig, ctx, blk):
    """KITE/tools/kite_lib.model_params ile aynı: ağır atomlara lig.fit, tam xyz lig.build, polar H'ler PDBQT'den."""
    from kitedock import evalkit
    atoms = evalkit.pdbqt_atoms(blk)
    if len(atoms) != len(lig.pdbqt_order):
        raise ValueError("model atom sayısı sorgu PDBQT'siyle uyuşmuyor")
    h = np.array([evalkit.xyz_of(atoms[j]) for j in ctx.heavy_pos])
    rv, tr, to, fit = lig.fit(h)
    xyz = lig.build(rv, tr, to)
    hdev = 0.0
    for n, idx in enumerate(lig.pdbqt_order):
        a = lig.mol.GetAtomWithIdx(int(idx))
        if a.GetAtomicNum() != 1:
            continue
        nb = a.GetNeighbors()[0].GetIdx()
        q = np.array(evalkit.xyz_of(atoms[n]))
        d0 = float(np.linalg.norm(lig.xyz0[idx] - lig.xyz0[nb]))
        hdev = max(hdev, abs(float(np.linalg.norm(q - xyz[nb])) - d0))
        xyz[idx] = q
    return xyz, fit, hdev


def pose_mol(lig, ctx, blk):
    """kite_judge/dock_pipeline.pose_mol ile aynı: tam (H dahil) molekül; uydurma başarısızsa yalnız ağır atomlar."""
    from kitedock import evalkit
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    try:
        xyz, fit, hdev = model_params(lig, ctx, blk)
        if fit > FIT_MAX_A or hdev > H_BOND_TOL:
            raise ValueError("uydurma")
        m = Chem.Mol(lig.mol)
        conf = m.GetConformer()
        for i, x in enumerate(np.asarray(xyz, dtype=np.float64)):
            conf.SetAtomPosition(i, Point3D(*map(float, x)))
        return m, None
    except Exception:  # noqa: BLE001
        atoms = evalkit.pdbqt_atoms(blk)
        m = Chem.Mol(ctx.mol)
        conf = m.GetConformer()
        for i, j in zip(ctx.heavy, ctx.heavy_pos):
            conf.SetAtomPosition(int(i), Point3D(*map(float, evalkit.xyz_of(atoms[j]))))
        return Chem.RemoveHs(m), "heavy_atoms_only"


def build(key):
    """Vina'nın ilk 14 modunu üretimdeki havuz SDF kurgusuyla (pose_mol) yazar; VINA_RANK özelliği. Durum sözlüğü döner.
    Denetim: Vina 1-5 pozlarının koordinatları havuzdaki ranked_poses.sdf pozlarıyla karşılaştırılır (H dahil)."""
    import logging
    from rdkit import Chem, RDLogger
    for p in (str(K / "src"),):
        if p not in sys.path:
            sys.path.insert(0, p)
    from kitedock import evalkit
    from kitedock.ligand import Ligand
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog("rdApp.*")
    pdb, seed = key
    d = BF / "05_HAM_CIKTILAR" / pdb / seed
    dg = BF / "00_HAM_GIRDILER" / pdb / "docking_girdileri"
    out = dict(pdb_id=pdb, seed=seed)
    vp = d / "VINA_HAM_PDBQT/poses.pdbqt"
    if not vp.exists():
        return dict(out, status="NO_VINA_PDBQT")
    case = dict(id=pdb, query_sdf=dg / "query.sdf", query_pdbqt=dg / "query.pdbqt", reference=dg / "query.sdf")
    ctx = evalkit.Context(case)
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    blocks = evalkit.pdbqt_models(vp.read_text(encoding="utf-8"))
    pool = [m for m in Chem.SDMolSupplier(str(d / "KITE_VINA_HAVUZ/ranked_poses.sdf"), removeHs=False) if m is not None]
    vina = {int(m.GetProp("KITE_JUDGE_ENGINE_RANK")): m for m in pool if m.GetProp("KITE_JUDGE_SOURCE") == "vina"}
    w = Chem.SDWriter(str(WORK / "poz" / f"{pdb}_{seed}.sdf"))
    notes, dev = [], []
    for k, blk in enumerate(blocks[:NMAX], 1):
        m, note = pose_mol(lig, ctx, blk)
        notes.append(note)
        if k in vina:
            a, b = m.GetConformer().GetPositions(), vina[k].GetConformer().GetPositions()
            dev.append(float(np.abs(a - b).max()) if a.shape == b.shape else None)
        m.SetProp("_Name", f"vina_rank{k}")
        m.SetProp("VINA_RANK", str(k))
        w.write(m)
    w.close()
    return dict(out, status="ok", n_models=len(blocks), n_written=min(len(blocks), NMAX),
                heavy_only=[k for k, n in enumerate(notes, 1) if n], pool_coord_maxdev_A=dev)


PATTERNS = {"vina_affinity": r"^\s*Affinity:\s*([-+0-9.eE]+)", "CNNscore": r"^\s*CNNscore:\s*([-+0-9.eE]+)",
            "CNNaffinity": r"^\s*CNNaffinity:\s*([-+0-9.eE]+)"}


def parse(log, count):
    """f2_arms.rescore_rows ile aynı ayrıştırma (sıra SDF sırasıdır)."""
    found, current = [], None
    for line in log.splitlines():
        for key, pattern in PATTERNS.items():
            m = re.match(pattern, line)
            if not m:
                continue
            if key == "vina_affinity":
                if current is not None:
                    found.append(current)
                current = {}
            if current is None or key in current:
                raise RuntimeError("E_GNINA_SCORE_ORDER")
            v = float(m.group(1))
            if not math.isfinite(v):
                raise RuntimeError("E_GNINA_NONFINITE")
            current[key] = v
    if current is not None:
        found.append(current)
    if len(found) != count or any(set(r) != set(PATTERNS) for r in found):
        raise RuntimeError("E_GNINA_SCORE_COUNT")
    return found


def run_one(args):
    key, gnina, env = args
    pdb, seed = key
    sdf = WORK / "poz" / f"{pdb}_{seed}.sdf"
    dst = WORK / "skor" / f"{pdb}_{seed}.tsv"
    if dst.exists():
        return "skip"
    rec = BF / "00_HAM_GIRDILER" / pdb / "docking_girdileri/receptor.pdbqt"
    n = sum(1 for line in open(sdf) if line.strip() == "$$$$")
    cmd = [gnina, "-r", str(rec), "-l", str(sdf), "--score_only", "--cpu", "1", "--no_gpu"]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    try:
        if p.returncode != 0:
            raise RuntimeError(f"E_PROCESS_EXIT_{p.returncode}")
        rows = parse(p.stdout, n)
    except Exception as e:  # noqa: BLE001
        (WORK / "hata" / f"{pdb}_{seed}.txt").write_text(f"{e}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        return "hata"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text("vina_rank\tCNNscore\tCNNaffinity\tvina_affinity\n" + "".join(
        f"{k}\t{r['CNNscore']}\t{r['CNNaffinity']}\t{r['vina_affinity']}\n" for k, r in enumerate(rows, 1)))
    tmp.rename(dst)
    return "ok"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if MODE == "hazirla":
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    (WORK / "poz").mkdir(parents=True, exist_ok=True)
    keys = sorted(pool_keys())
    with open(WORK / "hazirlik.jsonl", "w") as f, ProcessPoolExecutor(workers) as ex:
        for r in ex.map(build, keys, chunksize=16):
            f.write(json.dumps(r) + "\n")
    print("hazirlik bitti", len(keys), flush=True)

elif MODE == "kos":
    gnina = sys.argv[4]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else None
    assert sha(gnina) == GNINA_SHA, "GNINA ikilisi üretimdekiyle aynı değil"
    env = dict(os.environ, **json.load(open(Path(gnina).parent / "env.json")))
    for sub in ("skor", "hata"):
        (WORK / sub).mkdir(exist_ok=True)
    ok = [json.loads(l) for l in open(WORK / "hazirlik.jsonl")]
    keys = [(r["pdb_id"], r["seed"]) for r in ok if r["status"] == "ok"][:limit]
    counts = defaultdict(int)
    with ThreadPoolExecutor(workers) as ex:
        for i, s in enumerate(ex.map(run_one, [(k, gnina, env) for k in keys]), 1):
            counts[s] += 1
            if i % 250 == 0:
                print(i, dict(counts), flush=True)
    print("kos bitti", dict(counts), flush=True)

elif MODE == "cozumle":
    v20, OUT = Path(sys.argv[4]), Path(sys.argv[5])
    OUT.mkdir(parents=True, exist_ok=True)
    P = pool_keys()
    RES = BF / "03_SONUCLAR"
    T = defaultdict(dict)
    for r in csv.DictReader(open(RES / "tum_gorevler.tsv", encoding="utf-8"), delimiter="\t"):
        T[(r["pdb_id"], r["tohum"])][r["kol"]] = r["basari_2A"] == "1"
    tasks = sorted(k for k, v in T.items() if "h2" in v)
    assert len(tasks) == 4536
    R20 = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, gzip.open(v20, "rt"))}
    prep = {(d["pdb_id"], d["seed"]): d for d in map(json.loads, open(WORK / "hazirlik.jsonl"))}
    score = {}
    for t in P:
        f = WORK / "skor" / f"{t[0]}_{t[1]}.tsv"
        if f.exists():
            score[t] = [dict(rank=int(r["vina_rank"]), cnn=float(r["CNNscore"]))
                        for r in csv.DictReader(open(f), delimiter="\t")]
    # kapı 1: Vina 1-5 CNNscore = dondurulmuş havuz CNN
    devs = []
    for t, rows in P.items():
        frozen = {int(r["engine_rank"]): float(r["cnn"]) for r in rows if r["src"] == "vina" and r["cnn"] not in ("", "nan")}
        for s in score.get(t, []):
            if s["rank"] in frozen:
                devs.append(abs(s["cnn"] - frozen[s["rank"]]))
    devs = np.array(devs)

    def frozen_a3(rows):
        """havuz_kontrolleri.py A3: dondurulmuş havuz satırlarında yalnız Vina pozları, en yüksek cnn (havuz sırasında ilk)."""
        c = [r for r in rows if r["src"] == "vina"]
        if not c:
            return False
        best = max(c, key=lambda r: float(r["cnn"]) if r["cnn"] not in ("", "nan") else -math.inf)
        return best["rmsd"] not in ("", "nan") and float(best["rmsd"]) <= 2.0

    def pick(rows, ranks):
        c = [r for r in rows if r["rank"] in ranks]
        return min(c, key=lambda r: (-r["cnn"], r["rank"]))["rank"] if c else None

    S = defaultdict(dict)
    sel = {}
    task_rows = []
    for t in tasks:
        rows, rm = score.get(t), R20.get(t)
        for arm, ranks in (("G_V14", range(1, 15)), ("G_V5_yeni", range(1, 6))):
            k = pick(rows, set(ranks)) if rows else None
            S[arm][t] = bool(k is not None and rm and rm["rmsd"][k - 1] is not None and rm["rmsd"][k - 1] <= 2.0)
            if arm == "G_V14":
                sel[t] = k
        S["A4"][t] = T[t].get("gnina_pool", False)
        S["A3_dondurulmus"][t] = frozen_a3(P.get(t, []))
        S["C_V14"][t] = bool(rm and any(x is not None and x <= 2.0 for x in rm["rmsd"][:14]))
        S["C14"][t] = T[t].get("ceiling", False)
        S["A0"][t] = T[t].get("vina", False)
        n_v = len(rows) if rows else 0
        task_rows.append(dict(pdb_id=t[0], seed=t[1], n_vina_poses=n_v, gnina_vina14_rank=sel[t],
                              gnina_vina14_rmsd=(R20[t]["rmsd"][sel[t] - 1] if sel[t] else None),
                              gnina_vina14_success=int(S["G_V14"][t]), gnina_mixed14_success=int(S["A4"][t]),
                              ceiling_vina14=int(S["C_V14"][t]), ceiling_mixed14=int(S["C14"][t])))
    gate2 = sum(S["G_V5_yeni"][t] != S["A3_dondurulmus"][t] for t in tasks)

    pdbs = sorted({t[0] for t in tasks})
    cmap = json.load(open(K / "artifacts/20261010T093951Z_bench_f_select/cluster_map.json", encoding="utf-8"))
    clusters = defaultdict(list)
    for i, p in enumerate(pdbs):
        clusters[cmap.get(p, p)].append(i)
    cl_idx = list(clusters.values())

    def cvec(arm):
        by = defaultdict(list)
        for t in tasks:
            by[t[0]].append(S[arm][t])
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

    def comp(a, b):
        va, vb = cvec(a), cvec(b)
        d = va - vb
        return dict(rate_a=float(va.mean()), rate_b=float(vb.mean()), diff=float(d.mean()),
                    ci95_complex=boot(d), ci95_cluster=boot(d, cluster=True),
                    only_a=sum(S[a][t] and not S[b][t] for t in tasks), only_b=sum(S[b][t] and not S[a][t] for t in tasks),
                    n_complexes=len(pdbs))

    nv = [r["n_vina_poses"] for r in task_rows if r["n_vina_poses"]]
    res = dict(
        note="Sonradan (post hoc) ek analiz; BENCH_F sonuçları görülmüştü. Yeni docking yok; GNINA yalnız --score_only.",
        n_tasks=len(tasks), n_pools=len(P), n_scored=len(score),
        gate1_vina1_5_cnn_absdiff=dict(n=int(len(devs)), max=float(devs.max()) if len(devs) else None,
                                       n_over_1e4=int((devs > 1e-4).sum())),
        gate2_vina5_selection_mismatch_vs_frozen_A3=int(gate2),
        rates={a: float(np.mean([S[a][t] for t in tasks])) for a in ("G_V14", "A4", "G_V5_yeni", "A3_dondurulmus",
                                                                      "C_V14", "C14", "A0")},
        rate_ci95_complex={a: boot(cvec(a)) for a in ("G_V14", "A4", "A3_dondurulmus", "C_V14")},
        comparisons={"A4_GNINA_mixed14_minus_G_V14_GNINA_vina14": comp("A4", "G_V14"),
                     "G_V14_GNINA_vina14_minus_A0_Vina_top": comp("G_V14", "A0"),
                     "G_V14_GNINA_vina14_minus_G_V5_GNINA_vina5": comp("G_V14", "G_V5_yeni")},
        vina_pool_size=dict(tasks_with_vina_poses=len(nv), lt14=int(sum(n < 14 for n in nv)),
                            hist={str(k): int(sum(n == k for n in nv)) for k in range(1, 15)}),
        no_pool_or_no_vina=int(sum(1 for r in task_rows if not r["n_vina_poses"])),
        selected_rank_hist={str(k): int(sum(r["gnina_vina14_rank"] == k for r in task_rows)) for k in range(1, 15)},
    )
    (OUT / "gnina_vina14_ozet.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with gzip.open(OUT / "gnina_vina14_gorevler.tsv.gz", "wt") as f:
        w = csv.DictWriter(f, fieldnames=list(task_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(task_rows)
    print(json.dumps(res, indent=1, ensure_ascii=False))
