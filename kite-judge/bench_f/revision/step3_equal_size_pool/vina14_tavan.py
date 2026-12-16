"""Revizyon adım 3 öncesi kontrol (STORY-01, talimat 13.1; ADDITIONAL_POSTHOC, yeni docking yok):
eşit aday sayısında havuz tavanı. Karma havuz (KITE-GA ilk 9 + Vina ilk 5 = 14 poz) ile Vina'nın kendi ilk 14 pozu.
Vina aynı koşuda 20 moda kadar üretti (--num_modes 20 --energy_range 5); havuza yalnız ilk 5'i girdi.
Kaynaklar (salt okunur):
  KITE/BENCH_F_KOMPLEKSLER/05_HAM_CIKTILAR/<PDB>/<tohum>/VINA_HAM_PDBQT/poses.pdbqt (özgün koşuyla bayt aynı yeniden koşu)
  .../KITE_VINA_HAVUZ/ranked_poses.sdf (havuz; Vina 1. pozu molekül şablonu)
  KITE/BENCH_F_KOMPLEKSLER/00_HAM_GIRDILER/<PDB>/kristal_ligand.sdf (referans)
  KITE/artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv (dondurulmuş havuz RMSD'leri)
Yöntem: PDBQT ağır atomları, havuzdaki Vina 1. poz SDF'inin ağır atomlarına 1. modelde koordinatla (Macar eşlemesi)
bağlanır; her model bu eşlemeyle şablona yazılır ve dondurulmuş f3_rows.mapped_rmsd ile değerlendirilir.
Doğrulama: modeller 1-5 için RMSD dondurulmuş havuz satırlarıyla karşılaştırılır (SDF pozları PDBQT'den en çok 0,05 Å
uydurma farkıyla kurulur, kite_lib.FIT_MAX_A).
Payda: Stage A 4536 görev; havuzu olmayan görev başarısız (havuz_kontrolleri.py ile aynı).
Kullanım: python vina14_tavan.py <DOCKING_ALGORITHM_PROJECT kökü> <iş klasörü> <çıktı klasörü> [işçi]"""
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT, WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 16
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
NMAX = 20


def setup():
    for p in (str(K / "src"), str(K / "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import logging
    from rdkit import RDLogger
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog("rdApp.*")


def pdbqt_models(path):
    models, cur = [], None
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("MODEL"):
            cur = []
        elif line.startswith("ENDMDL"):
            models.append(np.asarray(cur, dtype=float))
            cur = None
        elif cur is not None and line.startswith(("ATOM", "HETATM")):
            adtype = line[77:79].strip()
            if adtype not in ("H", "HD", "HS", "HA"):
                cur.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return models


def job(key):
    setup()
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    from scipy.optimize import linear_sum_assignment
    from bench_f.f3_rows import mapped_rmsd
    pdb, seed = key
    d = BF / "05_HAM_CIKTILAR" / pdb / seed
    out = dict(pdb_id=pdb, seed=seed)
    vp = d / "VINA_HAM_PDBQT/poses.pdbqt"
    if not vp.exists():
        out["status"] = "NO_VINA_PDBQT"
        return out
    pool = [m for m in Chem.SDMolSupplier(str(d / "KITE_VINA_HAVUZ/ranked_poses.sdf"), removeHs=False) if m is not None]
    vina = {int(m.GetProp("KITE_JUDGE_ENGINE_RANK")): m for m in pool if m.GetProp("KITE_JUDGE_SOURCE") == "vina"}
    if 1 not in vina:
        out["status"] = "NO_POOL_VINA1"
        return out
    tmpl = vina[1]
    heavy = [a.GetIdx() for a in tmpl.GetAtoms() if a.GetAtomicNum() > 1]
    models = pdbqt_models(vp)
    x1 = models[0]
    if len(x1) != len(heavy):
        out["status"] = f"HEAVY_COUNT {len(x1)} != {len(heavy)}"
        return out
    t = tmpl.GetConformer().GetPositions()[heavy]
    dist = np.linalg.norm(t[:, None, :] - x1[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(dist)
    out["map_max_A"] = float(dist[ri, ci].max())
    ref = str(BF / "00_HAM_GIRDILER" / pdb / "kristal_ligand.sdf")
    rms, dev = [], []
    for k, xyz in enumerate(models[:NMAX], 1):
        m = Chem.Mol(tmpl)
        conf = m.GetConformer()
        for ti, pi in zip(ri, ci):
            conf.SetAtomPosition(int(heavy[ti]), Point3D(*map(float, xyz[pi])))
        try:
            rms.append(float(mapped_rmsd(m, ref)))      # pool_ceiling.py ile aynı çağrı (H'leri kendisi ayıklar)
        except Exception:
            rms.append(None)
        if k in vina:
            pv = vina[k].GetConformer().GetPositions()[heavy][ri]
            dev.append(float(np.sqrt(((pv - xyz[ci]) ** 2).sum(1).mean())))
    out.update(status="ok", n_models=len(models), rmsd=rms, pool_coord_dev_A=dev)
    return out


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    P = defaultdict(list)
    for r in csv.DictReader(open(K / "artifacts/20261018T190000Z_kite_pool_ceiling/pool_rows.tsv", encoding="utf-8"), delimiter="\t"):
        P[(r["pdb_id"], r["seed"])].append(r)
    assert len(P) == 4187
    keys = sorted(P)
    dst = WORK / "vina20_rmsd.jsonl"
    with dst.open("w", encoding="utf-8") as f, ProcessPoolExecutor(WORKERS) as ex:
        for i, r in enumerate(ex.map(job, keys, chunksize=8), 1):
            f.write(json.dumps(r) + "\n")
            if i % 500 == 0:
                print(i, flush=True)
    print("bitti", dst, flush=True)
