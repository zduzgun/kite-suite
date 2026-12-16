"""Sabit reseptörde çakışma giderici yerel iyileştirme (Plan 3 Görev 2; DESIGN bölüm 5 isteğe bağlı son işlem).

Pilot bulgusu (21.10.2026): doğru yerdeki pozların çoğu PoseBusters `minimum_distance_to_protein` testinden
kalıyor; ligand reseptöre birkaç atomda fazla yakın. Burada ligand (hidrojenler eklenmiş) koordinatları
  E = E_MMFF94(ligand iç)  +  W_CLASH * Σ max(0, eşik - d)^2  +  W_RESTRAIN * Σ |x - x0|^2   (ağır atomlar)
ile L-BFGS'te iyileştirilir; reseptör sabittir. Eşik PoseBusters `intermolecular_distance` tanımının biraz üstünde:
organik reseptör atomlarıyla vdW yarıçapları toplamının CLASH_SCALE katı, metallerle kovalent yarıçaplar toplamının
CLASH_SCALE katı (PoseBusters 0,75 ve hidrojenleri yok sayar). MMFF kurulamazsa UFF; o da kurulamazsa poz değişmez
ve neden kaydedilir.

SOURCE_GAP: işlevin biçimi, ağırlıklar, pay ve yineleme sınırı kaynakta yok; değerler aşağıda, geliştirme
diliminde `refine` açık/kapalı olarak seçilir (DEV_TUNED).
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

CLASH_SCALE = 0.80  # SOURCE_GAP: PoseBusters 0,75; 0,05 pay
W_CLASH = 100.0  # SOURCE_GAP: kcal/mol/Å²; güçlü duvar (10 ile tek taraflı çakışma testinde yetersizdi)
W_RESTRAIN = 1.0  # SOURCE_GAP: kcal/mol/Å²
MAX_ITER = 500  # SOURCE_GAP
NEIGHBOR_CUTOFF = 8.0  # Å; ligandın başlangıç konumuna bu uzaklıktaki reseptör atomları
WATER = {"HOH", "WAT", "DOD", "H2O"}


@lru_cache(maxsize=8)
def _receptor_atoms(path: str, mtime_ns: int):
    import gemmi
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    st = gemmi.read_structure(path)
    st.remove_hydrogens()
    xyz, vdw, cov, metal = [], [], [], []
    for chain in st[0]:
        for res in chain:
            if res.name in WATER:
                continue
            single_het = res.het_flag == "H" and len(res) == 1
            for atom in res:
                z = atom.element.atomic_number
                if z <= 1:
                    continue
                xyz.append(atom.pos.tolist())
                vdw.append(table.GetRvdw(z))
                cov.append(table.GetRcovalent(z))
                metal.append(bool(atom.element.is_metal or single_het and z not in (8, 9, 17, 35, 53)))
    return np.asarray(xyz), np.asarray(vdw), np.asarray(cov), np.asarray(metal, dtype=bool)


def receptor_atoms(pdb: Path):
    p = Path(pdb)
    return _receptor_atoms(str(p), p.stat().st_mtime_ns)


def _pairs(lig_heavy_xyz, lig_vdw, lig_cov, rec):
    from scipy.spatial import cKDTree

    rxyz, rvdw, rcov, rmetal = rec
    tree = cKDTree(rxyz)
    li, rj = [], []
    for i, nbrs in enumerate(tree.query_ball_point(lig_heavy_xyz, NEIGHBOR_CUTOFF)):
        li.extend([i] * len(nbrs))
        rj.extend(nbrs)
    li, rj = np.asarray(li, dtype=np.int64), np.asarray(rj, dtype=np.int64)
    thr = np.where(rmetal[rj], CLASH_SCALE * (lig_cov[li] + rcov[rj]), CLASH_SCALE * (lig_vdw[li] + rvdw[rj]))
    return li, rxyz[rj], thr


def min_ratio(lig_heavy_xyz, lig_vdw, lig_cov, rec) -> float:
    """PoseBusters tarzı en küçük d / (yarıçap toplamı); < 0,75 çakışmadır."""
    rxyz, rvdw, rcov, rmetal = rec
    d = np.linalg.norm(lig_heavy_xyz[:, None] - rxyz[None], axis=-1)
    denom = np.where(rmetal[None], lig_cov[:, None] + rcov[None], lig_vdw[:, None] + rvdw[None])
    return float((d / denom).min())


def refine_clash(pose, rec) -> tuple[object, dict]:
    """Ağır atomlu pozu (sorgu sırası) iyileştirir; (yeni poz, bilgi). Hidrojenler yalnız kuvvet alanı için."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from scipy.optimize import minimize

    table = Chem.GetPeriodicTable()
    mh = Chem.AddHs(pose, addCoords=True)
    heavy = np.array([a.GetIdx() for a in mh.GetAtoms() if a.GetAtomicNum() > 1])
    if not np.array_equal(heavy, np.arange(pose.GetNumAtoms())):
        return pose, {"status": "atom_order"}
    ff, kind = None, None
    props = AllChem.MMFFGetMoleculeProperties(mh)
    if props is not None:
        ff, kind = AllChem.MMFFGetMoleculeForceField(mh, props, ignoreInterfragInteractions=False), "mmff94"
    if ff is None and AllChem.UFFHasAllMoleculeParams(mh):
        ff, kind = AllChem.UFFGetMoleculeForceField(mh), "uff"
    if ff is None:
        return pose, {"status": "ff_failed"}
    x0_all = mh.GetConformer().GetPositions().ravel()
    x0_heavy = x0_all.reshape(-1, 3)[heavy].copy()
    z = np.array([mh.GetAtomWithIdx(int(i)).GetAtomicNum() for i in heavy])
    lvdw = np.array([table.GetRvdw(int(v)) for v in z])
    lcov = np.array([table.GetRcovalent(int(v)) for v in z])
    li, rxyz, thr = _pairs(x0_heavy, lvdw, lcov, rec)
    before = min_ratio(x0_heavy, lvdw, lcov, rec)

    def f(x):
        e = ff.CalcEnergy(x.tolist())
        g = np.asarray(ff.CalcGrad(x.tolist()), dtype=np.float64)
        pos = x.reshape(-1, 3)
        hx = pos[heavy]
        gh = np.zeros_like(hx)
        if len(li):
            diff = hx[li] - rxyz
            d = np.linalg.norm(diff, axis=1).clip(min=1e-6)
            viol = thr - d
            on = viol > 0
            e += W_CLASH * float((viol[on] ** 2).sum())
            np.add.at(gh, li[on], (-2.0 * W_CLASH * viol[on] / d[on])[:, None] * diff[on])
        dx = hx - x0_heavy
        e += W_RESTRAIN * float((dx ** 2).sum())
        gh += 2.0 * W_RESTRAIN * dx
        g = g.reshape(-1, 3)
        g[heavy] += gh
        return e, g.ravel()

    res = minimize(f, x0_all, jac=True, method="L-BFGS-B", options={"maxiter": MAX_ITER})
    new_heavy = res.x.reshape(-1, 3)[heavy]
    out = Chem.Mol(pose)
    conf = out.GetConformer()
    for i, p in enumerate(new_heavy):
        conf.SetAtomPosition(i, p.tolist())
    info = {"status": "ok", "ff": kind, "iterations": int(res.nit), "min_ratio_before": round(before, 4),
            "min_ratio_after": round(min_ratio(new_heavy, lvdw, lcov, rec), 4),
            "max_shift_A": round(float(np.linalg.norm(new_heavy - x0_heavy, axis=1).max()), 4),
            "rmsd_shift_A": round(float(np.sqrt(((new_heavy - x0_heavy) ** 2).sum(1).mean())), 4)}
    return out, info
