"""PLP ızgaraları (Korb 2009: dört ızgara, 0,3 Å, trilineer enterpolasyon).

Her ligand PLP sınıfı (DONOR, ACCEPTOR, DONACC, NONPOLAR) için bir ızgara: düğüm değeri, 5,5 Å içindeki tüm protein
ağır atomlarının (metaller dahil) Tablo 2'ye göre plp/rep katkılarının toplamıdır. Izgara başlangıcı kapsam kutusunun
alt köşesidir (kutu - GRID_PAD); son düğüm kapsam kutusunun üst köşesini aşar.
"""
import numpy as np
from numba import njit

from . import params as P
from .reference import PAIR, PLP_CUTOFF, PLP_WEIGHT
from .typing import ACCEPTOR, DONACC, DONOR, METAL, NONPOLAR

KIND_CODE = {"rep": 0, "hbond": 1, "metal": 2, "buried": 3, "nonpolar": 4}
LIG_CLASSES = (DONOR, ACCEPTOR, DONACC, NONPOLAR)  # ızgara sırası = ligand ptype kodu (0..3)
PROT_CLASSES = (DONOR, ACCEPTOR, DONACC, NONPOLAR, METAL)


def kind_table():
    t = np.zeros((4, 5), dtype=np.int64)
    for lc in LIG_CLASSES:
        for pc in PROT_CLASSES:
            t[lc, pc] = KIND_CODE[PAIR[lc][pc]]
    return t


def param_tables(weights):
    plp = np.zeros((5, 6), dtype=np.float64)
    for kind, wkey in PLP_WEIGHT.items():
        plp[KIND_CODE[kind]] = (*P.PLP[kind], weights[wkey], P.PLP_F)
    rep = np.array([P.REP[0], P.REP[1], 0.1 * weights["w_plp_rep"], 20.0 * weights["w_plp_rep"]], dtype=np.float64)
    return plp, rep


def grid_geometry(cov_lo, cov_hi, spacing):
    origin = np.asarray(cov_lo, dtype=np.float64).copy()
    shape = (np.ceil((np.asarray(cov_hi) - origin) / spacing - 1e-9).astype(np.int64) + 1)
    return origin, shape


@njit(cache=True)
def plp_value(r, A, B, C, D, E, F):
    if r < A:
        return F * (A - r) / A
    if r < B:
        return E * (r - A) / (B - A)
    if r < C:
        return E
    if r <= D:
        return E * (D - r) / (D - C)
    return 0.0


@njit(cache=True)
def rep_value(r, A, B, C, D):
    if r < A:
        return r * (C - D) / A + D
    if r <= B:
        return -C * (r - A) / (B - A) + C
    return 0.0


@njit(cache=True)
def _fill(grids, origin, h, shape, pxyz, pclass, kinds, plp, rep, cutoff):
    for a in range(pxyz.shape[0]):
        x, y, z = pxyz[a, 0], pxyz[a, 1], pxyz[a, 2]
        lo0 = max(0, int(np.ceil((x - cutoff - origin[0]) / h)))
        hi0 = min(shape[0] - 1, int(np.floor((x + cutoff - origin[0]) / h)))
        lo1 = max(0, int(np.ceil((y - cutoff - origin[1]) / h)))
        hi1 = min(shape[1] - 1, int(np.floor((y + cutoff - origin[1]) / h)))
        lo2 = max(0, int(np.ceil((z - cutoff - origin[2]) / h)))
        hi2 = min(shape[2] - 1, int(np.floor((z + cutoff - origin[2]) / h)))
        pc = pclass[a]
        for i in range(lo0, hi0 + 1):
            dx = origin[0] + i * h - x
            for j in range(lo1, hi1 + 1):
                dy = origin[1] + j * h - y
                for k in range(lo2, hi2 + 1):
                    dz = origin[2] + k * h - z
                    r = np.sqrt(dx * dx + dy * dy + dz * dz)
                    if r > cutoff:
                        continue
                    for lc in range(4):
                        kd = kinds[lc, pc]
                        if kd == 0:
                            grids[lc, i, j, k] += rep_value(r, rep[0], rep[1], rep[2], rep[3])
                        else:
                            grids[lc, i, j, k] += plp_value(r, plp[kd, 0], plp[kd, 1], plp[kd, 2], plp[kd, 3],
                                                            plp[kd, 4], plp[kd, 5])


def build_grids(rec, origin, shape, spacing, weights):
    prot = np.where(rec.ptype >= 0)[0]
    far = origin + (shape - 1) * spacing
    keep = prot[np.all((rec.xyz[prot] >= origin - PLP_CUTOFF) & (rec.xyz[prot] <= far + PLP_CUTOFF), axis=1)]
    grids = np.zeros((4, int(shape[0]), int(shape[1]), int(shape[2])), dtype=np.float64)
    plp, rep = param_tables(weights)
    _fill(grids, origin, float(spacing), shape, np.ascontiguousarray(rec.xyz[keep]),
          rec.ptype[keep].astype(np.int64), kind_table(), plp, rep, float(PLP_CUTOFF))
    return grids
