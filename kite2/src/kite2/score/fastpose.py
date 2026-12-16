"""Numba poz kurucu: Ligand.build ile aynı tanım (Plan 2 Görev 1).

Torsiyonlar xyz0'a göre fark açısıdır ve ebeveynden çocuğa (Ligand._order) o anki bağ ekseni etrafında Rodrigues
döndürmesiyle uygulanır; ardından kök parçanın ağır atom merkezi (Ligand.center) etrafında katı dönme (dönme
vektörü, Rodrigues matrisi) ve öteleme gelir. Sıfır parametreler xyz0'ı verir.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _rotmat(rv):
    th = np.sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
    r = np.eye(3)
    if th < 1e-12:
        return r
    ux, uy, uz = rv[0] / th, rv[1] / th, rv[2] / th
    c, s = np.cos(th), np.sin(th)
    t = 1.0 - c
    r[0, 0] = c + ux * ux * t
    r[0, 1] = ux * uy * t - uz * s
    r[0, 2] = ux * uz * t + uy * s
    r[1, 0] = uy * ux * t + uz * s
    r[1, 1] = c + uy * uy * t
    r[1, 2] = uy * uz * t - ux * s
    r[2, 0] = uz * ux * t - uy * s
    r[2, 1] = uz * uy * t + ux * s
    r[2, 2] = c + uz * uz * t
    return r


@njit(cache=True)
def build_xyz(xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, rotvec, trans, tors, out):
    """out (N,3) dizisine pozu yazar (ek bellek ayırmadan; yalnız 3x3 dönme matrisi)."""
    n = xyz0.shape[0]
    for i in range(n):
        for d in range(3):
            out[i, d] = xyz0[i, d]
    for oi in range(order.shape[0]):
        t = order[oi]
        ang = tors[t]
        if ang == 0.0:
            continue
        j, k = bond_j[t], bond_k[t]
        ox, oy, oz = out[k, 0], out[k, 1], out[k, 2]
        ax, ay, az = ox - out[j, 0], oy - out[j, 1], oz - out[j, 2]
        nrm = np.sqrt(ax * ax + ay * ay + az * az)
        ux, uy, uz = ax / nrm, ay / nrm, az / nrm
        c, s = np.cos(ang), np.sin(ang)
        for p in range(mv_ptr[t], mv_ptr[t + 1]):
            a = mv_idx[p]
            vx, vy, vz = out[a, 0] - ox, out[a, 1] - oy, out[a, 2] - oz
            dot = vx * ux + vy * uy + vz * uz
            cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            out[a, 0] = ox + vx * c + cx * s + ux * dot * (1.0 - c)
            out[a, 1] = oy + vy * c + cy * s + uy * dot * (1.0 - c)
            out[a, 2] = oz + vz * c + cz * s + uz * dot * (1.0 - c)
    r = _rotmat(rotvec)
    for i in range(n):
        x, y, z = out[i, 0] - center[0], out[i, 1] - center[1], out[i, 2] - center[2]
        for d in range(3):
            out[i, d] = r[d, 0] * x + r[d, 1] * y + r[d, 2] * z + center[d] + trans[d]
    return out


class PoseBuilder:
    """Ligand.build'in Numba eşdeğeri; dizileri bir kez hazırlar."""

    def __init__(self, lig):
        n_t = len(lig.rot_bonds)
        lens = np.array([len(m) for m in lig.moving], dtype=np.int64)
        mv_ptr = np.zeros(n_t + 1, dtype=np.int64)
        mv_ptr[1:] = np.cumsum(lens)
        self.arrays = dict(
            xyz0=np.ascontiguousarray(lig.xyz0, dtype=np.float64),
            center=np.ascontiguousarray(lig.center, dtype=np.float64),
            order=np.array(lig._order, dtype=np.int64),
            bond_j=np.array([j for j, _ in lig.rot_bonds], dtype=np.int64),
            bond_k=np.array([k for _, k in lig.rot_bonds], dtype=np.int64),
            mv_ptr=mv_ptr,
            mv_idx=(np.concatenate(lig.moving).astype(np.int64) if n_t else np.zeros(0, dtype=np.int64)),
        )
        self.n_tors = n_t

    def build(self, rotvec, trans, tors, out=None):
        tors = np.ascontiguousarray(tors, dtype=np.float64)
        if tors.shape != (self.n_tors,):
            raise ValueError("Torsiyon sayısı dönebilen bağ sayısıyla uyuşmuyor")
        a = self.arrays
        if out is None:
            out = np.empty_like(a["xyz0"])
        return build_xyz(a["xyz0"], a["center"], a["order"], a["bond_j"], a["bond_k"], a["mv_ptr"], a["mv_idx"],
                         np.ascontiguousarray(rotvec, dtype=np.float64), np.ascontiguousarray(trans, dtype=np.float64),
                         tors, out)
