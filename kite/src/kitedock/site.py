"""GA uydurma noktaları (Jones 1997 s. 740; Plan 2 Görev 2).

Protein tarafı: (b) dizisinin hedefleri donör H sanal noktaları (donörden H doğrultusunda 2,9 Å) ve polihedron metal
boş köşeleri (Korb denklem 15 ila 17 köşeleri, 2,2 Å); (c) dizisinin hedefleri protein akseptör atomları; (d) dizisinin
hedefleri hidrofobik noktalar. Ligand tarafı: akseptör atomları, donör H sanal noktaları, apolar ağır atomlar.
Kutu, skorerin kutusudur (ReferenceScorer.lo/hi); hedefler ve skor aynı kutu tanımına bağlıdır.
"""
import numpy as np

from . import metal
from .typing import ACCEPTOR, DONACC, NONPOLAR, ligand_types

HB_POINT_DIST = 2.9  # Jones 1997: donör H sanal noktası donörden 2,9 Å
# SOURCE_GAP (PLAN2 sapma 4): hidrofobik nokta sayısı üst sınırı ve noktalar arası en küçük aralık kaynakta yok
# (aralık kuralı inceleme bulgusu, 04.10.2026: PLP düz bandında eşit düğümler 0,7 Å arayla yığılabiliyordu).
N_HYD_MAX = 64
HYD_MIN_SEP = 1.0
# Jones 1997 s. 744: donör H + akseptör sayısı 5'ten az olan ligandlarda GOLD ek kodlamaya geçer; KITE'de bu eşikte
# hidrofobik eşleme (d) kromozoma girer (kullanıcı kararı 04.10.2026). Kesin kural ChromSpec'te eşlenebilir sayıyla.
POLAR_MIN = 5


def _inside(p, lo, hi):
    return np.all((p >= lo) & (p <= hi), axis=-1) if len(p) else np.zeros(0, dtype=bool)


def _virtual(xyz, pairs):
    """pairs (k,2) = (H, donör): donörden H doğrultusunda HB_POINT_DIST uzaklıktaki nokta."""
    if len(pairs) == 0:
        return np.zeros((0, 3))
    h, d = xyz[pairs[:, 0]], xyz[pairs[:, 1]]
    u = (h - d) / np.linalg.norm(h - d, axis=1, keepdims=True)
    return d + HB_POINT_DIST * u


def _grid_minima(g, origin, spacing, lo, hi, n_max):
    """26 komşulu yerel minimumlar (eşitlik dahil), değer < 0, kutu içinde; değere göre artan, eşitlikte düz indeks;
    seçilenler arasında en az HYD_MIN_SEP."""
    c = g[1:-1, 1:-1, 1:-1]
    is_min = c < 0.0
    nx, ny, nz = g.shape
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                is_min &= c <= g[1 + dx:nx - 1 + dx, 1 + dy:ny - 1 + dy, 1 + dz:nz - 1 + dz]
    idx = np.argwhere(is_min) + 1
    if len(idx) == 0:
        return np.zeros((0, 3))
    pts = origin + idx * spacing
    keep = _inside(pts, lo, hi)
    idx, pts = idx[keep], pts[keep]
    vals = g[idx[:, 0], idx[:, 1], idx[:, 2]]
    flat = np.ravel_multi_index(idx.T, g.shape)
    keep = []
    for i in np.lexsort((flat, vals)):  # açgözlü: en iyiden başla, HYD_MIN_SEP içindekileri atla
        if all(np.linalg.norm(pts[i] - pts[j]) >= HYD_MIN_SEP for j in keep):
            keep.append(i)
            if len(keep) == n_max:
                break
    return pts[np.array(keep, dtype=np.int64)].reshape(-1, 3)


class ProteinSites:
    """GA'nın protein tarafı hedefleri. scorer: GridScorer (kutu, apolar PLP ızgarası ve geometrisi)."""

    def __init__(self, rec, scorer):
        lo, hi = scorer.ref.lo, scorer.ref.hi
        # SOURCE_GAP (PLAN2 sapma 2): Jones boşluk tespiti (flood-fill) yerine kutu içi seçim.
        v = _virtual(rec.xyz, rec.donor_h)
        keep_h = _inside(v, lo, hi)
        # SOURCE_GAP (PLAN2 sapma 3): metal hedefleri yalnız polihedron boş köşeleri; Mg/Ca (denklem 14) hedef değil.
        cp = [(m, np.asarray(p, dtype=np.float64)) for m, p in metal.coord_points(rec)]
        cp = [(m, p) for m, p in cp if _inside(p[None], lo, hi)[0]]
        self.don_pts = np.vstack([v[keep_h]] + [p[None] for _, p in cp]) if (keep_h.any() or cp) else np.zeros((0, 3))
        self.don_kind = np.array([0] * int(keep_h.sum()) + [1] * len(cp), dtype=np.int64)
        self.don_src = np.array(list(rec.donor_h[keep_h, 0]) + [m for m, _ in cp], dtype=np.int64)
        acc = np.where((rec.ptype == ACCEPTOR) | (rec.ptype == DONACC))[0]
        acc = acc[_inside(rec.xyz[acc], lo, hi)]
        self.acc_src = acc.astype(np.int64)
        self.acc_pts = rec.xyz[acc].reshape(-1, 3).astype(np.float64)
        # SOURCE_GAP (PLAN2 sapma 4): hidrofobik noktalar apolar ligand tipi PLP ızgarasının yerel minimumları.
        self.hyd_pts = _grid_minima(scorer.grids[NONPOLAR], scorer.origin, scorer.spacing, lo, hi, N_HYD_MAX)


class LigandSites:
    """GA'nın ligand tarafı özellikleri (Görev 3 tiplemesiyle aynı sınıflar)."""

    def __init__(self, lig):
        lt = ligand_types(lig.mol)
        self.acc_idx = np.where((lt["ptype"] == ACCEPTOR) | (lt["ptype"] == DONACC))[0].astype(np.int64)
        self.don_h = np.asarray(lt["donor_h"], dtype=np.int64).reshape(-1, 2)
        self.apolar_idx = np.where(lt["ptype"] == NONPOLAR)[0].astype(np.int64)
        # Ham polar sayı kuralı (bilgi amaçlı); kromozomdaki kesin kural ChromSpec.use_hyd (eşlenebilir sayı).
        self.use_hyd = bool(len(self.acc_idx) + len(self.don_h) < POLAR_MIN)


def ligand_points(ls, xyz):
    """Pozdaki ligand noktaları: (akseptör atomları, donör H sanal noktaları, apolar ağır atomlar)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    return xyz[ls.acc_idx], _virtual(xyz, ls.don_h), xyz[ls.apolar_idx]
