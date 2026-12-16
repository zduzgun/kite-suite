"""Izgaralı, Numba ile derlenmiş ChemPLP skoru (GridScorer).

PLP ızgaradan trilineer okunur; açısal H-bağı ve metal terimleri, ligand iç çakışması, torsiyon ve c_site her
değerlendirmede tam formülle hesaplanır. Hazırlık verisi (çakışma çiftleri, torsiyon tablosu, metal noktaları,
akseptör ve donör listeleri) aynı sırayla ReferenceScorer'dan alınır; kurallar (kapsam, tek etkileşim, eşitlikte
ilk aday) referansla birebir aynıdır.
"""
import os
from pathlib import Path

import hashlib
import json
import warnings
import zipfile
import zlib

import numpy as np
from numba import njit

from . import __version__
from . import params as P
from . import grid as _grid_module
from .grid import PLP_CUTOFF, build_grids, grid_geometry, kind_table, param_tables
from .reference import TERM_KEYS, ReferenceScorer

# Hızlandırma (kullanıcı kararı 04.10.2026: sonuç bit düzeyinde aynı kalmak koşuluyla): koordinat farkı bu paydan
# büyükse çift kesin olarak mesafe eşiğinin dışındadır ve hiç değerlendirilmez (atlanan çift orijinal kodda da katkısız
# atlanırdı). Kayan nokta yuvarlamasına karşı pay; sonucu değiştirmez.
PRE_EPS = 1e-6
PREFILTER_MARGIN = 3.5  # Å; en uzun açısal etkileşim mesafesi (CH···O 3,0 Å) + pay; sonucu değiştirmez


def _csr(lists):
    ptr = np.zeros(len(lists) + 1, dtype=np.int64)
    for i, x in enumerate(lists):
        ptr[i + 1] = ptr[i] + len(x)
    idx = np.zeros(ptr[-1], dtype=np.int64)
    for i, x in enumerate(lists):
        idx[ptr[i]:ptr[i + 1]] = np.asarray(x, dtype=np.int64)
    return ptr, idx


# ---------------- Numba çekirdekleri ----------------
@njit(cache=True)
def _ramp(x, x1, x2):
    if x <= x1:
        return 1.0
    if x <= x2:
        return (x2 - x) / (x2 - x1)
    return 0.0


@njit(cache=True)
def _norm(a, b):
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return np.sqrt(dx * dx + dy * dy + dz * dz)


@njit(cache=True)
def _angle(a, b, c):
    ux, uy, uz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    vx, vy, vz = c[0] - b[0], c[1] - b[1], c[2] - b[2]
    nu = np.sqrt(ux * ux + uy * uy + uz * uz)
    nv = np.sqrt(vx * vx + vy * vy + vz * vz)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    cs = (ux * vx + uy * vy + uz * vz) / (nu * nv)
    cs = min(1.0, max(-1.0, cs))
    return np.degrees(np.arccos(cs))


@njit(cache=True)
def _inside(p, lo, hi):
    return (p[0] >= lo[0] and p[1] >= lo[1] and p[2] >= lo[2] and p[0] <= hi[0] and p[1] <= hi[1] and p[2] <= hi[2])


@njit(cache=True)
def _beta(a, nb_ptr, nb_idx, nb_xyz, a_xyz, x_xyz, x1, x2):
    val = 1.0
    for k in range(nb_ptr[a], nb_ptr[a + 1]):
        val *= _ramp(abs(_angle(nb_xyz[nb_idx[k]], a_xyz, x_xyz) - 180.0), x1, x2)
        if val == 0.0:
            break
    return val


@njit(cache=True)
def _best(h_xyz, d_xyz, h_charged, acc, acc_xyz, acc_charge, nb_ptr, nb_idx, cover, lo, hi,
          r0, a1, a2, cho, w_hb, w_hb_ch, w_cho):
    best = 0.0
    best_ch = False
    lim = r0 + 0.65 + PRE_EPS
    hx, hy, hz = h_xyz[0], h_xyz[1], h_xyz[2]
    for t in range(acc.shape[0]):
        a = acc[t]
        dx, dy, dz = acc_xyz[a, 0] - hx, acc_xyz[a, 1] - hy, acc_xyz[a, 2] - hz
        if dx > lim or dx < -lim or dy > lim or dy < -lim or dz > lim or dz < -lim:
            continue                                       # r > r0 + 0,65 kesin (aşağıdaki ilk eleme)
        if cover and not _inside(acc_xyz[a], lo, hi):
            continue
        r = _norm(acc_xyz[a], h_xyz)
        if r > r0 + 0.65:
            continue
        fr = _ramp(abs(r - r0), 0.25, 0.65)
        if fr == 0.0:
            continue
        fa = _ramp(abs(_angle(d_xyz, h_xyz, acc_xyz[a]) - 180.0), a1, a2)
        if fa == 0.0:
            continue
        val = fr * fa * _beta(a, nb_ptr, nb_idx, acc_xyz, acc_xyz[a], h_xyz, 80.0, 100.0)
        if cho:
            c = w_cho * val
            ch = False
        else:
            ch = h_charged and acc_charge[a] < 0
            c = w_hb * (w_hb_ch if ch else 1.0) * val
        if c < best:
            best = c
            best_ch = ch
    return best, best_ch


@njit(cache=True)
def _cell(x, o, h, n):
    u = (x - o) / h
    i = int(np.floor(u))
    if i > n - 2:
        i = n - 2
    if i < 0:
        i = 0
    return i, u - i


@njit(cache=True)
def _trilinear(g, p, origin, h, shape):
    """Bellek ayırmayan sürüm; aritmetik ve toplama sırası öncekiyle aynı."""
    out = 0.0
    i0, f0 = _cell(p[0], origin[0], h, shape[0])
    i1, f1 = _cell(p[1], origin[1], h, shape[1])
    i2, f2 = _cell(p[2], origin[2], h, shape[2])
    for dx in range(2):
        wx = f0 if dx else 1.0 - f0
        for dy in range(2):
            wy = f1 if dy else 1.0 - f1
            for dz in range(2):
                wz = f2 if dz else 1.0 - f2
                out += wx * wy * wz * g[i0 + dx, i1 + dy, i2 + dz]
    return out


@njit(cache=True)
def _dihedral(p0, p1, p2, p3):
    """Bellek ayırmayan sürüm; her bileşen öncekiyle aynı işlem sırasıyla."""
    b00, b01, b02 = p0[0] - p1[0], p0[1] - p1[1], p0[2] - p1[2]
    b10, b11, b12 = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
    n = np.sqrt(b10 * b10 + b11 * b11 + b12 * b12)
    b10, b11, b12 = b10 / n, b11 / n, b12 / n
    b20, b21, b22 = p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]
    s0 = b00 * b10 + b01 * b11 + b02 * b12
    v0, v1, v2 = b00 - s0 * b10, b01 - s0 * b11, b02 - s0 * b12
    s2 = b20 * b10 + b21 * b11 + b22 * b12
    w0, w1, w2 = b20 - s2 * b10, b21 - s2 * b11, b22 - s2 * b12
    x = v0 * w0 + v1 * w1 + v2 * w2
    cx = b11 * v2 - b12 * v1
    cy = b12 * v0 - b10 * v2
    cz = b10 * v1 - b11 * v0
    y = cx * w0 + cy * w1 + cz * w2
    return np.arctan2(y, x)


@njit(cache=True)
def _lookup(row, delta):
    wrapped = (delta + np.pi) % (2.0 * np.pi) - np.pi
    deg = np.degrees(wrapped) % 360.0
    fl = np.floor(deg)
    lo = int(fl) % 360
    frac = deg - fl
    return row[lo] * (1.0 - frac) + row[(lo + 1) % 360] * frac


@njit(cache=True)
def _bbox(xyz, idx):
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for t in range(idx.shape[0]):
        for d in range(3):
            v = xyz[idx[t], d]
            if v < lo[d]:
                lo[d] = v
            if v > hi[d]:
                hi[d] = v
    return lo, hi


@njit(cache=True)
def _far(p, lo, hi, lim):
    """p, [lo, hi] kutusunun bir eksende lim'den uzağında mı (boş kutuda her zaman True)."""
    for d in range(3):
        if p[d] < lo[d] - lim or p[d] > hi[d] + lim:
            return True
    return False


@njit(cache=True)
def _all_terms(xyz, heavy, cls, grids, origin, h, shape, cov_lo, cov_hi, lo, hi, root_heavy,
               l_acc, l_acc_o, l_charge, l_nb_ptr, l_nb_idx, l_don, l_cho,
               p_xyz, p_charge, p_nb_ptr, p_nb_idx, p_don, p_acc, p_acc_o, p_cho_xyz, p_cho_c,
               eq14, cp_m, cp_xyz, clash_pairs, clash_rc, tq, phi0, ttab, w):
    # w: [w_hb, w_hb_ch, w_hb_cho, w_met, w_met_ch, w_tors, CLASH_W, W_CLASH, SITE_CONST]
    out = np.zeros(11)
    # 0 plp
    for t in range(heavy.shape[0]):
        p = xyz[heavy[t]]
        if _inside(p, cov_lo, cov_hi):
            out[0] += _trilinear(grids[cls[t]], p, origin, h, shape)
    # 1 hb, 2 hb_ch, 3 hb_cho
    # Hızlandırma: ligand akseptörlerinin (ve O akseptörlerinin) sınır kutusundan eşik + PRE_EPS'ten uzak protein
    # H'si hiçbir akseptöre ulaşamaz; orijinalde katkısı 0,0 olurdu (toplama 0,0 eklemek sonucu değiştirmez).
    a_lo, a_hi = _bbox(xyz, l_acc)
    o_lo, o_hi = _bbox(xyz, l_acc_o)
    lim_hb = 1.85 + 0.65 + PRE_EPS
    lim_cho = 2.35 + 0.65 + PRE_EPS
    for t in range(p_don.shape[0]):
        hh, dd = p_don[t, 0], p_don[t, 1]
        if _far(p_xyz[hh], a_lo, a_hi, lim_hb):
            continue
        c, ch = _best(p_xyz[hh], p_xyz[dd], p_charge[dd] > 0, l_acc, xyz, l_charge, l_nb_ptr, l_nb_idx, True,
                      cov_lo, cov_hi, 1.85, 30.0, 80.0, False, w[0], w[1], w[2])
        out[2 if ch else 1] += c
    for t in range(l_don.shape[0]):
        hh, dd = l_don[t, 0], l_don[t, 1]
        if not _inside(xyz[hh], cov_lo, cov_hi):
            continue
        c, ch = _best(xyz[hh], xyz[dd], l_charge[dd] > 0, p_acc, p_xyz, p_charge, p_nb_ptr, p_nb_idx, False,
                      cov_lo, cov_hi, 1.85, 30.0, 80.0, False, w[0], w[1], w[2])
        out[2 if ch else 1] += c
    for t in range(l_cho.shape[0]):
        hh, cc = l_cho[t, 0], l_cho[t, 1]
        if not _inside(xyz[hh], cov_lo, cov_hi):
            continue
        c, ch = _best(xyz[hh], xyz[cc], False, p_acc_o, p_xyz, p_charge, p_nb_ptr, p_nb_idx, False,
                      cov_lo, cov_hi, 2.35, 50.0, 100.0, True, w[0], w[1], w[2])
        out[3] += c
    for t in range(p_cho_c.shape[0]):
        if _far(p_cho_xyz[t], o_lo, o_hi, lim_cho):
            continue
        c, ch = _best(p_cho_xyz[t], p_xyz[p_cho_c[t]], False, l_acc_o, xyz, l_charge, l_nb_ptr, l_nb_idx, True,
                      cov_lo, cov_hi, 2.35, 50.0, 100.0, True, w[0], w[1], w[2])
        out[3] += c
    # 4 met, 5 met_ch (denklem 14, 16)
    for t in range(eq14.shape[0]):
        mx = p_xyz[eq14[t]]
        for s in range(l_acc.shape[0]):
            a = l_acc[s]
            if not _inside(xyz[a], cov_lo, cov_hi):
                continue
            fr = _ramp(_norm(xyz[a], mx), 2.6, 3.0)
            if fr == 0.0:
                continue
            c = w[3] * fr * _beta(a, l_nb_ptr, l_nb_idx, xyz, xyz[a], mx, 80.0, 90.0)
            if l_charge[a] < 0:
                out[5] += w[4] * c
            else:
                out[4] += c
    # 6 met_coord, 7 met_coord_ch (denklem 15, 17)
    for t in range(cp_m.shape[0]):
        mx = p_xyz[cp_m[t]]
        best = 0.0
        best_ch = False
        for s in range(l_acc.shape[0]):
            a = l_acc[s]
            if not _inside(xyz[a], cov_lo, cov_hi):
                continue
            fr = _ramp(_norm(xyz[a], cp_xyz[t]), 0.6, 0.8)
            if fr == 0.0:
                continue
            ch = l_charge[a] < 0
            c = w[3] * fr * _beta(a, l_nb_ptr, l_nb_idx, xyz, xyz[a], mx, 80.0, 90.0)
            c *= w[4] if ch else 1.0
            if c < best:
                best = c
                best_ch = ch
        out[7 if best_ch else 6] += best
    # 8 clash
    tot = 0.0
    for t in range(clash_pairs.shape[0]):
        a, b = xyz[clash_pairs[t, 0]], xyz[clash_pairs[t, 1]]
        dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
        d2 = dx * dx + dy * dy + dz * dz                  # _norm ile aynı ifade
        rc = clash_rc[t]
        if d2 > rc * rc * (1.0 + PRE_EPS):                 # r > rc kesin: karekök gerekmez
            continue
        r = np.sqrt(d2)
        if r <= rc:
            tot += w[6] * (rc * rc - r * r) / (rc * rc)
    out[8] = w[7] * tot
    # 9 tors
    tot = 0.0
    for t in range(tq.shape[0]):
        d = _dihedral(xyz[tq[t, 0]], xyz[tq[t, 1]], xyz[tq[t, 2]], xyz[tq[t, 3]]) - phi0[t]
        tot += _lookup(ttab[t], d)
    out[9] = w[5] * tot
    # 10 site
    px, py, pz = 0.0, 0.0, 0.0
    for t in range(root_heavy.shape[0]):
        px += xyz[root_heavy[t], 0]
        py += xyz[root_heavy[t], 1]
        pz += xyz[root_heavy[t], 2]
    nr = root_heavy.shape[0]
    px, py, pz = px / nr, py / nr, pz / nr
    pen = 0.0
    for d in range(3):
        q = px if d == 0 else (py if d == 1 else pz)
        dd = max(lo[d] - q, 0.0) + max(q - hi[d], 0.0)
        pen += dd * dd
    for t in range(heavy.shape[0]):
        p = xyz[heavy[t]]
        if not _inside(p, lo, hi):
            pen += w[8]
            break
    out[10] = pen
    return out


class GridScorer:
    def __init__(self, rec, lig, box, weights=P.M5, spacing=P.GRID_SPACING, pad=P.GRID_PAD, cache_dir=None,
                 torsion="mmff"):
        if pad != P.GRID_PAD:
            raise ValueError("Kapsam payı referans skorerle aynı olmalı (GRID_PAD)")
        ref = ReferenceScorer(rec, lig, box, weights, torsion=torsion)
        self.ref, self.n_evals, self.spacing = ref, 0, float(spacing)
        self.origin, self.shape = grid_geometry(ref.cov_lo, ref.cov_hi, self.spacing)
        self.grids, self.from_cache = self._load_or_build(rec, box, dict(weights), cache_dir)

        i64 = lambda a: np.ascontiguousarray(np.asarray(a, dtype=np.int64))
        lt = ref.lt
        m_lo, m_hi = ref.cov_lo - PREFILTER_MARGIN, ref.cov_hi + PREFILTER_MARGIN
        near = lambda x: np.all((x >= m_lo) & (x <= m_hi), axis=-1) if len(x) else np.zeros(0, bool)
        p_don = rec.donor_h[near(rec.xyz[rec.donor_h[:, 0]])] if len(rec.donor_h) else rec.donor_h
        cp = [(m, p) for m, p in ref.coord_points if near(np.asarray(p)[None])[0]]
        l_nb_ptr, l_nb_idx = _csr(lt["acc_nb"])
        p_nb_ptr, p_nb_idx = _csr(rec.neighbors)
        cho_keep = near(rec.cho_h_xyz) if len(rec.cho_c) else np.zeros(0, bool)
        self._args = (
            i64(ref.lig_heavy), i64(lt["ptype"][ref.lig_heavy]), self.grids, self.origin, self.spacing, i64(self.shape),
            ref.cov_lo, ref.cov_hi, ref.lo, ref.hi, i64(ref.root_heavy),
            i64(ref.l_acc), i64(ref.l_acc_o), i64(lt["charge"]), l_nb_ptr, l_nb_idx, i64(ref.l_don).reshape(-1, 2),
            i64(ref.l_cho).reshape(-1, 2),
            np.ascontiguousarray(rec.xyz), i64(rec.charge), p_nb_ptr, p_nb_idx, i64(p_don).reshape(-1, 2),
            i64(ref.p_acc[near(rec.xyz[ref.p_acc])]), i64(ref.p_acc_o[near(rec.xyz[ref.p_acc_o])]),
            np.ascontiguousarray(rec.cho_h_xyz[cho_keep]).reshape(-1, 3), i64(rec.cho_c[cho_keep]),
            i64([m for m in ref.eq14_metals if near(rec.xyz[m][None])[0]]),
            i64([m for m, _ in cp]), np.array([p for _, p in cp], dtype=np.float64).reshape(-1, 3),
            i64(ref.clash_pairs).reshape(-1, 2), np.ascontiguousarray(ref.clash_rc, dtype=np.float64),
            i64(ref.tors_quads).reshape(-1, 4), np.ascontiguousarray(ref.tors_phi0, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(ref.tors_table, dtype=np.float64).reshape(-1, 360),
            np.array([ref.w["w_hb"], ref.w["w_hb_ch"], ref.w["w_hb_cho"], ref.w["w_met"], ref.w["w_met_ch"],
                      ref.w["w_tors"], P.CLASH_W, P.W_CLASH, P.SITE_CONST], dtype=np.float64),
        )

    def _load_or_build(self, rec, box, weights, cache_dir):
        key = None
        if cache_dir is not None:
            h = hashlib.sha256()
            h.update(np.ascontiguousarray(rec.xyz).tobytes())
            h.update(np.ascontiguousarray(rec.ptype).tobytes())
            # Izgara değerini belirleyen her şey: Tablo 2 eşlemesi, Tablo 3 parametreleri, kesim ve ızgara kodu.
            h.update(kind_table().tobytes())
            for arr in param_tables(weights):
                h.update(np.ascontiguousarray(arr).tobytes())
            h.update(repr(float(PLP_CUTOFF)).encode())
            h.update(Path(_grid_module.__file__).read_bytes())
            h.update(json.dumps(dict(box={k: list(map(float, v)) for k, v in box.items()}, weights=weights,
                                     spacing=self.spacing, pad=P.GRID_PAD, version=__version__),
                                sort_keys=True).encode())
            key = Path(cache_dir) / f"{h.hexdigest()}.npz"
            if key.exists():
                try:
                    with np.load(key) as z:
                        if np.array_equal(z["origin"], self.origin) and np.array_equal(z["shape"], self.shape):
                            return z["grids"].copy(), True
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as e:
                    # Görev 5: bozuk önbellek dosyası yeniden kurulur ve atomik olarak değiştirilir. Öldürülen süreçten
                    # kalan <anahtar>.<pid>.tmp.npz dosyaları zararsızdır ve elle silinebilir.
                    warnings.warn(f"Bozuk ızgara önbelleği yeniden kuruluyor: {key.name} ({type(e).__name__})")
        grids = build_grids(rec, self.origin, self.shape, self.spacing, weights)
        if key is not None:
            key.parent.mkdir(parents=True, exist_ok=True)
            tmp = key.parent / f"{key.stem}.{os.getpid()}.tmp.npz"   # Görev 5: süreç başına geçici ad (yarış yok)
            np.savez(tmp, grids=grids, origin=self.origin, shape=self.shape)
            os.replace(tmp, key)
        return grids, False

    def terms(self, xyz):
        out = _all_terms(np.ascontiguousarray(xyz, dtype=np.float64), *self._args)
        return {k: float(v) for k, v in zip(TERM_KEYS, out)}

    def score(self, xyz):
        self.n_evals += 1
        return float(_all_terms(np.ascontiguousarray(xyz, dtype=np.float64), *self._args).sum())
