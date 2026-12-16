"""Hızlandırma öncesi fastscore Numba çekirdeklerinin donmuş kopyası (commit 42cc6fa).

Yalnız eşdeğerlik testi içindir (tests/test_fastscore_speed.py): yeni çekirdek aynı girdilerde bu kopyayla bit düzeyinde
aynı terimleri vermelidir. Değiştirilmez.
"""
import numpy as np
from numba import njit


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
    for t in range(acc.shape[0]):
        a = acc[t]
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
def _trilinear(g, p, origin, h, shape):
    out = 0.0
    i0 = np.empty(3, dtype=np.int64)
    f = np.empty(3)
    for d in range(3):
        u = (p[d] - origin[d]) / h
        i = int(np.floor(u))
        if i > shape[d] - 2:
            i = shape[d] - 2
        if i < 0:
            i = 0
        i0[d] = i
        f[d] = u - i
    for dx in range(2):
        wx = f[0] if dx else 1.0 - f[0]
        for dy in range(2):
            wy = f[1] if dy else 1.0 - f[1]
            for dz in range(2):
                wz = f[2] if dz else 1.0 - f[2]
                out += wx * wy * wz * g[i0[0] + dx, i0[1] + dy, i0[2] + dz]
    return out


@njit(cache=True)
def _dihedral(p0, p1, p2, p3):
    b0 = p0 - p1
    b1 = p2 - p1
    b1 = b1 / np.sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2])
    b2 = p3 - p2
    v = b0 - (b0[0] * b1[0] + b0[1] * b1[1] + b0[2] * b1[2]) * b1
    w = b2 - (b2[0] * b1[0] + b2[1] * b1[1] + b2[2] * b1[2]) * b1
    x = v[0] * w[0] + v[1] * w[1] + v[2] * w[2]
    cx = b1[1] * v[2] - b1[2] * v[1]
    cy = b1[2] * v[0] - b1[0] * v[2]
    cz = b1[0] * v[1] - b1[1] * v[0]
    y = cx * w[0] + cy * w[1] + cz * w[2]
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
    for t in range(p_don.shape[0]):
        hh, dd = p_don[t, 0], p_don[t, 1]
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
        r = _norm(xyz[clash_pairs[t, 0]], xyz[clash_pairs[t, 1]])
        rc = clash_rc[t]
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
    pt = np.zeros(3)
    for t in range(root_heavy.shape[0]):
        pt += xyz[root_heavy[t]]
    pt /= root_heavy.shape[0]
    pen = 0.0
    for d in range(3):
        dd = max(lo[d] - pt[d], 0.0) + max(pt[d] - hi[d], 0.0)
        pen += dd * dd
    for t in range(heavy.shape[0]):
        p = xyz[heavy[t]]
        if not _inside(p, lo, hi):
            pen += w[8]
            break
    out[10] = pen
    return out
