"""Numba Nelder-Mead poz cilası (sonucu koruyan hızlandırma 2; kullanıcı kararı 04.10.2026).

local.refine_pose + PoseBuilder + GridScorer.score yolunun bit düzeyinde aynı Numba karşılığı: aynı simpleks
adımları ve katsayılar (local.ALPHA, GAMMA, RHO, SIGMA), aynı durma ölçütü ve yeniden başlatma kuralı, aynı bütçe
sayımı (bütçe dolunca o ana kadarki en iyi nokta), sonlu olmayan değer sonsuz. Toplamlar NumPy ile aynı sırayla
yapılır: terim toplamı NumPy ikili (pairwise) toplamı, simpleks ağırlık merkezi eksen 0 boyunca sıralı toplam (ilk
değer 0,0). Eşdeğerlik tests/test_fastlocal.py ile sınanır.

Görev 4b (kullanıcı kararı 05.10.2026): kesin skorda cila için `refine_pose_exact` ve çekirdekleri (`_feval_exact`,
`_simplex_exact`, `nelder_mead_pose_exact`). Izgara sürümünün satır satır kopyasıdır; tek fark skor çağrısı
(fastexact._exact_score, terimlerin ardışık toplamı, ReferenceScorer.score ile aynı sıra) ve argüman demetleri (e, s).
Izgara yolu (motor A) değişmez. Python local.refine_pose + ReferenceScorer yoluna eşdeğerlik tests/test_fastexact.py.
"""
import numpy as np
from numba import njit

from .fastexact import _exact_score
from .fastpose import build_xyz
from .fastscore import _all_terms
from .local import ALPHA, GAMMA, NM_TOL, RHO, SIGMA, STEP_ROT, STEP_TORS, STEP_TRANS, TINY


@njit(cache=True)
def np_sum(a):
    """NumPy float64 add.reduce ile aynı sıra: başlangıç 0,0 + pairwise_sum (n < 8 sıralı; 8 <= n <= 128 sekiz
    birikimli blok, kalan sıralı)."""
    n = a.shape[0]
    if n < 8:
        res = 0.0
        for i in range(n):
            res += a[i]
        return 0.0 + res
    r0, r1, r2, r3, r4, r5, r6, r7 = a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]
    i = 8
    while i < n - (n % 8):
        r0 += a[i]
        r1 += a[i + 1]
        r2 += a[i + 2]
        r3 += a[i + 3]
        r4 += a[i + 4]
        r5 += a[i + 5]
        r6 += a[i + 6]
        r7 += a[i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[i]
        i += 1
    return 0.0 + res


@njit(cache=True)
def _frac(a, b):
    return 2.0 * abs(a - b) / (abs(a) + abs(b) + TINY)


@njit(cache=True)
def _feval(x, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, out, s):
    if cnt[0] >= max_evals:
        return np.inf, False
    cnt[0] += 1
    build_xyz(xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, x[3:6], x[0:3], x[6:], out)
    v = np_sum(_all_terms(out, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15], s[16], s[17], s[18], s[19], s[20], s[21], s[22], s[23], s[24], s[25], s[26], s[27], s[28], s[29], s[30], s[31], s[32], s[33], s[34], s[35]))
    if not np.isfinite(v):
        v = np.inf
    if v < best[0]:
        best[0] = v
        best_x[:] = x
    return v, True


@njit(cache=True)
def _simplex(x0, step, tol, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
             out, s):
    """local._simplex ile aynı; bütçe dolarsa False."""
    n = x0.shape[0]
    pts = np.empty((n + 1, n))
    for j in range(n):
        pts[0, j] = x0[j]
    for i in range(n):
        for j in range(n):
            pts[i + 1, j] = x0[j] + step[i] * (1.0 if i == j else 0.0)
    vals = np.empty(n + 1)
    for k in range(n + 1):
        v, ok = _feval(pts[k], cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                       out, s)
        if not ok:
            return False
        vals[k] = v
    xbar = np.empty(n)
    xt = np.empty(n)
    while True:
        o = np.argsort(vals, kind="mergesort")
        pts = pts[o]
        vals = vals[o]
        fl, fh = vals[0], vals[n]
        if np.isfinite(fh) and _frac(fh, fl) < tol:
            return True
        for j in range(n):
            acc = 0.0
            for i in range(n):
                acc = acc + pts[i, j]
            xbar[j] = acc / n
        xr = (1.0 + ALPHA) * xbar - ALPHA * pts[n]
        fr, ok = _feval(xr, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, out, s)
        if not ok:
            return False
        if fr < vals[0]:
            xe = (1.0 + ALPHA * GAMMA) * xbar - ALPHA * GAMMA * pts[n]
            fe, ok = _feval(xe, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                            out, s)
            if not ok:
                return False
            if fe < fr:
                pts[n, :] = xe
                vals[n] = fe
            else:
                pts[n, :] = xr
                vals[n] = fr
            continue
        if fr < vals[n - 1]:
            pts[n, :] = xr
            vals[n] = fr
            continue
        if fr < vals[n]:
            xc = (1.0 + RHO * ALPHA) * xbar - RHO * ALPHA * pts[n]
            fc, ok = _feval(xc, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                            out, s)
            if not ok:
                return False
            if fc <= fr:
                pts[n, :] = xc
                vals[n] = fc
                continue
        else:
            xcc = (1.0 - RHO) * xbar + RHO * pts[n]
            fcc, ok = _feval(xcc, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                             out, s)
            if not ok:
                return False
            if fcc < vals[n]:
                pts[n, :] = xcc
                vals[n] = fcc
                continue
        for j in range(1, n + 1):
            for k in range(n):
                xt[k] = pts[0, k] + SIGMA * (pts[j, k] - pts[0, k])
            pts[j, :] = xt
            v, ok = _feval(pts[j], cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                           out, s)
            if not ok:
                return False
            vals[j] = v


@njit(cache=True)
def nelder_mead_pose(x0, step, tol, max_evals, restarts, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, s):
    """local.nelder_mead (f = ızgara skoru) karşılığı: (en iyi x, en iyi f, değerlendirme, yeniden başlatma, bütçe)."""
    cnt = np.zeros(1, dtype=np.int64)
    best = np.full(1, np.inf)
    best_x = x0.copy()
    out = np.empty_like(xyz0)
    n_restarts = 0
    ok = _simplex(x0, step, tol, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                  out, s)
    while ok and restarts:
        before = best[0]
        n_restarts += 1
        ok = _simplex(best_x.copy(), step, tol, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k,
                      mv_ptr, mv_idx, out, s)
        if not ok:
            break
        if not (np.isfinite(before) and np.isfinite(best[0])) or _frac(before, best[0]) < tol:
            break
    return best_x, best[0], cnt[0], n_restarts, not ok


def refine_pose_fast(builder, scorer, rotvec, trans, tors, max_evals=2000, tol=NM_TOL, restarts=True):
    """local.refine_pose(builder, scorer, ...) ile aynı dönüş (dict); bit düzeyinde aynı sonuç."""
    tors = np.asarray(tors, dtype=np.float64)
    x0 = np.concatenate([np.asarray(trans, dtype=np.float64), np.asarray(rotvec, dtype=np.float64), tors])
    step = np.concatenate([np.full(3, STEP_TRANS), np.full(3, STEP_ROT), np.full(len(tors), STEP_TORS)])
    a = builder.arrays
    x, fx, n, n_restarts, hit = nelder_mead_pose(x0, step, float(tol), int(max_evals), bool(restarts), a["xyz0"],
                                                 a["center"], a["order"], a["bond_j"], a["bond_k"], a["mv_ptr"],
                                                 a["mv_idx"], scorer._args)
    scorer.n_evals += int(n)
    return dict(rotvec=x[3:6].copy(), trans=x[:3].copy(), tors=x[6:].copy(), xyz=builder.build(x[3:6], x[:3], x[6:]),
                score=float(fx), n_evals=int(n), hit_budget=bool(hit), restarts=int(n_restarts))


# ---------------- Görev 4b: kesin skorda Nelder-Mead (ızgara sürümünün kopyası, yalnız skor çağrısı farklı) ----------------
@njit(cache=True)
def _feval_exact(x, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, out, e, s):
    if cnt[0] >= max_evals:
        return np.inf, False
    cnt[0] += 1
    build_xyz(xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx, x[3:6], x[0:3], x[6:], out)
    v = _exact_score(out, e, s)
    if not np.isfinite(v):
        v = np.inf
    if v < best[0]:
        best[0] = v
        best_x[:] = x
    return v, True


@njit(cache=True)
def _simplex_exact(x0, step, tol, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                   out, e, s):
    """_simplex ile aynı (kesin skor); bütçe dolarsa False."""
    n = x0.shape[0]
    pts = np.empty((n + 1, n))
    for j in range(n):
        pts[0, j] = x0[j]
    for i in range(n):
        for j in range(n):
            pts[i + 1, j] = x0[j] + step[i] * (1.0 if i == j else 0.0)
    vals = np.empty(n + 1)
    for k in range(n + 1):
        v, ok = _feval_exact(pts[k], cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr,
                             mv_idx, out, e, s)
        if not ok:
            return False
        vals[k] = v
    xbar = np.empty(n)
    xt = np.empty(n)
    while True:
        o = np.argsort(vals, kind="mergesort")
        pts = pts[o]
        vals = vals[o]
        fl, fh = vals[0], vals[n]
        if np.isfinite(fh) and _frac(fh, fl) < tol:
            return True
        for j in range(n):
            acc = 0.0
            for i in range(n):
                acc = acc + pts[i, j]
            xbar[j] = acc / n
        xr = (1.0 + ALPHA) * xbar - ALPHA * pts[n]
        fr, ok = _feval_exact(xr, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                              out, e, s)
        if not ok:
            return False
        if fr < vals[0]:
            xe = (1.0 + ALPHA * GAMMA) * xbar - ALPHA * GAMMA * pts[n]
            fe, ok = _feval_exact(xe, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr,
                                  mv_idx, out, e, s)
            if not ok:
                return False
            if fe < fr:
                pts[n, :] = xe
                vals[n] = fe
            else:
                pts[n, :] = xr
                vals[n] = fr
            continue
        if fr < vals[n - 1]:
            pts[n, :] = xr
            vals[n] = fr
            continue
        if fr < vals[n]:
            xc = (1.0 + RHO * ALPHA) * xbar - RHO * ALPHA * pts[n]
            fc, ok = _feval_exact(xc, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr,
                                  mv_idx, out, e, s)
            if not ok:
                return False
            if fc <= fr:
                pts[n, :] = xc
                vals[n] = fc
                continue
        else:
            xcc = (1.0 - RHO) * xbar + RHO * pts[n]
            fcc, ok = _feval_exact(xcc, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr,
                                   mv_idx, out, e, s)
            if not ok:
                return False
            if fcc < vals[n]:
                pts[n, :] = xcc
                vals[n] = fcc
                continue
        for j in range(1, n + 1):
            for k in range(n):
                xt[k] = pts[0, k] + SIGMA * (pts[j, k] - pts[0, k])
            pts[j, :] = xt
            v, ok = _feval_exact(pts[j], cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr,
                                 mv_idx, out, e, s)
            if not ok:
                return False
            vals[j] = v


@njit(cache=True)
def nelder_mead_pose_exact(x0, step, tol, max_evals, restarts, xyz0, center, order, bond_j, bond_k, mv_ptr, mv_idx,
                           e, s):
    """nelder_mead_pose ile aynı (f = kesin skor): (en iyi x, en iyi f, değerlendirme, yeniden başlatma, bütçe)."""
    cnt = np.zeros(1, dtype=np.int64)
    best = np.full(1, np.inf)
    best_x = x0.copy()
    out = np.empty_like(xyz0)
    n_restarts = 0
    ok = _simplex_exact(x0, step, tol, cnt, best, best_x, max_evals, xyz0, center, order, bond_j, bond_k, mv_ptr,
                        mv_idx, out, e, s)
    while ok and restarts:
        before = best[0]
        n_restarts += 1
        ok = _simplex_exact(best_x.copy(), step, tol, cnt, best, best_x, max_evals, xyz0, center, order, bond_j,
                            bond_k, mv_ptr, mv_idx, out, e, s)
        if not ok:
            break
        if not (np.isfinite(before) and np.isfinite(best[0])) or _frac(before, best[0]) < tol:
            break
    return best_x, best[0], cnt[0], n_restarts, not ok


def refine_pose_exact(builder, scorer, rotvec, trans, tors, max_evals=2000, tol=NM_TOL, restarts=True):
    """refine_pose_fast ile aynı dönüş (dict) ve aynı Nelder-Mead ayarları; skor fastexact.ExactFastScorer (kesin)."""
    tors = np.asarray(tors, dtype=np.float64)
    x0 = np.concatenate([np.asarray(trans, dtype=np.float64), np.asarray(rotvec, dtype=np.float64), tors])
    step = np.concatenate([np.full(3, STEP_TRANS), np.full(3, STEP_ROT), np.full(len(tors), STEP_TORS)])
    a = builder.arrays
    e, s = scorer._args
    x, fx, n, n_restarts, hit = nelder_mead_pose_exact(x0, step, float(tol), int(max_evals), bool(restarts),
                                                       a["xyz0"], a["center"], a["order"], a["bond_j"], a["bond_k"],
                                                       a["mv_ptr"], a["mv_idx"], e, s)
    scorer.n_evals += int(n)
    return dict(rotvec=x[3:6].copy(), trans=x[:3].copy(), tors=x[6:].copy(), xyz=builder.build(x[3:6], x[:3], x[6:]),
                score=float(fx), n_evals=int(n), hit_budget=bool(hit), restarts=int(n_restarts))
