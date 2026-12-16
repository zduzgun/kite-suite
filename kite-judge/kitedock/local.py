"""Nelder-Mead simpleks yerel iyileştirici (Korb 2009: NMS yerel arama; durma ölçütü simpleksteki en yüksek ve en
düşük fonksiyon değerinin kesirsel aralığı < tolerans; M5 için ref-nmstol 0,0001, Ek Bilgi Tablo 1).

# SOURCE_GAP: simpleks katsayıları Korb 2009'da verilmez (kaynak 44'e gönderme). Standart Nelder-Mead değerleri
# kullanılır: yansıma 1, genişleme 2, daralma 0,5, küçültme 0,5; adım formülleri SciPy Nelder-Mead
# (adaptive=False) ile aynıdır. Başlangıç adımları da kaynakta yok: öteleme 0,5 Å, dönme vektörü 0,1 rad,
# torsiyon 10° (plan).
# SOURCE_GAP (kullanıcı kararı 03.10.2026): yakınsamadan sonra, bütçe kaldıkça en iyi noktadan aynı eksen
# adımlarıyla yeniden başlatılır; bir yeniden başlatma en iyi değeri kesirsel olarak toleranstan az iyileştirince durur
# (Numerical Recipes önerisi).
Her fonksiyon çağrısı bütçeye sayılır; bütçe dolunca o ana kadarki en iyi nokta döner. Sonlu olmayan değer en kötü
(sonsuz) kabul edilir.
"""
import math

import numpy as np

NM_TOL = 1e-4
TINY = 1e-10
ALPHA, GAMMA, RHO, SIGMA = 1.0, 2.0, 0.5, 0.5
STEP_TRANS, STEP_ROT, STEP_TORS = 0.5, 0.1, math.radians(10.0)


class _BudgetExhausted(Exception):
    pass


def _frac(a, b):
    return 2.0 * abs(a - b) / (abs(a) + abs(b) + TINY)


def _simplex(F, x0, step, n, tol):
    """Tek bir Nelder-Mead çalışması; tolerans sağlanınca döner (bütçe dolarsa F istisna atar)."""
    pts = np.vstack([x0] + [x0 + step[i] * np.eye(n)[i] for i in range(n)])
    vals = np.array([F(p) for p in pts])
    while True:
        order = np.argsort(vals, kind="stable")
        pts, vals = pts[order], vals[order]
        fl, fh = vals[0], vals[-1]
        if math.isfinite(fh) and _frac(fh, fl) < tol:
            return
        xbar = np.add.reduce(pts[:-1], 0) / n
        xr = (1.0 + ALPHA) * xbar - ALPHA * pts[-1]
        fr = F(xr)
        if fr < vals[0]:
            xe = (1.0 + ALPHA * GAMMA) * xbar - ALPHA * GAMMA * pts[-1]
            fe = F(xe)
            if fe < fr:
                pts[-1], vals[-1] = xe, fe
            else:
                pts[-1], vals[-1] = xr, fr
            continue
        if fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
            continue
        if fr < vals[-1]:  # dış daralma
            xc = (1.0 + RHO * ALPHA) * xbar - RHO * ALPHA * pts[-1]
            fc = F(xc)
            if fc <= fr:
                pts[-1], vals[-1] = xc, fc
                continue
        else:  # iç daralma
            xcc = (1.0 - RHO) * xbar + RHO * pts[-1]
            fcc = F(xcc)
            if fcc < vals[-1]:
                pts[-1], vals[-1] = xcc, fcc
                continue
        for j in range(1, n + 1):  # küçültme
            pts[j] = pts[0] + SIGMA * (pts[j] - pts[0])
            vals[j] = F(pts[j])


def nelder_mead(f, x0, step, tol=NM_TOL, max_evals=2000, restarts=True, return_info=False):
    """Dönüş: (en iyi x, en iyi f, değerlendirme sayısı) ve return_info ise ek olarak
    dict(restarts=yeniden başlatma sayısı, hit_budget=bütçe doldu mu)."""
    x0 = np.asarray(x0, dtype=np.float64)
    step = np.asarray(step, dtype=np.float64)
    n = len(x0)
    st = {"count": 0, "best_x": x0.copy(), "best_f": math.inf}

    def F(x):
        if st["count"] >= max_evals:
            raise _BudgetExhausted
        st["count"] += 1
        v = float(f(x))
        if not math.isfinite(v):
            v = math.inf
        if v < st["best_f"]:
            st["best_f"], st["best_x"] = v, np.array(x, dtype=np.float64)
        return v

    n_restarts, hit_budget = 0, False
    try:
        _simplex(F, x0, step, n, tol)
        while restarts:
            before = st["best_f"]
            n_restarts += 1
            _simplex(F, st["best_x"].copy(), step, n, tol)
            if not (math.isfinite(before) and math.isfinite(st["best_f"])) or _frac(before, st["best_f"]) < tol:
                break
    except _BudgetExhausted:
        hit_budget = True
    out = (st["best_x"], st["best_f"], st["count"])
    return out + (dict(restarts=n_restarts, hit_budget=hit_budget),) if return_info else out


def refine_pose(lig, scorer, rotvec, trans, tors, max_evals=2000, tol=NM_TOL, restarts=True):
    """Poz parametreleri [öteleme(3), dönme vektörü(3), torsiyonlar(T)] üzerinde Nelder-Mead; her skor çağrısı
    bütçeye sayılır (scorer.n_evals ile aynı)."""
    tors = np.asarray(tors, dtype=np.float64)
    x0 = np.concatenate([np.asarray(trans, dtype=np.float64), np.asarray(rotvec, dtype=np.float64), tors])
    step = np.concatenate([np.full(3, STEP_TRANS), np.full(3, STEP_ROT), np.full(len(tors), STEP_TORS)])

    def f(x):
        return scorer.score(lig.build(x[3:6], x[:3], x[6:]))

    x, fx, n, info = nelder_mead(f, x0, step, tol=tol, max_evals=max_evals, restarts=restarts, return_info=True)
    xyz = lig.build(x[3:6], x[:3], x[6:])
    return dict(rotvec=x[3:6].copy(), trans=x[:3].copy(), tors=x[6:].copy(), xyz=xyz, score=fx, n_evals=n,
                hit_budget=bool(info["hit_budget"]), restarts=int(info["restarts"]))
