"""Plan 4 Görev 7: son sıralama ağırlıklarının tune kümesinde ayarı (kat dışı değerlendirmeyle).

Kayıp: her vaka-tohumda 9 KITE pozu içinde RMSD <= 2 Å olan (doğru) ve > 2 Å olan (yanlış) her poz çifti için
log(1 + exp(puan_doğru - puan_yanlış)); vaka-tohumlar eşit ağırlıklı (çift ortalaması). Puan, kite_lib.pose_score:
ChemPLP terimi k için r_k * terim_k (r_k >= 0, ceza λ (r_k - 1)², M5 oranı 1), ek terim e için w_e * x_e (w_e >= 0,
ceza λ (w_e σ_e)², x_e ayar kümesindeki standart sapmasıyla ölçeklenir). Ayarlanmayan ChemPLP terimleri r = 1.
Çözücü scipy L-BFGS-B. λ iç katlarla {0,01; 0,1; 1; 10} içinden, iç kat dışı top-1 oranı en yüksek olan (eşitlikte
büyük λ). Dış katlar vaka düzeyinde (aynı vakanın üç tohumu aynı katta), tohum 20261007.
# SOURCE_GAP: kayıp biçimi, ceza ve λ ızgarası kaynakta yok (DESIGN_B bölüm 3, kullanıcı onaylı tasarım).
"""
import numpy as np
from scipy.optimize import minimize

TERM_KEYS = ("plp", "hb", "hb_ch", "hb_cho", "met", "met_ch", "met_coord", "met_coord_ch", "clash", "tors", "site")
SUCCESS_A = 2.0


def feature_names(fit, extra):
    """fit: "extra" (yalnız ek terim ağırlıkları), "plp" (ChemPLP oranları), "all" (ikisi)."""
    if fit == "extra":
        return list(extra)
    if fit == "plp":
        return list(TERM_KEYS)
    if fit == "all":
        return list(TERM_KEYS) + list(extra)
    raise ValueError(f"fit {fit!r}")


def _matrix(rec, feats):
    """Bir vaka-tohumun KITE pozları için (sabit puan, serbest öznitelikler, rmsd); hesaplanamazsa None."""
    poses = [q for q in rec.get("poses", []) if q["src"] == "kite"] if rec.get("status") == "ok" else []
    if not poses or any("terms" not in q or "error" in q for q in poses):
        return None
    f0 = np.zeros(len(poses))
    F = np.zeros((len(poses), len(feats)))
    for a, q in enumerate(poses):
        for k, v in q["terms"].items():
            if k not in feats:
                f0[a] += v
        for b, k in enumerate(feats):
            if k in TERM_KEYS:
                F[a, b] = q["terms"].get(k, 0.0)
            else:
                v = q.get("extra", {}).get(k)
                if v is None:
                    return None
                F[a, b] = v
    return f0, F, np.array([q["rmsd"] for q in poses])


def _pairs(mats):
    """Bütün çiftler: (sabit fark, öznitelik farkı, ağırlık)."""
    d0, dF, w = [], [], []
    n_cs = sum(1 for m in mats if m is not None and (m[2] <= SUCCESS_A).any() and (m[2] > SUCCESS_A).any())
    for m in mats:
        if m is None:
            continue
        f0, F, r = m
        good, bad = np.where(r <= SUCCESS_A)[0], np.where(r > SUCCESS_A)[0]
        if len(good) == 0 or len(bad) == 0:
            continue
        gi, bi = np.repeat(good, len(bad)), np.tile(bad, len(good))
        d0.append(f0[gi] - f0[bi])
        dF.append(F[gi] - F[bi])
        w.append(np.full(len(gi), 1.0 / (len(gi) * n_cs)))
    if not d0:
        return None
    return np.concatenate(d0), np.vstack(dF), np.concatenate(w)


def fit(mats, feats, lam):
    """Ağırlık sözlüğü (pose_score biçiminde) ve çözüm bilgisi. Çift yoksa M5 (ayarsız) döner."""
    is_term = np.array([k in TERM_KEYS for k in feats])
    allF = [m[1] for m in mats if m is not None]
    std = np.std(np.vstack(allF), axis=0) if allF else np.ones(len(feats))
    active = std > 0
    scale = np.where(is_term, 1.0, np.where(active, std, 1.0))
    x0 = np.where(is_term, 1.0, 0.0)
    pr = _pairs(mats)
    if pr is None:
        return {k: (1.0 if t else 0.0) for k, t in zip(feats, is_term)}, dict(n_pairs=0, converged=True)
    d0, dF, w = pr
    dFs = dF / scale                       # ek terimler ölçekli: x_e / σ_e
    target = np.where(is_term, 1.0, 0.0)

    def f(th):
        d = d0 + dFs @ th
        sp = np.logaddexp(0.0, d)
        sig = 0.5 * (1.0 + np.tanh(0.5 * d))
        pen = lam * np.sum(np.where(active, (th - target) ** 2, 0.0))
        g = dFs.T @ (w * sig) + 2.0 * lam * np.where(active, th - target, 0.0)
        return float(np.sum(w * sp) + pen), g

    bounds = [(0.0, None) if a else (x, x) for a, x in zip(active, x0)]
    res = minimize(f, x0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=2000))
    th = res.x / scale
    return {k: float(v) for k, v in zip(feats, th)}, dict(n_pairs=int(len(d0)), converged=bool(res.success),
                                                          loss=float(res.fun))


def _top1_mat(m, feats, weights):
    if m is None:
        return False
    f0, F, r = m
    s = f0 + F @ np.array([weights[k] for k in feats])
    return bool(r[int(np.argmin(s))] <= SUCCESS_A)


def _folds(ids, k, seed):
    uniq = np.array(sorted(set(ids)))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    parts = np.array_split(uniq[perm], k)
    return [set(p.tolist()) for p in parts]


def _choose_lam(mats, ids, feats, lams, k, seed):
    folds = _folds(ids, k, seed)
    best = None
    for lam in lams:
        hits = []
        for fold in folds:
            tr = [m for m, i in zip(mats, ids) if i not in fold]
            wts, _ = fit(tr, feats, lam)
            hits += [_top1_mat(m, feats, wts) for m, i in zip(mats, ids) if i in fold]
        rate = float(np.mean(hits))
        if best is None or rate >= best[1]:              # eşitlikte büyük λ (lams artan sırada)
            best = (lam, rate)
    return best[0]


def cv(recs, feats, seed=20261007, k=5, lams=(0.01, 0.1, 1.0, 10.0)):
    """Kat dışı top-1 oranı (kayıt sayısı paydada; hesaplanamayan vaka-tohum başarısız), son ağırlıklar (bütün tune ile)
    ve kendi uyum oranı."""
    lams = tuple(sorted(lams))
    mats = [_matrix(r, feats) for r in recs]
    ids = [r["id"] for r in recs]
    oof = np.zeros(len(recs), dtype=bool)
    fold_lams = []
    for j, fold in enumerate(_folds(ids, k, seed)):
        tr_idx = [a for a, i in enumerate(ids) if i not in fold]
        te_idx = [a for a, i in enumerate(ids) if i in fold]
        lam = _choose_lam([mats[a] for a in tr_idx], [ids[a] for a in tr_idx], feats, lams, k - 1, seed + 1 + j)
        wts, _ = fit([mats[a] for a in tr_idx], feats, lam)
        for a in te_idx:
            oof[a] = _top1_mat(mats[a], feats, wts)
        fold_lams.append(lam)
    lam_all = _choose_lam(mats, ids, feats, lams, k, seed + 100)
    wts, info = fit(mats, feats, lam_all)
    self_hits = [_top1_mat(m, feats, wts) for m in mats]
    return dict(oof_top1=float(oof.mean()), self_top1=float(np.mean(self_hits)), final_weights=wts, final_lam=lam_all,
                fold_lams=fold_lams, fit_info=info, n_unscorable=int(sum(m is None for m in mats)))
