"""Skalar ChemPLP terim fonksiyonları (Korb 2009 denklem 4, 5, 7, 10 ve 18)."""
import numpy as np

from . import params as P


def plp(r, A, B, C, D, E, F):
    """Denklem 4: çekici/itici parçalı doğrusal potansiyel."""
    if r < A:
        return F * (A - r) / A
    if r < B:
        return E * (r - A) / (B - A)
    if r < C:
        return float(E)
    if r <= D:
        return E * (D - r) / (D - C)
    return 0.0


def rep(r, A, B, C, D):
    """Denklem 5: yalnız itici potansiyel (donör-donör, akseptör-akseptör, donör-metal)."""
    if r < A:
        return r * (C - D) / A + D
    if r <= B:
        return -C * (r - A) / (B - A) + C
    return 0.0


def ramp(x, x1, x2):
    """Denklem 10: ChemScore parçalı doğrusal fonksiyonu f(x, x1, x2)."""
    if x <= x1:
        return 1.0
    if x <= x2:
        return (x2 - x) / (x2 - x1)
    return 0.0


def clash(r, rc, w=P.CLASH_W):
    """Denklem 7: ligand iç çakışma f_dist(r, w, r_clash)."""
    if r > rc:
        return 0.0
    return w * (rc * rc - r * r) / (rc * rc)


# SOURCE_GAP: Korb denklem 18 bağlanma bölgesini küreyle tanımlar; kutu tabanlı sapma DESIGN bölüm 5 kararıdır.
def site_penalty(point, heavy_xyz, lo, hi):
    """c_site (denklem 18 ve metin; kutu sapması DESIGN bölüm 5): referans nokta kutu dışındaysa kutuya en kısa
    mesafenin karesi; herhangi bir ağır atom kutu dışındaysa bir kez SITE_CONST."""
    point = np.asarray(point, dtype=np.float64)
    d = np.maximum(lo - point, 0.0) + np.maximum(point - hi, 0.0)
    pen = float(d @ d)
    heavy_xyz = np.asarray(heavy_xyz, dtype=np.float64)
    if np.any(heavy_xyz < lo) or np.any(heavy_xyz > hi):
        pen += P.SITE_CONST
    return pen
