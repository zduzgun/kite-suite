"""Serbest kip (`free_kabsch`) için cep hizalaması.

DESIGN bölüm 5 yedek yolunun kalıpsız biçimi: Boltz cebi kendi çerçevesinde tahmin eder; tahmin edilen cep
C-alfa atomları hazırlanmış reseptörün aynı atomlarına Kabsch ile hizalanır ve aynı dönüşüm liganda uygulanır
(BENCH_F Boltz kolundaki `f3_rows_boltz.py` kuralı).
"""
import numpy as np


def kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`mobile @ R + t` ile `target`'a en iyi oturan (R, t); yansıma düzeltmeli."""
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mc, tc = mobile.mean(0), target.mean(0)
    h = (mobile - mc).T @ (target - tc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return r, tc - mc @ r


def align_ligand_by_pocket(pred_ca: np.ndarray, ref_ca: np.ndarray,
                           ligand_xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Tahmin edilen cep C-alfa'larını reseptöre hizalayan dönüşümü liganda uygular; (ligand, cep RMSD)."""
    pred_ca = np.asarray(pred_ca, dtype=np.float64)
    ref_ca = np.asarray(ref_ca, dtype=np.float64)
    if pred_ca.shape != ref_ca.shape or len(pred_ca) < 3:
        raise ValueError("en az 3 eşleşen C-alfa gerekir")
    r, t = kabsch(pred_ca, ref_ca)
    rmsd = float(np.sqrt(((pred_ca @ r + t - ref_ca) ** 2).sum(1).mean()))
    return np.asarray(ligand_xyz, dtype=np.float64) @ r + t, rmsd
