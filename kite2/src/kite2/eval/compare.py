"""Vaka değerleri ve eşleşik bootstrap farkı (BENCH_F F3 ile aynı yöntem).

Kaynak: `legacy_kite/tools/bench_f/f3_analysis.py` `boot_ci` ve `paired`: vaka değeri tohum ortalaması; fark
vaka eşlemeli; bootstrap 10000 tekrar, tohum 20261004, vaka yeniden örnekleme, ortalamaların %2,5 ve %97,5
yüzdelikleri. Satırı olmayan vaka-tohum başarısızdır (paydada kalır).
"""
import numpy as np

from kite2.eval.baselines import success_pb

SEEDS = (20261201, 20261202, 20261203)
BOOT_N, BOOT_SEED = 10000, 20261004


def success_2a(row) -> bool:
    """F3 `is_success`: durum ok ve RMSD ≤ 2,0 Å (PB'siz). Satırdaki `basari_2A` bayrağı tam hassasiyetli
    RMSD'den hesaplanmıştır; TSV'deki RMSD 4 ondalığa yuvarlı olduğu için bayrak kullanılır."""
    return row.status == "ok" and row.success_2a


def case_values(rows: dict, ids, arm: str, criterion=success_pb, seeds=SEEDS) -> np.ndarray:
    """Vaka başına tohum ortalaması; `rows` anahtarı (pdb_id, arm, seed)."""
    return np.array([np.mean([bool(rows.get((i, arm, s)) is not None and criterion(rows[(i, arm, s)]))
                              for s in seeds]) for i in ids], dtype=float)


def boot_ci(diff, n_boot=BOOT_N, seed=BOOT_SEED) -> tuple[float, float]:
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: np.ndarray, b: np.ndarray) -> dict:
    """a eksi b, vaka eşlemeli."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    lo, hi = boot_ci(diff) if len(diff) else (float("nan"), float("nan"))
    return {"n_cases": int(len(diff)), "diff": float(diff.mean()) if len(diff) else None, "ci95": [lo, hi],
            "rate_a": float(np.mean(a)) if len(diff) else None, "rate_b": float(np.mean(b)) if len(diff) else None}
