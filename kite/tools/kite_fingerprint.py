"""Sonucu koruyan değişiklikler için parmak izi (ölçüm notu, test değil; yalnız ekrana yazar).

Aynı tohumla kısa GA koşusu ve küçük docking sonucunun SHA256 özeti ile tam boy GA koşu süresi. Değişiklikten önce ve
sonra aynı özet çıkmalıdır (bit düzeyinde aynı sonuç). Kullanım:
  PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_fingerprint.py [vaka ...]
"""
import hashlib
import sys
import time

import numpy as np

from kitedock import SOURCE_DIGEST, evalkit
from kitedock.dock import DockProblem, dock
from kitedock.ga_core import GAConfig, run_ga

SMALL = GAConfig(pop=20, n_ops=3000)


def main(ids):
    print(f"kaynak özeti {SOURCE_DIGEST}")
    for ident in ids:
        case = evalkit.load_case(ident)
        pr = DockProblem.from_case(case)
        r = run_ga(pr.ga, np.random.SeedSequence(1), SMALL)
        h = hashlib.sha256(r.chroms.tobytes() + r.grid_scores.tobytes() + r.rts.tobytes()).hexdigest()[:16]
        res = dock(case, seed=5, n_runs=2, polish_evals=300, workers=1, cfg=SMALL)
        hd = hashlib.sha256()
        for p in res["poses"]:
            hd.update(np.ascontiguousarray(p["xyz"]).tobytes())
            hd.update(np.array([p["exact"], p["grid"], p["run"]], dtype=np.float64).tobytes())
        t = time.perf_counter()
        run_ga(pr.ga, np.random.SeedSequence(2), GAConfig(n_ops=20000))
        dt = time.perf_counter() - t
        print(f"{ident}: ga {h} dock {hd.hexdigest()[:16]} ({len(res['poses'])} poz, en iyi "
              f"{res['poses'][0]['exact']:.6f}) | run_ga 20000 operasyon {dt:.2f} s ({dt / 20000 * 1e6:.1f} us/op), "
              f"küçük dock {res['timing']['wall_s']:.2f} s (cila {sum(x['polish_s'] for x in res['runs']):.2f} s, "
              f"{res['n_polish_evals']} değ.)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["5SIS_JSM", "8E77_ULP"])
