"""K3 hata tanısı aracı: sınıflandırma kuralı ve Vina poz koordinatlarının evalkit ile tutarlılığı."""
import numpy as np

import kite_diag as KG
import kite_dev as KD
from kitedock import evalkit


def test_classify_rules():
    assert KG.classify([1.0, 5.0], -50, 0, None) == "basari"
    assert KG.classify([2.0], -50, 0, None) == "basari"                       # eşik dahil
    assert KG.classify([3.0, 1.5], -50, 3, -60) == "siralama"
    assert KG.classify([3.0] * 9 + [1.0], -50, 0, None) == "belirsiz"         # 10. poz sayılmaz
    assert KG.classify([3.0], -50, 2, -60.0) == "arama"
    assert KG.classify([3.0], -50, 2, -50.0) == "skor"                       # eşitlik skor
    assert KG.classify([3.0], -50, 2, None) == "kayma"
    assert KG.classify([], None, 3, -60) == "hata"


def test_vina_heavy_poses_match_evalkit(case):
    ctx = evalkit.Context(case)
    text = KD._vina_texts([case["id"]], [20260926])[(case["id"], 20260926)]
    hs = KG.vina_heavy_poses(text, ctx)
    ref = [p["rmsd_A"] for p in evalkit.poses_rmsd(text, ctx)]
    assert len(hs) == len(ref) and np.allclose([ctx.rmsd(h) for h in hs], ref, atol=1e-12)
