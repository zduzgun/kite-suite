"""Plan 8 Görev 1: KITE profil aracı (özet biçimi)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import b_profile  # noqa: E402


def test_profile_summary_shape():
    s = b_profile.summarize({"decode": dict(total_s=0.02, n=1000), "terms": dict(total_s=0.06, n=1000)})
    assert set(s) == {"decode", "terms"}
    assert abs(s["decode"]["us_per_eval"] - 20.0) < 1e-9 and abs(s["terms"]["us_per_eval"] - 60.0) < 1e-9
    assert abs(s["decode"]["share"] - 0.25) < 1e-9 and abs(s["decode"]["share"] + s["terms"]["share"] - 1.0) < 1e-12


def test_scaling_summary_slowdown():
    rows = [dict(workers=1, wall_s=60.0, ga_s=45.0, polish_s=15.0), dict(workers=10, wall_s=12.0, ga_s=90.0, polish_s=30.0)]
    out = b_profile.scaling_summary(rows)
    assert out[0]["per_run_slowdown"] == 1.0 and abs(out[1]["per_run_slowdown"] - 2.0) < 1e-12
    assert abs(out[1]["speedup_wall"] - 5.0) < 1e-12
