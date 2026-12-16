import json
from pathlib import Path

from e3_gnina_timing import gnina_cmd, summary_stats

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "data/bench_f/inputs/10GW/docking_girdileri"


def test_gnina_cmd_matches_legacy(tmp_path):
    box = json.loads((CASE / "box.json").read_text())
    c, s = box["center_A"], box["size_A"]
    expected = ["/g/gnina", "-r", str(CASE / "receptor.pdbqt"), "-l", str(CASE / "query.sdf"),
                "--center_x", str(c[0]), "--center_y", str(c[1]), "--center_z", str(c[2]),
                "--size_x", str(s[0]), "--size_y", str(s[1]), "--size_z", str(s[2]),
                "--exhaustiveness", "8", "--num_modes", "9", "--seed", "20261201", "--cpu", "1",
                "-o", str(tmp_path / "out.sdf"), "--log", str(tmp_path / "gnina.log")]
    assert gnina_cmd(CASE, "/g/gnina", tmp_path) == expected
    assert "--no_gpu" not in expected


def test_summary_stats_matches_legacy_p90_rule():
    values = list(range(1, 61))  # 60 değer, eski kural: sıralı[int(0,9 * 59)] = sıralı[53] = 54
    assert summary_stats(values) == dict(n=60, median=30.5, mean=30.5, p90=54)
