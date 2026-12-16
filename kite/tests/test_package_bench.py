"""Plan 7 Görev 1: hız ölçüm aracı (duvar süresi ve çekirdek-saniye)."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import bench  # noqa: E402
import pytest  # noqa: E402

need_git = pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="git deposu değil (imaj)")


def test_child_cpu_seconds_counts_grandchildren():
    rc, wall, cpu = bench.child_cpu_seconds(["sh", "-c", f"{sys.executable} -c 'sum(range(10**8))'"])
    assert rc == 0 and cpu > 0.3 and wall >= cpu * 0.5


@need_git
def test_freeze_ids_are_tune_first10(tmp_path):
    from kitedock import evalkit
    study = bench.freeze("9.9.9", ROOT, out_root=tmp_path)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    assert fz["ids"] == sorted(evalkit.load_ids("tune"))[:10] and fz["seed"] == 20260926
    assert fz["modes"] == {"wall": 16, "cpu": 1} and fz["version"] == "9.9.9" and study.name.endswith("_pkg_bench_9.9.9")


def test_analyze_medians_and_rate(tmp_path):
    (tmp_path / "protocol_freeze.json").write_text(json.dumps(dict(ids=["A", "B", "C"], modes={"wall": 16, "cpu": 1})), encoding="utf-8")
    rows = [dict(id=i, mode=m, rc=0, wall_s=w, cpu_s=c) for i, m, w, c in
            [("A", "wall", 10, 50), ("B", "wall", 20, 60), ("C", "wall", 40, 70), ("A", "cpu", 100, 90), ("B", "cpu", 120, 100), ("C", "cpu", 150, 140)]]
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    a = bench.analyze(tmp_path)
    assert a["wall"]["median_wall_s"] == 20 and a["wall"]["max_wall_s"] == 40
    assert a["cpu"]["median_cpu_s"] == 100 and a["ligands_per_day_40core"] == round(40 * 86400 / 100)
    assert a["n_failed"] == 0
