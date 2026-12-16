"""Plan 8 Görev 8 eki: araçlar arası hız ölçümü (özet ve PowerShell komutu)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import bench_tools  # noqa: E402


def test_summarize_excludes_warmup_and_failures():
    rows = [dict(arm="vina_cpu1", rc=0, wall_s=w, cpu_s=w, warmup=wu) for w, wu in ((99.0, True), (10.0, False), (20.0, False), (30.0, False))]
    rows += [dict(arm="lipdock", rc=1, wall_s=5.0, cpu_s=None), dict(arm="lipdock", rc=0, wall_s=4.0, cpu_s=16.0)]
    s = bench_tools.summarize(rows)
    assert s["vina_cpu1"] == dict(n=3, n_failed=0, median_wall_s=20.0, max_wall_s=30.0, median_cpu_s=20.0)
    assert s["lipdock"]["n_failed"] == 1 and s["lipdock"]["median_cpu_s"] == 16.0
    assert s["lipdock_gnn"]["n"] == 0 and s["lipdock_gnn"]["median_wall_s"] is None


def test_ps_command_and_parse():
    cmd = bench_tools.ps_command("C:\\x\\lipdock.exe", ["-r", "C:\\a b\\r.pdbqt", "--seed", "1", "it's"])
    assert cmd[0].endswith("powershell.exe") and "'C:\\a b\\r.pdbqt'" in cmd[-1] and "'it''s'" in cmd[-1]
    assert bench_tools.parse_ps("satır\nKJ_RESULT 0 12,5\n") == (0, 12.5)
    assert bench_tools.parse_ps("bozuk") == (None, None)
