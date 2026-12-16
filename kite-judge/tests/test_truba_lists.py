"""Plan 5 Görev 7: TRUBA betikleri ve rsync listeleri (kilitli kümeler gitmez; tek iş parçacığı; dizi dilimi)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tools/truba"


def _lines(name):
    return [l.strip() for l in (T / name).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def test_push_list_excludes_locked():
    lines = _lines("rsync_push.txt") + (T / "push.sh").read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    for bad in ("prepared_pb1", "posebusters_v1/source", "baselines/", "r05_dev_pool", "pdbbind/", "_k3/runs", "cases.json"):
        assert bad not in text, bad
    entries = _lines("rsync_push.txt")
    for e in entries:
        if e.startswith("data/"):
            assert e.endswith("_ids.txt"), e          # data/ altından yalnız kimlik listeleri
    assert "splits/motorB/" in entries and "MANIFEST_SHA256.json" in entries
    assert "20261004T202817Z_k3/protocol_freeze.json" in text and "20261004T202817Z_k3/runs" not in text
    assert "lipdock_wsl/bin/vina" in text


def test_sbatch_single_thread_env():
    for name in ("pool.sbatch", "feat.sbatch"):
        s = (T / name).read_text(encoding="utf-8")
        assert "OMP_NUM_THREADS=1" in s and "NUMBA_NUM_THREADS=1" in s and "--out-suffix" in s and "--ids-file" in s
        assert "#SBATCH --cpus-per-task=16" in s


def test_sbatch_array_uses_ids():
    s = (T / "pool.sbatch").read_text(encoding="utf-8")
    assert "SLURM_ARRAY_TASK_ID" in s and "ids.txt" in s and "CHUNK" in s


def test_env_pins_versions():
    s = (T / "env.sh").read_text(encoding="utf-8")
    assert "requirements-truba.txt" in s and "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644" in s
    req = _lines("requirements-truba.txt")
    assert req and all("==" in l for l in req) and any(l.startswith("lightgbm==4.7.0") for l in req)
