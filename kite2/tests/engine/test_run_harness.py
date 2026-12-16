"""Koşucu (Plan 2 Görev 8): zaman aşımı, çöken süreç, dev dışı kimlik."""
import json
import os
import sys

import pytest

import kite2_run


def test_run_harness_timeout(tmp_path):
    out = tmp_path / "t"
    res = kite2_run.run_task([sys.executable, "-c", "import time; time.sleep(30)"], out, dict(os.environ), timeout=1)
    assert res["timed_out"] and res["status"] == "E_TIMEOUT" and res["wall_s"] < 10
    assert json.loads((out / "result.json").read_text())["status"] == "E_TIMEOUT"


def test_run_harness_crash_without_result(tmp_path):
    out = tmp_path / "c"
    res = kite2_run.run_task([sys.executable, "-c", "raise SystemExit(7)"], out, dict(os.environ), timeout=30)
    assert res["rc"] == 7 and res["status"] == "E_NO_RESULT" and not res["timed_out"]


def test_refuses_non_dev_ids(tmp_path):
    holdout = (kite2_run.ROOT / "splits/holdout_ids.txt").read_text().split()[:2]
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(holdout))
    with pytest.raises(SystemExit, match="E_NOT_DEV"):
        kite2_run.main(["--ids", str(ids), "--config", str(kite2_run.ROOT / "configs/pilot_v0_inpaint.json"),
                        "--seed", "1", "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()
