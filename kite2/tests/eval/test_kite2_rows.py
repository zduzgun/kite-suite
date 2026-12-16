"""KITE2 görev çıktısının değerlendirilmesi (Plan 2 Görev 8). Kristal ligand yalnız değerlendiricide."""
import json
import shutil
from pathlib import Path

from kite2.eval import kite2_rows
from kite2.eval.pb import PBChecker

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "data/bench_f/inputs/10GW"


def test_kite2_rows_on_fake_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(CASE / "kristal_ligand.sdf", run / "poses.sdf")
    (run / "result.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    row, wall = kite2_rows.evaluate("10GW", run, 20261201, "kite2_t", CASE, "known_target_new_ligand", True,
                                    pb_checker=PBChecker(), wall_s=12.5)
    assert row.status == "ok" and row.rmsd < 1e-9 and row.success_2a and isinstance(row.pb_valid, bool)
    assert wall == 12.5 and row.producer == "kite2"

    (run / "result.json").write_text(json.dumps({"status": "E_NO_VALID_SAMPLE"}), encoding="utf-8")
    row, _ = kite2_rows.evaluate("10GW", run, 20261201, "kite2_t", CASE, "s", True, pb_checker=PBChecker())
    assert row.status == "E_NO_VALID_SAMPLE" and row.rmsd is None and not row.success_2a and not row.pb_valid

    row, _ = kite2_rows.evaluate("10GW", tmp_path / "missing", 20261201, "kite2_t", CASE, "s", True)
    assert row.status == "E_NO_RESULT"


def test_tsv_roundtrip(tmp_path):
    from kite2.eval.baselines import BaselineRow
    rows = [(BaselineRow("10GW", "kite2_t", 20261201, "ok", 1.2346, True, False, "s", True, "kite2"), 9.5),
            (BaselineRow("10QH", "kite2_t", 20261201, "E_TIMEOUT", None, False, False, "s", False, "kite2"), None)]
    kite2_rows.write_tsv(tmp_path / "r.tsv", rows)
    back = kite2_rows.read_tsv(tmp_path / "r.tsv")
    assert back[("10GW", "kite2_t", 20261201)] == rows[0]
    assert back[("10QH", "kite2_t", 20261201)] == rows[1]
