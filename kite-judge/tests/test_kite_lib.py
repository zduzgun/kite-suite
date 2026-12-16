"""Plan 4 Görev 6: tune poz kütüphanesi ve işleme (gerçek vakalarla küçük örnek)."""
import json

import numpy as np

import kite_dev as KD
import kite_lib as L
from kitedock import evalkit

DIAG = KD.ROOT / "artifacts/20261005T030237Z_diag/cases.jsonl"


def _diag_rmsd():
    out = {}
    for l in DIAG.read_text(encoding="utf-8").splitlines():
        for r in json.loads(l)["rows"]:
            out[(r["id"], int(r["seed"]))] = r["kite_rmsd"][0]
    return out


def test_lib_build_two_cases(tune_ids):
    texts = KD._vina_texts(tune_ids[:2], (20260926,))
    d = _diag_rmsd()
    for i in tune_ids[:2]:
        rows = L.build_case(evalkit.load_case(i), {20260926: texts[(i, 20260926)]}, seeds=(20260926,))
        assert len(rows) == 1 and rows[0]["status"] == "ok", rows[0].get("error")
        poses = rows[0]["poses"]
        assert [p["src"] for p in poses] == ["kite"] * 9 + ["vina"] * 5
        assert abs(poses[0]["rmsd_file"] - d[(i, 20260926)]) < 1e-6
        assert max(p["fit"] for p in poses) <= L.FIT_MAX_A
        assert L.v0_top1(rows[0]) == (d[(i, 20260926)] <= 2.0)


def test_eval_case_smoke(tune_ids):
    i = tune_ids[0]
    texts = KD._vina_texts([i], (20260926,))
    rows = L.build_case(evalkit.load_case(i), {20260926: texts[(i, 20260926)]}, seeds=(20260926,))
    rows[0]["poses"] = rows[0]["poses"][:2] + rows[0]["poses"][9:10]
    out = L.eval_case(evalkit.load_case(i), rows, L.CONFIGS["C_tripos_exact"], polish_evals=50)
    q = out[0]["poses"]
    assert len(q) == 3 and all("error" not in p for p in q)
    assert all(set(p["terms"]) == set(L.TERM_KEYS) and np.isfinite(p["rmsd"]) for p in q)
    assert all(set(p["extra"]) == {"strain_mmff", "desolv"} for p in q)
    assert all(p["polish_evals"] <= 50 for p in q)
