"""Plan 5 A6: `tools/ft_pilot_gate.py` pilot protokolü (GPU yok, yapay veri ve dondurulmuş gerçek satırlar)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "src"))
import ft_pilot_gate as pg  # noqa: E402


def test_thresholds_are_adr_k2_15():
    assert pg.GATE_MIN == 117 and pg.F2C_EXPECTED == 111 and pg.GATE_MIN - pg.F2C_EXPECTED == 6
    assert pg.DEV_LOOK_LIMIT == 12 and sorted(pg.PILOT_LOOKS.values()) == [1, 2]
    assert pg.TIE_FORMULATION == "T1" and pg.FORMULATIONS == ("T1", "T2")
    assert len(pg.GRID) <= 4 and {tuple(sorted(g)) for g in pg.GRID} == {("ema", "lr")}


def test_grid_is_adr_k2_18():
    # ADR-K2-18 (16.11.2026): EMA açık üç öğrenme hızı ve 1e-4 EMA kapalı kontrol
    assert [(g["lr"], g["ema"]) for g in pg.GRID] == [(3e-5, True), (1e-4, True), (3e-4, True), (1e-4, False)]


@pytest.mark.skipif(not pg.F2C_ROWS.exists(), reason="dondurulmuş kite2_v1 satırları yok")
def test_f2c_count_from_frozen_rows_is_111():
    assert pg.success_count(pg.read_rows(pg.F2C_ROWS), pg.dev_ids(), pg.F2C_ARM) == 111


def test_success_count_missing_row_is_failure():
    from kite2.eval.baselines import BaselineRow

    def row(i, ok):
        return BaselineRow(pdb_id=i, arm="a", seed=pg.PILOT_SEED, status="ok", rmsd=1.0 if ok else 3.0,
                           success_2a=ok, pb_valid=True, stratum="", primary_1478=True, producer="kite2")
    rows = {("x", "a", pg.PILOT_SEED): row("x", True), ("y", "a", pg.PILOT_SEED): row("y", False),
            ("z", "a", 20261202): row("z", True)}  # başka tohum sayılmaz
    assert pg.success_count(rows, ["x", "y", "z", "w"], "a") == 1


def test_source_hashes_track_named_definitions(tmp_path):
    p = tmp_path / "m.py"
    p.write_text("def a():\n    return 1\n\n\nclass B:\n    def f(self):\n        return 1\n\n    def g(self):\n"
                 "        return 1\n", encoding="utf-8")
    names = ("a", "B", "B.f", "B.g")
    h1 = pg.source_hashes(p, names)
    p.write_text("import os\n\n\ndef a():\n    return 1\n\n\nclass B:\n    def f(self):\n        return 1\n\n"
                 "    def g(self):\n        return 2\n", encoding="utf-8")
    h2 = pg.source_hashes(p, names)
    assert h1["a"] == h2["a"] and h1["B.f"] == h2["B.f"], "başka satırlar tanımın özetini değiştirmez"
    assert h1["B"] != h2["B"] and h1["B.g"] != h2["B.g"]
    with pytest.raises(SystemExit, match="bulunamadı"):
        pg.source_hashes(p, ("yok",))
    assert set(pg.source_hashes(ROOT / "tools/ft_train.py")) == set(pg.FT_FUNCTIONS)


def _weights(tmp_path, content=b"agirlik"):
    w = tmp_path / "weights"
    w.mkdir()
    (w / "state_dict.pt").write_bytes(content)
    sha = pg.sha256_file(w / "state_dict.pt")
    (w / "receipt.json").write_text(json.dumps({"files": {"state_dict.pt": {"sha256": sha}}}), encoding="utf-8")
    return w, sha


def test_make_config_is_v1_plus_weight_fields_and_matches_template(tmp_path):
    from kite2.engine.config import load_config
    w, sha = _weights(tmp_path)
    cfg = pg.make_config(w)
    v1 = json.loads(pg.BASE_CONFIG.read_text(encoding="utf-8"))
    assert {k: cfg[k] for k in v1} == v1 and set(cfg) - set(v1) == {"weights_cache", "weights_sha256"}
    assert cfg["weights_sha256"] == sha and Path(cfg["weights_cache"]).is_absolute()
    tpl = json.loads((ROOT / "configs/kite2_v2.template.json").read_text(encoding="utf-8"))
    assert set(tpl) == set(cfg) and {k: tpl[k] for k in v1} == v1
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    assert load_config(p).weights_sha256 == sha  # motor yapılandırması olarak geçerli
    (w / "state_dict.pt").write_bytes(b"bozuk")
    with pytest.raises(SystemExit, match="E_WEIGHTS"):
        pg.make_config(w)


def _eval(ratios, skipped=0):
    return {"by_sigma": {str(float(s)): {"ratio": r} for s, r in zip(pg.SELECT["sigmas"], ratios)},
            "skipped": skipped}


def _rep(w, lr, ema, form="T1", done=100, frame=0, last=0.1):
    return {"weights": {"dir": w}, "formulation": form, "lr": lr, "ema": ema, "steps_done": done,
            "steps_requested": 100, "loss": {"last_k_median": last}, "n_frame_error": frame}


def test_select_drops_broken_and_picks_lowest_mean_ratio():
    evals = {"base": _eval([0.4, 0.3, 0.15, 0.07]),
             "w1": _eval([0.4, 0.2, 0.08, 0.03]), "w2": _eval([0.4, 0.2, 0.07, 0.02]),
             "w3": _eval([0.4, 0.1, 0.05, 0.01]), "w4": _eval([0.5, 0.4, 0.2, 0.1])}
    reports = {"w1": _rep("w1", 1e-4, True), "w2": _rep("w2", 3e-4, True),
               "w3": _rep("w3", 1e-4, False, done=50),  # en iyi skor ama tamamlanmadı: elenir
               "w4": _rep("w4", 3e-4, False)}  # tabandan kötü: elenir
    res = pg.select(evals, reports, "T1")
    assert res["selected"]["weights"] == "w2"
    broken = {r["weights"]: r["broken"] for r in res["candidates"]}
    assert broken["w3"] == ["tamamlanmadı"] and broken["w4"] == ["tabandan iyi değil"] and not broken["w1"]


def test_select_tie_prefers_lower_lr_then_ema_and_none_when_all_broken():
    evals = {"base": _eval([1, 1, 1, 1]), "a": _eval([0.5] * 4), "b": _eval([0.5] * 4), "c": _eval([0.5] * 4)}
    reports = {"a": _rep("a", 3e-4, True), "b": _rep("b", 1e-4, False), "c": _rep("c", 1e-4, True)}
    assert pg.select(evals, reports, "T1")["selected"]["weights"] == "c"
    reports = {"a": _rep("a", 3e-4, True, frame=1)}
    assert pg.select(evals, reports, "T1")["selected"] is None
    with pytest.raises(SystemExit, match="formülasyonu"):
        pg.select(evals, {"a": _rep("a", 3e-4, True, form="T2")}, "T1")


def test_grid_args_cover_two_formulations_times_grid():
    doc = {"grid": list(pg.GRID), "formulations": list(pg.FORMULATIONS), "train": pg.TRAIN,
           "data": {"train_ids": "artifacts/x/train_ids_ok2.txt"}}
    tasks = [pg.grid_args(doc, k) for k in range(8)]
    assert len({" ".join(t) for t in tasks}) == 8
    assert [t[t.index("--formulation") + 1] for t in tasks] == ["T1"] * 4 + ["T2"] * 4
    assert sum("--no-ema" in t for t in tasks) == 2  # formülasyon başına bir kontrol (ADR-K2-18)
    assert sorted(t[t.index("--lr") + 1] for t in tasks) == sorted(["3e-05", "0.0001", "0.0003", "0.0001"] * 2)
    assert all(t[t.index("--multiplicity") + 1] == "32" and t[t.index("--warmup") + 1] == "1000" for t in tasks)
    with pytest.raises(SystemExit, match="E_TASK"):
        pg.grid_args(doc, 8)


def _doc():
    return {"select": pg.SELECT, "train": pg.TRAIN, "grid": list(pg.GRID),
            "data": {"n_val": 530, "val_ids": "a/val_ids_ok2.txt", "train_ids": "a/train_ids_ok2.txt"}}


def _eval_doc(**kw):
    args = {"formulation": "T1", "sigmas": "0.5,2.0,8.0,32.0", "n_noise": 4, "seed": 20261201, "limit": None,
            "ids": "/x/val_ids_ok2.txt"}
    args.update(kw)
    return {"args": args, "n": 530}


def _full_rep(lr=1e-4, ema=True, steps=100, **kw):
    r = {"lr": lr, "ema": ema, "steps_requested": steps, "warmup": 1000, "seed": 20261201, "multiplicity": 32,
         "inputs": {"ids": "/y/train_ids_ok2.txt"}}
    r.update(kw)
    return r


def test_protocol_errors_catch_deviations():
    doc = _doc()
    assert pg.protocol_errors(doc, [_eval_doc()], {"w": _full_rep()}, "T1") == []
    assert pg.protocol_errors(doc, [_eval_doc(n_noise=8)], {"w": _full_rep()}, "T1")
    assert pg.protocol_errors(doc, [_eval_doc(ids="/x/train_ids_ok2.txt")], {"w": _full_rep()}, "T1")
    assert pg.protocol_errors(doc, [_eval_doc(formulation="T2")], {"w": _full_rep()}, "T1")
    assert pg.protocol_errors(doc, [_eval_doc()], {"w": _full_rep(lr=1e-3)}, "T1"), "ızgara dışı lr"
    assert pg.protocol_errors(doc, [_eval_doc()], {"a": _full_rep(), "b": _full_rep(steps=50)}, "T1")
    assert pg.protocol_errors(doc, [_eval_doc()], {"w": _full_rep(warmup=20)}, "T1")
    assert pg.protocol_errors(doc, [_eval_doc()], {"w": _full_rep(multiplicity=16)}, "T1") == []


def test_config_errors_accept_only_weight_fields():
    v1 = json.loads(pg.BASE_CONFIG.read_text(encoding="utf-8"))
    ok = dict(v1, weights_cache="/w", weights_sha256="a" * 64)
    assert pg.config_errors(ok) == []
    assert pg.config_errors(dict(ok, diffusion_samples=20)), "motor ayarı değişemez"
    assert pg.config_errors(dict(ok, extra=1))
    assert pg.config_errors(v1), "ağırlıksız yapılandırma pilot adayı değildir"


@pytest.mark.skipif(not pg.F2C_ROWS.exists(), reason="dondurulmuş kite2_v1 satırları yok")
def test_freeze_then_check_on_frozen_f2c_rows_counts_111_and_fails(tmp_path):
    doc = pg.freeze(tmp_path / "f")
    assert doc["gate"]["f2c_count"] == 111 and doc["gate"]["min_count"] == 117
    assert pg.frozen_changes(doc) == []
    w, _ = _weights(tmp_path)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(pg.make_config(w)), encoding="utf-8")
    res = pg.check(tmp_path / "f/protocol_freeze.json", pg.F2C_ROWS, pg.F2C_ARM, 1, cfg)
    assert res["count"] == 111 and res["passes"] is False and res["config_errors"] == []
