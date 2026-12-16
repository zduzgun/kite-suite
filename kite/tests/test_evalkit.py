"""Görev 1A: bağımsız değerlendirme modülü ve LIPDock RMSD kayıtlarıyla eşdeğerlik.

Eşdeğerlik testleri yeni docking yapmaz; yalnız kayıtlı Vina pozlarının RMSD'sini yeniden hesaplar.
"""
import csv
import json
from pathlib import Path

import pytest

from kitedock import evalkit

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20260926, 20260927, 20260928)


def test_dev_and_test_ids():
    assert len(evalkit.load_ids("dev")) == 186 and len(evalkit.load_ids("test")) == 222


def test_ids_disjoint():
    assert not set(evalkit.load_ids("dev")) & set(evalkit.load_ids("test"))


def test_context_shapes(case):
    ctx = evalkit.Context(case)
    assert ctx.targets.ndim == 3 and ctx.targets.shape[2] == 3
    assert ctx.targets.shape[1] == len(ctx.heavy) == len(ctx.heavy_pos)
    assert ctx.rmsd(ctx.targets[0]) == pytest.approx(0.0, abs=1e-12)


def test_extract_idempotent(tmp_path):
    archive = ROOT / "baselines/pb2_compare/runs_vina.tar.gz"
    dest = evalkit.extract_archive(archive, tmp_path / "x")
    first = {p: p.stat().st_mtime_ns for p in dest.rglob("*") if p.is_file()}
    assert len(first) > 666
    assert evalkit.extract_archive(archive, tmp_path / "x") == dest
    second = {p: p.stat().st_mtime_ns for p in dest.rglob("*") if p.is_file()}
    assert first == second


@pytest.mark.slow
def test_rmsd_equivalence_vina_pb2():
    root = evalkit.extract_archive(ROOT / "baselines/pb2_compare/runs_vina.tar.gz", evalkit.WORK / "pb2_runs_vina")
    with (ROOT / "baselines/pb2_compare/runs_runs.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["engine"] == "vina"]
    assert len(rows) == 666
    contexts, compared = {}, 0
    for r in rows:
        if r["case"] not in contexts:
            contexts[r["case"]] = evalkit.Context(evalkit.load_case(r["case"]))
        ctx = contexts[r["case"]]
        text = (root / "runs/vina" / r["case"] / f"s{r['seed']}" / "poses.pdbqt").read_text(encoding="utf-8")
        poses = evalkit.poses_rmsd(text, ctx)
        assert abs(poses[0]["rmsd_A"] - float(r["top1_rmsd_A"])) <= 1e-6, (r["case"], r["seed"])
        assert abs(min(p["rmsd_A"] for p in poses[:5]) - float(r["top5_rmsd_A"])) <= 1e-6, (r["case"], r["seed"])
        compared += 1
    assert compared == 666


@pytest.mark.slow
def test_rmsd_equivalence_r05_pool():
    root = evalkit.extract_archive(ROOT / "baselines/r05_dev_pool/r05_pool.tar.gz", evalkit.WORK / "r05_pool")
    rows = json.loads((ROOT / "baselines/r05_dev_pool/analysis.json").read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 186
    for r in rows:
        ctx = evalkit.Context(evalkit.load_case(r["case"]))
        best = min(p["rmsd_A"] for s in SEEDS
                   for p in evalkit.poses_rmsd((root / "pool" / r["case"] / f"s{s}" / "poses.pdbqt").read_text(encoding="utf-8"), ctx))
        assert abs(best - r["oracle"]) <= 1e-6, r["case"]
