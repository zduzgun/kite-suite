from pathlib import Path

import pytest
import yaml

import boltz_profile as bp

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "data/bench_f/inputs/10GW"


def test_make_yaml_only_changes_msa(tmp_path):
    original = yaml.safe_load((CASE / "boltz_girdi.yaml").read_text(encoding="utf-8"))
    new = yaml.safe_load(bp.make_yaml(CASE, tmp_path / "x.yaml").read_text(encoding="utf-8"))
    proteins = [e for e in new["sequences"] if "protein" in e]
    assert proteins and all(e["protein"]["msa"] == "empty" for e in proteins)
    for e in original["sequences"]:
        if "protein" in e:
            e["protein"]["msa"] = "empty"
    assert new == original


def test_token_count_10gw():
    doc = yaml.safe_load((CASE / "boltz_girdi.yaml").read_text(encoding="utf-8"))
    seq = sum(len(e["protein"]["sequence"]) for e in doc["sequences"] if "protein" in e)
    assert bp.token_count(doc) == seq + 17  # 6-fosfoglukonat: 17 ağır atom


def test_profile_refuses_without_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="E_NO_CUDA"):
        bp.require_cuda()


def test_gpu_sampler_start_stop():
    sampler = bp.GpuSampler()
    sampler.start()
    peak = sampler.stop()
    assert isinstance(peak, int) and peak >= 0 and not sampler.is_alive()


def test_holdout_ids_are_never_picked():
    holdout = set((ROOT / "splits/holdout_ids.txt").read_text().split())
    assert not set(bp.pick_ids("first", 3)) & holdout
    assert not set(bp.pick_ids("sample", 10)) & holdout
    assert bp.pick_ids("sample", 10) == bp.pick_ids("sample", 10)
