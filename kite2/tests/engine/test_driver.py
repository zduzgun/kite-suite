"""Trainer'sız sürücünün `boltz predict` ile eşdeğerliği (Plan 2 Görev 1).

İki tahmin birbirine karşı karşılaştırılır; kristal yapı kullanılmaz. `boltz predict` aynı süreçte koşulur ve
`Boltz2.predict_step` sarmalanarak CLI'nin gerçek yığını, CUDA RNG durumu ve çıktısı yakalanır.

Neden iki parça: Boltz öznitelik çıkarırken her başvuru konformer grubuna (`ref_space_uid`) küresel torch CPU
RNG'sinden rastgele katı dönüşüm uygular (`boltz/data/feature/featurizerv2.py:1495-1500`). CLI bunu DataLoader
işçisinde, model kurulumundan sonra türetilen bir tohumla yapar; bu yüzden `ref_pos` sürücüde yalnız katı
dönüşüm kadar farklıdır. (1) Aynı yığın ve aynı tohumla sürücü tahmini CLI ile aynı olmalı. (2) Sürücünün
öznitelikleri `ref_pos` dışında CLI ile bayt olarak aynı, `ref_pos` her grupta katı dönüşüm farkıyla aynı.
"""
import gc
from pathlib import Path

import numpy as np
import pytest
import torch

import boltz_profile as bp
from kite2.engine import driver

SEED = 20261201
FAST = driver.InferenceSettings(recycling_steps=0, sampling_steps=50, diffusion_samples=1)
CASE = "9PSQ"


def test_require_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(driver.EngineError, match="E_NO_CUDA"):
        driver.require_cuda()


def test_featurize_error_is_loud(tmp_path):
    (tmp_path / "manifest.json").write_text('{"records": [{"id": "X", "structure": {}, "chains": [], '
                                            '"interfaces": []}]}', encoding="utf-8")
    with pytest.raises(driver.EngineError, match="E_FEATURIZE"):
        driver.featurize_processed(tmp_path, bp.CACHE / "mols")


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ r - b) ** 2).sum(1).mean()))


def _run_cli_captured(yml: Path, out: Path) -> dict:
    import boltz.main as bm
    from boltz.model.models.boltz2 import Boltz2

    captured, orig = {}, Boltz2.predict_step

    def hooked(self, batch, batch_idx, dataloader_idx=0):
        captured["batch"] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        captured["cuda_rng"] = torch.cuda.get_rng_state().clone()
        res = orig(self, batch, batch_idx, dataloader_idx)
        captured["coords"] = res["coords"].detach().float().cpu().clone()
        return res

    Boltz2.predict_step = hooked
    try:
        bm.predict.main([str(yml), "--out_dir", str(out), "--cache", str(bp.CACHE), "--seed", str(SEED),
                         "--no_kernels", "--override", "--recycling_steps", "0", "--sampling_steps", "50",
                         "--diffusion_samples", "1"], standalone_mode=False)
    finally:
        Boltz2.predict_step = orig
    gc.collect()
    torch.cuda.empty_cache()
    return captured


@pytest.mark.gpu
def test_driver_matches_boltz_cli(tmp_path):
    assert CASE in bp.dev_ids()
    yml = bp.make_yaml(bp.INPUTS / CASE, tmp_path / f"{CASE}.yaml")
    cli = _run_cli_captured(yml, tmp_path / "cli")
    processed = next((tmp_path / "cli").rglob("processed"))
    model = driver.load_model(bp.CACHE, settings=FAST)

    # (1) Aynı yığın, aynı tohum: tahmin adımı aynı.
    batch_cli = driver.to_device(cli["batch"])
    from pytorch_lightning import seed_everything
    seed_everything(SEED, verbose=False)
    assert torch.equal(torch.cuda.get_rng_state(), cli["cuda_rng"])
    pred = driver.predict(model, batch_cli, FAST, SEED)
    diff = float((pred["coords"].float().cpu() - cli["coords"]).abs().max())
    print(f"driver_vs_cli_same_batch_max_A={diff}")
    assert diff <= 1e-3

    # (2) Sürücünün öznitelikleri: ref_pos dışında aynı; ref_pos grup başına katı dönüşüm farkı.
    mine = driver.featurize_processed(processed, bp.CACHE / "mols")
    theirs = cli["batch"]
    assert set(mine) == set(theirs)
    differing = [k for k, v in mine.items() if torch.is_tensor(v)
                 and (v.shape != theirs[k].shape or not torch.equal(v.cpu(), theirs[k].cpu()))]
    assert differing == ["ref_pos"]
    uid = mine["ref_space_uid"][0].cpu().numpy()
    mask = mine["atom_pad_mask"][0].cpu().numpy().astype(bool)
    a = mine["ref_pos"][0].cpu().numpy()
    b = theirs["ref_pos"][0].cpu().numpy()
    worst = max(_kabsch_rmsd(a[(uid == u) & mask], b[(uid == u) & mask])
                for u in np.unique(uid[mask]) if ((uid == u) & mask).sum() >= 3)
    print(f"ref_pos_worst_group_rigid_rmsd_A={worst}")
    assert worst <= 1e-4
