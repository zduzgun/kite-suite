"""Hızlı yükleme: önbellek denetimleri (CPU) ve Lightning yoluyla bayt eşdeğerliği (GPU)."""
import json
import os

import pytest
import torch

import boltz_profile as bp
from kite2.engine import driver, fastload

FAST = driver.InferenceSettings(recycling_steps=0, sampling_steps=50, diffusion_samples=1)
SEED = 20261201


def _fake_cache(tmp_path):
    for name in fastload.FILES:
        (tmp_path / name).write_bytes(b"x" * 64)
    receipt = {"files": {}}
    for name in fastload.FILES:
        p = tmp_path / name
        st = p.stat()
        receipt["files"][name] = {"sha256": fastload._sha256(p), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
    return tmp_path


def test_cache_checks_pass_on_intact_cache(tmp_path):
    fastload.verify_weight_cache(_fake_cache(tmp_path))


def test_cheap_check_detects_size_change(tmp_path):
    cache = _fake_cache(tmp_path)
    (cache / "hparams.pt").write_bytes(b"y" * 65)
    with pytest.raises(driver.EngineError, match="E_WEIGHT_CACHE: değişmiş hparams.pt"):
        fastload.check_weight_cache(cache)


def test_full_check_detects_same_size_content_change(tmp_path):
    cache = _fake_cache(tmp_path)
    p = cache / "state_dict.pt"
    st = p.stat()
    p.write_bytes(b"z" * 64)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    fastload.check_weight_cache(cache)
    with pytest.raises(driver.EngineError, match="E_WEIGHT_CACHE: SHA256 farklı state_dict.pt"):
        fastload.verify_weight_cache(cache)


def test_missing_receipt(tmp_path):
    with pytest.raises(driver.EngineError, match="E_WEIGHT_CACHE"):
        fastload.check_weight_cache(tmp_path)


def test_build_rejects_unknown_checkpoint(tmp_path):
    (tmp_path / "x.ckpt").write_bytes(b"not a checkpoint")
    with pytest.raises(driver.EngineError, match="E_WEIGHT_CACHE: beklenmeyen checkpoint"):
        fastload.build_weight_cache(tmp_path / "x.ckpt", tmp_path / "out")


@pytest.mark.parametrize("settings,kernels", [(driver.InferenceSettings(), False), (FAST, False),
                                              (driver.InferenceSettings(step_scale=1.2, diffusion_samples=5), True)])
def test_fast_kwargs_equal_boltz_main(settings, kernels):
    assert fastload.fast_model_kwargs(settings, kernels) == driver.model_kwargs(settings, kernels)


def test_skip_init_is_restored_even_on_error():
    from boltz.model.layers import initialize
    original = initialize.trunc_normal_init_
    with pytest.raises(ValueError):
        with fastload._skip_trunc_normal_init():
            assert initialize.trunc_normal_init_ is not original
            raise ValueError("x")
    assert initialize.trunc_normal_init_ is original


def _batch(tmp_path):
    import boltz.main as bm
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    yml = bp.make_yaml(bp.INPUTS / "9PSQ", tmp_path / "9PSQ.yaml")
    bm.process_inputs(data=[yml], out_dir=tmp_path, ccd_path=bp.CACHE / "ccd.pkl", mol_dir=bp.CACHE / "mols",
                      msa_server_url="", msa_pairing_strategy="greedy", boltz2=True)
    return driver.featurize_processed(tmp_path / "processed", bp.CACHE / "mols")


@pytest.mark.gpu
def test_fast_model_and_prediction_identical(tmp_path):
    fastload.verify_weight_cache()
    batch = _batch(tmp_path)
    slow = driver.load_model(bp.CACHE, settings=FAST)
    pred_slow = driver.predict(slow, batch, FAST, SEED)["coords"].float().cpu()
    fast = fastload.load_fast(settings=FAST)

    a, b = slow.state_dict(keep_vars=False), fast.state_dict(keep_vars=False)
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].device == b[k].device, k
        assert torch.equal(a[k], b[k]), k
    bufs_a, bufs_b = dict(slow.named_buffers()), dict(fast.named_buffers())
    assert list(bufs_a) == list(bufs_b)
    for k in bufs_a:
        assert torch.equal(bufs_a[k], bufs_b[k]) and bufs_a[k].device == bufs_b[k].device, k
    assert slow.hparams == fast.hparams
    del slow
    torch.cuda.empty_cache()

    pred_fast = driver.predict(fast, batch, FAST, SEED)["coords"].float().cpu()
    assert torch.equal(pred_slow, pred_fast)
