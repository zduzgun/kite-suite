"""cuEquivariance çekirdekleri (Plan 2 Görev 10). Yalnız kurulum ve yükleme; sayısal karşılaştırma
`tools/kernels_check.py` ile (betimleyici)."""
import importlib.util

import pytest


def test_kernel_packages_pinned():
    from importlib import metadata
    want = {"cuequivariance": "0.13.0", "cuequivariance-torch": "0.13.0", "cuequivariance-ops-cu13": "0.13.0",
            "cuequivariance-ops-torch-cu13": "0.13.0", "opt-einsum": "3.4.0", "nvidia-ml-py": "13.615.71"}
    for name, version in want.items():
        assert metadata.version(name) == version, name
    assert importlib.util.find_spec("cuequivariance_torch") is not None


def test_cuequivariance_imports_after_preload():
    from kite2.engine import fastload
    fastload.preload_cu13_libs()
    from cuequivariance_torch.primitives.triangle import (  # noqa: F401
        triangle_attention,
        triangle_multiplicative_update,
    )
    import cuequivariance_ops_torch  # noqa: F401


@pytest.mark.gpu
def test_kernel_model_loads_and_flag_set():
    from kite2.engine import driver, fastload
    model = fastload.load_fast(use_kernels=True, settings=driver.InferenceSettings())
    assert model.use_kernels is True
