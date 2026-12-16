from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_boltz_version():
    assert version("boltz") == "2.2.1"


def test_snapshot_license_is_mit():
    text = (ROOT / "third_party/boltz-2.2.1/LICENSE").read_text(errors="replace")
    assert "MIT License" in text


def test_cuda_visible():
    import torch
    assert torch.cuda.is_available()
