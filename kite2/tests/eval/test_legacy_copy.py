"""src/legacy_eval, KITE değerlendiricisinin birebir kopyası olmalı (Plan 1 Görev 2)."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW = ROOT / "src/legacy_eval"
OLD_SRC = ROOT / "legacy_kite/src/kitedock"
OLD_TOOLS = ROOT / "legacy_kite/tools/bench_f"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_evalkit_and_errors_are_byte_identical():
    for name in ("evalkit.py", "errors.py"):
        assert digest(NEW / name) == digest(OLD_SRC / name), name


def test_f3_mapping_differs_only_in_import_line():
    new = (NEW / "f3_mapping.py").read_bytes().splitlines()
    old = (OLD_TOOLS / "f3_mapping.py").read_bytes().splitlines()
    assert len(new) == len(old)
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    assert diff == [(b"from kitedock.evalkit import atom_signature, stereo_gate",
                     b"from legacy_eval.evalkit import atom_signature, stereo_gate")]
