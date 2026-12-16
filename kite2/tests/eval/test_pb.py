from pathlib import Path

import pytest
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "data/bench_f/inputs/10GW"


def test_pb_returns_bool():
    from kite2.eval.pb import PBChecker

    with (CASE / "kristal_ligand.sdf").open("rb") as f:
        mol = next(Chem.ForwardSDMolSupplier(f, removeHs=False))
    result = PBChecker().valid(mol, CASE / "reseptor_hazirlanmis.pdb")
    assert isinstance(result, bool)


def test_pb_version_guard(monkeypatch):
    import posebusters

    from kite2.eval.pb import PBChecker

    monkeypatch.setattr(posebusters, "__version__", "0.0.0")
    with pytest.raises(RuntimeError, match="E_PB_VERSION"):
        PBChecker()
