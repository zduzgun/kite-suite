"""Plan 2 Görev 1: Numba poz kurucu (fastpose.PoseBuilder), Ligand.build ile eşdeğerlik."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.ligand import Ligand


@pytest.fixture(scope="module")
def ligs(dev_ids):
    out = []
    for ident in dev_ids:
        c = evalkit.load_case(ident)
        out.append(Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"])))
    return out


def test_build_matches_ligand(ligs):
    from kitedock.fastpose import PoseBuilder
    rng = np.random.default_rng(20261004)
    for lig in ligs:
        pb = PoseBuilder(lig)
        for _ in range(50):
            rv, tr = rng.normal(size=3) * 1.5, rng.normal(size=3) * 3.0
            to = rng.uniform(-np.pi, np.pi, size=len(lig.rot_bonds))
            assert np.abs(pb.build(rv, tr, to) - lig.build(rv, tr, to)).max() < 1e-10


def test_zero_params_identity(ligs):
    from kitedock.fastpose import PoseBuilder
    for lig in ligs:
        x = PoseBuilder(lig).build(np.zeros(3), np.zeros(3), np.zeros(len(lig.rot_bonds)))
        assert np.abs(x - lig.xyz0).max() < 1e-12


def test_rigid_ligand_build():
    from kitedock.fastpose import PoseBuilder
    lig = Ligand.from_mol(Chem.MolFromSmiles("c1ccccc1"))
    assert len(lig.rot_bonds) == 0
    rv, tr = np.array([0.3, -0.2, 0.9]), np.array([1.0, 2.0, -3.0])
    assert np.abs(PoseBuilder(lig).build(rv, tr, np.zeros(0)) - lig.build(rv, tr, np.zeros(0))).max() < 1e-10


def test_rotvec_near_pi_finite(ligs):
    from kitedock.fastpose import PoseBuilder
    lig = ligs[0]
    pb, to = PoseBuilder(lig), np.zeros(len(lig.rot_bonds))
    axis = np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5])
    for ang in (np.pi - 1e-9, np.pi, 1e-13, 2 * np.pi - 1e-6):
        x = pb.build(ang * axis, np.zeros(3), to)
        assert np.isfinite(x).all() and np.abs(x - lig.build(ang * axis, np.zeros(3), to)).max() < 1e-9


def test_kernel_writes_out_array(ligs):
    from kitedock.fastpose import PoseBuilder, build_xyz
    lig = ligs[1]
    pb = PoseBuilder(lig)
    a = pb.arrays
    rv, tr, to = np.array([0.1, 0.2, 0.3]), np.array([0.5, -0.5, 1.0]), np.full(len(lig.rot_bonds), 0.7)
    out = np.empty_like(lig.xyz0)
    build_xyz(a["xyz0"], a["center"], a["order"], a["bond_j"], a["bond_k"], a["mv_ptr"], a["mv_idx"], rv, tr, to, out)
    assert np.abs(out - lig.build(rv, tr, to)).max() < 1e-10
