"""Görev 2: ligand modeli, torsiyon ağacı ve poz uydurma."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.ligand import Ligand

# Sentetik esnek ligand: ester, anilin N, iki zincir; dönebilen bağlar SMARTS ile bulunur.
SYNTH = "CCOC(=O)c1ccc(cc1)N(C)CCO"


@pytest.fixture
def rng():
    return np.random.default_rng(20261003)


@pytest.fixture(scope="module", params=["dev_case", "synthetic"])
def lig(request, case):
    if request.param == "dev_case":
        return Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    return Ligand.from_mol(Chem.MolFromSmiles(SYNTH))


@pytest.fixture(scope="module")
def lig_and_ctx(case):
    return Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"])), evalkit.Context(case)


def random_params(lig, rng):
    return rng.normal(size=3), rng.uniform(-5.0, 5.0, 3), rng.uniform(-np.pi, np.pi, len(lig.rot_bonds))


def bond_lengths(lig, xyz):
    return np.array([np.linalg.norm(xyz[b.GetBeginAtomIdx()] - xyz[b.GetEndAtomIdx()]) for b in lig.mol.GetBonds()])


def test_identity_build(lig):
    assert np.allclose(lig.build(np.zeros(3), np.zeros(3), np.zeros(len(lig.rot_bonds))), lig.xyz0, atol=1e-10)


def test_bond_lengths_preserved(lig, rng):
    ref = bond_lengths(lig, lig.xyz0)
    for _ in range(5):
        xyz = lig.build(*random_params(lig, rng))
        assert np.max(np.abs(bond_lengths(lig, xyz) - ref)) < 1e-8


def test_fit_roundtrip(lig, rng):
    assert len(lig.rot_bonds) > 0
    for _ in range(5):
        xyz = lig.build(*random_params(lig, rng))
        rotvec, trans, tors, rmsd = lig.fit(xyz[lig.heavy])
        assert rmsd < 1e-6
        assert np.allclose(lig.build(rotvec, trans, tors)[lig.heavy], xyz[lig.heavy], atol=1e-6)


def test_crystal_fit_reports_rmsd(lig_and_ctx):
    lig, ctx = lig_and_ctx
    assert list(lig.heavy) == list(ctx.heavy)
    rmsd = lig.fit(ctx.targets[0])[3]
    assert 0.0 <= rmsd < 0.5


def test_rigid_ligand_roundtrip(rng):
    lig = Ligand.from_mol(Chem.MolFromSmiles("c1ccccc1"))
    assert lig.rot_bonds == []
    xyz = lig.build(rng.normal(size=3), rng.uniform(-5.0, 5.0, 3), np.zeros(0))
    assert lig.fit(xyz[lig.heavy])[3] < 1e-6


def test_pdbqt_roundtrip(lig_and_ctx, case):
    lig, ctx = lig_and_ctx
    template = case["query_pdbqt"].read_text(encoding="utf-8")
    poses = evalkit.poses_rmsd(lig.to_pdbqt(lig.xyz0, template), ctx)  # atom adı/sırası farklıysa ValueError
    assert len(poses) == 1
    assert abs(poses[0]["rmsd_A"] - ctx.rmsd(lig.xyz0[lig.heavy])) < 2e-3


def test_terminal_polar_h_torsions_kept_but_not_heavy_defined():
    # Kullanıcı kararı (STATE 03.10.2026): terminal OH dalları arama değişkeni kalır; kristal fit'inde
    # ağır atomlarla tanımlı olmadıkları için xyz0 değerinde (fark 0) bırakılır.
    c = evalkit.load_case("6X8D_ARA")
    lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
    assert len(lig.rot_bonds) == 4 and not np.any(lig.tors_heavy)
    rotvec, trans, tors, rmsd = lig.fit(evalkit.Context(c).targets[0])
    assert np.all(tors == 0.0) and rmsd < 0.5


def test_implicit_hydrogens_rejected():
    mol = Chem.MolFromSmiles("CCO")
    from rdkit.Chem import AllChem
    hmol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(hmol, randomSeed=20260926)
    no_h = Chem.RemoveHs(hmol)  # konformer korunur, H'ler örtük olur
    with pytest.raises(ValueError, match="hidrojenler"):
        Ligand(no_h, [])
