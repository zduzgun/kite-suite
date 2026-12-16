"""Plan 2 Görev 2: GA uydurma noktaları (Jones 1997 s. 740; sapmalar PLAN2 2 ila 4)."""
import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.fastscore import GridScorer
from kitedock.ligand import Ligand
from kitedock.receptor import Receptor
from kitedock.typing import NONPOLAR

TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float) / np.sqrt(3.0)
LIG = "CCO"


def scorer_for(rec, center, size=12.0, smi=LIG):
    lig = Ligand.from_mol(Chem.MolFromSmiles(smi))
    return GridScorer(rec, lig, {"center_A": list(center), "size_A": [size] * 3})


def nh_receptor():
    return [("N1", "XYZ", 1, (0.0, 0.0, 0.0), "N"), ("H1", "XYZ", 1, (1.01, 0.0, 0.0), "HD"),
            ("C1", "XYZ", 1, (-1.4, 0.5, 0.0), "C"), ("O2", "XYZ", 2, (0.0, 4.0, 0.0), "OA"),
            ("C2", "XYZ", 2, (0.0, 5.23, 0.0), "C")]


def test_donor_virtual_point_2p9(make_receptor):
    from kitedock.site import HB_POINT_DIST, ProteinSites
    rec = make_receptor(nh_receptor())
    ps = ProteinSites(rec, scorer_for(rec, (2.0, 0.0, 0.0)))
    assert HB_POINT_DIST == 2.9
    h = [i for i, k in enumerate(ps.don_kind) if k == 0]
    assert len(h) == 1 and np.allclose(ps.don_pts[h[0]], (2.9, 0.0, 0.0), atol=1e-3)
    assert len(ps.acc_pts) == 1 and np.allclose(ps.acc_pts[0], (0.0, 4.0, 0.0), atol=1e-3)


def test_targets_outside_box_excluded(make_receptor):
    from kitedock.site import ProteinSites
    rec = make_receptor(nh_receptor())
    ps = ProteinSites(rec, scorer_for(rec, (30.0, 0.0, 0.0), size=5.0))
    assert len(ps.don_pts) == 0 and len(ps.acc_pts) == 0 and ps.don_pts.shape == (0, 3)


def test_metal_vertices_are_acceptor_targets(make_receptor):
    from kitedock.site import ProteinSites
    atoms = [("ZN", "ZN", 1, (0.0, 0.0, 0.0), "Zn")]
    for i in range(3):
        atoms += [(f"O{i}", "XYZ", 10 + i, tuple(2.0 * TETRA[i]), "OA"), (f"C{i}", "XYZ", 10 + i, tuple(3.3 * TETRA[i]), "C")]
    rec = make_receptor(atoms)
    ps = ProteinSites(rec, scorer_for(rec, (0.0, 0.0, 0.0)))
    m = [i for i, k in enumerate(ps.don_kind) if k == 1]
    assert len(m) == 1 and np.linalg.norm(ps.don_pts[m[0]] - 2.2 * TETRA[3]) < 5e-3


def test_hydrophobic_points_are_grid_minima(make_receptor):
    from kitedock.site import HYD_MIN_SEP, N_HYD_MAX, ProteinSites
    corners = [(x, y, z) for x in (-2.0, 2.0) for y in (-2.0, 2.0) for z in (-2.0, 2.0)]
    rec = make_receptor([(f"C{i}", "XYZ", i + 1, c, "C") for i, c in enumerate(corners)])
    sc = scorer_for(rec, (0.0, 0.0, 0.0))
    ps = ProteinSites(rec, sc)
    g = sc.grids[NONPOLAR]
    assert N_HYD_MAX == 64 and 0 < len(ps.hyd_pts) <= N_HYD_MAX
    vals = []
    for p in ps.hyd_pts:
        assert np.all(p >= sc.ref.lo - 1e-9) and np.all(p <= sc.ref.hi + 1e-9)
        i, j, k = np.rint((p - sc.origin) / sc.spacing).astype(int)
        v = g[i, j, k]
        assert v < 0 and v <= g[i - 1:i + 2, j - 1:j + 2, k - 1:k + 2].min() + 1e-12
        vals.append(v)
    assert vals == sorted(vals)
    d = np.linalg.norm(ps.hyd_pts[:, None] - ps.hyd_pts[None], axis=-1) + 1e9 * np.eye(len(ps.hyd_pts))
    assert HYD_MIN_SEP == 1.0 and d.min() >= HYD_MIN_SEP - 1e-9      # inceleme: düz bölgede yığılma yok


def test_ligand_sites_and_use_hyd():
    from kitedock.site import LigandSites
    a = LigandSites(Ligand.from_mol(Chem.MolFromSmiles("CCO")))
    assert a.use_hyd is True and len(a.acc_idx) == 1 and a.don_h.shape == (1, 2) and len(a.apolar_idx) == 2
    b = LigandSites(Ligand.from_mol(Chem.MolFromSmiles("OCC(=O)N")))
    assert b.use_hyd is False and len(b.acc_idx) == 2 and len(b.don_h) == 3
    c = LigandSites(Ligand.from_mol(Chem.MolFromSmiles("OCCO")))       # 4 polar özellik < 5 (Jones eşiği)
    assert c.use_hyd is True


def test_ligand_points_virtual_donor():
    from kitedock.site import HB_POINT_DIST, LigandSites, ligand_points
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCO"))
    ls = LigandSites(lig)
    acc, don, apo = ligand_points(ls, lig.xyz0)
    h, d = ls.don_h[0]
    u = (lig.xyz0[h] - lig.xyz0[d]) / np.linalg.norm(lig.xyz0[h] - lig.xyz0[d])
    assert np.allclose(don[0], lig.xyz0[d] + HB_POINT_DIST * u, atol=1e-12)
    assert np.allclose(acc[0], lig.xyz0[2]) and apo.shape == (2, 3)


@pytest.mark.slow
def test_all_dev_cases_sites():
    from kitedock.chromosome import ChromSpec
    from kitedock.site import LigandSites, ProteinSites
    for ident in evalkit.load_ids("dev"):
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        rec = Receptor.from_pdbqt(c["receptor"])
        ps = ProteinSites(rec, GridScorer(rec, lig, c["box"], cache_dir=evalkit.CACHE / "grids"))
        ls = LigandSites(lig)
        assert len(ps.don_pts) + len(ps.acc_pts) > 0, ident
        ChromSpec(len(lig.rot_bonds), ls, ps)                      # E_NO_FIT olmamalı (en az 3 farklı hedef)
