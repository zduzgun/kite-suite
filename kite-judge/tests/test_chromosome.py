"""Plan 2 Görev 3: kromozom ve iki geçişli Kabsch çözümü (Jones 1997 s. 740 ila 741)."""
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from scipy.spatial.transform import Rotation

from kitedock import evalkit
from kitedock.fastpose import PoseBuilder
from kitedock.ligand import Ligand
from kitedock.site import LigandSites, ligand_points

E3 = np.zeros((0, 3))


def sites(don=E3, acc=E3, hyd=E3):
    return SimpleNamespace(don_pts=np.asarray(don, float).reshape(-1, 3), acc_pts=np.asarray(acc, float).reshape(-1, 3),
                           hyd_pts=np.asarray(hyd, float).reshape(-1, 3))


def known_pose(lig, seed=1):
    """Rastgele torsiyon baytları ve bilinen R, t ile 'gerçek' poz."""
    from kitedock.chromosome import byte_to_delta
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=len(lig.rot_bonds))
    x = PoseBuilder(lig).build(np.zeros(3), np.zeros(3), byte_to_delta(b))
    r = Rotation.random(random_state=seed).as_matrix()
    t = np.array([3.0, -2.0, 7.0])
    return b, x @ r.T + t


def test_byte_to_delta():
    from kitedock.chromosome import TORS_STEP, byte_to_delta
    assert TORS_STEP == pytest.approx(2 * np.pi / 256)
    d = byte_to_delta(np.array([0, 128, 255]))
    assert d[0] == pytest.approx(-np.pi) and d[1] == pytest.approx(0.0) and d[2] == pytest.approx(-np.pi + 255 * TORS_STEP)


def test_decode_recovers_known_transform(case):
    from kitedock.chromosome import ChromSpec, decode_ref
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    ls = LigandSites(lig)
    b, xt = known_pose(lig)
    acc, don, _ = ligand_points(ls, xt)
    ps = sites(don=acc, acc=don)                     # akseptör i -> don_pts[i], donör H i -> acc_pts[i]
    spec = ChromSpec(len(lig.rot_bonds), ls, ps)
    chrom = np.concatenate([b, np.arange(spec.n_acc), np.arange(spec.n_don), -np.ones(spec.n_hyd, int)]).astype(np.int64)
    rv, tr, to, xyz, n_used = decode_ref(spec, PoseBuilder(lig), ls, ps, chrom)
    assert n_used == spec.n_acc + spec.n_don and np.abs(xyz - xt).max() < 1e-6
    assert np.abs(lig.build(rv, tr, to) - xt).max() < 1e-6


def test_second_pass_drops_far_pair():
    from kitedock.chromosome import two_pass_kabsch
    # 04.10.2026: ilk sürüm (10 nokta, 6 Å aykırı) doğru çiftlerin ilk geçiş kalıntısını eşiğe çok yaklaştırıyordu
    # (en çok 1,24 Å; dönmeye göre biri eşiği aşabiliyordu). Bu düzende doğru çiftler en çok 0,32 Å, aykırı 2,74 Å.
    rng = np.random.default_rng(3)
    p = rng.normal(size=(20, 3)) * 4.0
    r = Rotation.from_rotvec([0.3, -0.5, 0.8]).as_matrix()
    q = p @ r.T + np.array([1.0, 2.0, 3.0])
    q[0] += (3.0, 0.0, 0.0)
    rr, tt, n_used = two_pass_kabsch(p, q)
    assert n_used == 19 and np.abs(rr - r).max() < 1e-9 and np.abs(tt - [1.0, 2.0, 3.0]).max() < 1e-9


def test_second_pass_three_closest():
    from kitedock.chromosome import two_pass_kabsch
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3.0)
    p = np.vstack([tet, [[0.1, 0.0, 0.0]]])
    _, _, n_used = two_pass_kabsch(p, 4.0 * p)        # kalıntılar yaklaşık 3, 3, 3, 3 ve 0,3 Å
    assert n_used == 3


def test_kabsch_degenerate_points_finite():
    # İnceleme (04.10.2026): tekil uydurmada dönme gürültüyle belirlenir; çift sayısı yerine -2 (geçersiz) döner.
    from kitedock.chromosome import two_pass_kabsch, two_pass_nb
    dup = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    for p, q in ((np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float), None), (np.zeros((3, 3)), None),
                 (dup, np.array([[5, 5, 5], [5, 5, 5], [6, 5, 5]], float))):
        q = p + 1.0 if q is None else q
        for r, t, n in (two_pass_kabsch(p, q), two_pass_nb(p, q)):
            assert np.isfinite(r).all() and np.isfinite(t).all() and n == -2
            assert np.abs(r @ r.T - np.eye(3)).max() < 1e-9 and np.linalg.det(r) == pytest.approx(1.0)


def test_rank_extension_adds_next_pair():
    # İkinci geçiş 3 çift seçer (kalıntılar 1,04/1,17/0,66 Å) ama 2 farklı hedef: tekil; sıradaki çift (2,82 Å) eklenir.
    from kitedock.chromosome import two_pass_kabsch, two_pass_nb
    p = np.array([[0, 0, 0], [0.3, 0.2, 0], [3, 0, 0], [0, 3, 1.5]], float)
    q = p.copy()
    q[1] = q[0]
    q[3] = q[3] + (0.0, 0.0, 5.0)
    r1, t1, n1 = two_pass_kabsch(p, q)
    r2, t2, n2 = two_pass_nb(p, q)
    assert n1 == n2 == 4 and np.abs(r1 - r2).max() < 1e-9 and np.abs(t1 - t2).max() < 1e-9


def distinct_targets(spec, c):
    m = c[spec.n_tors:]
    return len({(int(k), int(v)) for k, v in zip(spec.gene_class, m) if v >= 0})


def test_spec_requires_three_distinct_targets():
    from kitedock.chromosome import ChromSpec, FitError
    lig = Ligand.from_mol(Chem.MolFromSmiles("O=CC(=O)C=O"))     # 3 akseptör, donör H yok
    with pytest.raises(FitError) as e:
        ChromSpec(len(lig.rot_bonds), LigandSites(lig), sites(don=[[0.0, 0.0, 0.0]]))   # tek hedef
    assert e.value.code == "E_NO_FIT"


def test_repair_distinct_targets():
    from kitedock.chromosome import ChromSpec, repair
    lig = Ligand.from_mol(Chem.MolFromSmiles("OCC(=O)N"))
    spec = ChromSpec(len(lig.rot_bonds), LigandSites(lig), sites(don=np.eye(3), acc=np.eye(3) * 2))
    rng = np.random.default_rng(5)
    for _ in range(50):
        c = np.zeros(spec.length, dtype=np.int64)
        c[spec.n_tors:] = 0                                       # hepsi aynı hedefe
        c = repair(spec, c, rng)
        assert distinct_targets(spec, c) >= 3


def test_repair_skips_full_class():
    """Görev 4: sınıfının tüm hedefleri kullanılmış gen onarım adayı olamaz (eski sürüm boş hedef listesinden seçerdi)."""
    from kitedock.chromosome import ChromSpec, repair
    lig = Ligand.from_mol(Chem.MolFromSmiles("OC(=O)CC(=O)N"))
    spec = ChromSpec(len(lig.rot_bonds), LigandSites(lig), sites(don=np.eye(3)[:2], acc=np.eye(3) * 2))
    assert spec.n_acc >= 3 and spec.n_don >= 1 and not spec.use_hyd
    rng = np.random.default_rng(11)
    for _ in range(50):
        c = np.zeros(spec.length, dtype=np.int64)
        c[spec.o_acc:spec.o_don] = np.arange(spec.n_acc) % 2       # akseptör sınıfı dolu (2 hedef), paylaşan gen var
        c[spec.o_don:] = -1
        c = repair(spec, c, rng)
        assert distinct_targets(spec, c) >= 3


def test_repair_ensures_three():
    from kitedock.chromosome import ChromSpec, random_chromosome, repair
    lig = Ligand.from_mol(Chem.MolFromSmiles("OCC(=O)N"))
    ls = LigandSites(lig)
    ps = sites(don=np.eye(3), acc=np.eye(3) * 2)
    spec = ChromSpec(len(lig.rot_bonds), ls, ps)
    rng = np.random.default_rng(7)
    for _ in range(100):
        c = random_chromosome(spec, rng)
        c[spec.n_tors:] = -1
        c = repair(spec, c, rng)
        m = c[spec.n_tors:]
        assert (m >= 0).sum() >= 3 and distinct_targets(spec, c) >= 3
        assert np.all(c[:spec.n_tors] >= 0) and np.all(c[:spec.n_tors] < 256)


def test_decode_hydrophobic_only_ligand():
    from kitedock.chromosome import ChromSpec, decode_ref
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCCCC"))
    ls = LigandSites(lig)
    assert ls.use_hyd and len(ls.acc_idx) == 0 and len(ls.don_h) == 0
    b, xt = known_pose(lig, seed=2)
    ps = sites(hyd=xt[ls.apolar_idx])
    spec = ChromSpec(len(lig.rot_bonds), ls, ps)
    chrom = np.concatenate([b, np.arange(spec.n_hyd)]).astype(np.int64)
    *_, xyz, n_used = decode_ref(spec, PoseBuilder(lig), ls, ps, chrom)
    assert n_used == 6 and np.abs(xyz - xt).max() < 1e-6


def test_decode_nb_hydrophobic_only_and_few_mappings():
    from kitedock.chromosome import ChromSpec, decode_nb, nb_args
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCCCC"))
    ls = LigandSites(lig)
    b, xt = known_pose(lig, seed=2)
    ps = sites(hyd=xt[ls.apolar_idx])
    pb = PoseBuilder(lig)
    spec = ChromSpec(len(lig.rot_bonds), ls, ps)
    args = nb_args(spec, pb, ls, ps)
    out, rt = np.empty_like(lig.xyz0), np.empty((4, 3))
    chrom = np.concatenate([b, np.arange(spec.n_hyd)]).astype(np.int64)
    assert decode_nb(chrom, *args, out, rt) == 6 and np.abs(out - xt).max() < 1e-6
    few = chrom.copy()
    few[spec.n_tors + 2:] = -1                                    # yalnız 2 eşleme
    assert decode_nb(few, *args, out, rt) == -1


def test_empty_target_class_and_no_fit_error():
    from kitedock.chromosome import ChromSpec, FitError, random_chromosome
    lig = Ligand.from_mol(Chem.MolFromSmiles("OCC(=O)N"))
    ls = LigandSites(lig)
    spec = ChromSpec(len(lig.rot_bonds), ls, sites(acc=np.eye(4, 3)))   # protein donör yok
    rng = np.random.default_rng(1)
    for _ in range(50):
        c = random_chromosome(spec, rng)
        assert np.all(c[spec.n_tors:spec.n_tors + spec.n_acc] == -1) and (c[spec.n_tors:] >= 0).sum() >= 3
    with pytest.raises(FitError) as e:
        ChromSpec(len(lig.rot_bonds), ls, sites())
    assert e.value.code == "E_NO_FIT"
    two = Ligand.from_mol(Chem.MolFromSmiles("CO"))                       # 1 akseptör + 1 donör H, hidrofobik nokta yok
    with pytest.raises(FitError):
        ChromSpec(len(two.rot_bonds), LigandSites(two), sites(don=np.eye(3), acc=np.eye(3)))


def test_decode_nb_matches_ref(dev_ids):
    # 04.10.2026: ilk sürüm her kromozomda poz eşitliği bekliyordu; 22/600 kromozomda iki özellik aynı hedefe eşli,
    # ikinci geçişte 2 farklı hedef nokta kaldı (tekil değerler [s, 0, 0]); dönme tek değil, iki çözümün amaç değeri
    # aynı. Ölçüt: tekil olmayan uydurmada poz eşitliği; tekil uydurmada aynı amaç değeri. Her durumda Numba pozu kendi
    # R ve t'sinden kurulan pozla aynı olmalı (GA'nın skorladığı poz = aday poz).
    from kitedock.chromosome import ChromSpec, _pairs, decode_nb, decode_ref, nb_args, random_chromosome, rt_to_params, two_pass_kabsch
    from kitedock.fastscore import GridScorer
    from kitedock.receptor import Receptor
    from kitedock.site import ProteinSites
    rng = np.random.default_rng(11)
    for ident in dev_ids:
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        rec = Receptor.from_pdbqt(c["receptor"])
        ls, ps = LigandSites(lig), ProteinSites(rec, GridScorer(rec, lig, c["box"], cache_dir=evalkit.CACHE / "grids"))
        pb = PoseBuilder(lig)
        spec = ChromSpec(len(lig.rot_bonds), ls, ps)
        args = nb_args(spec, pb, ls, ps)
        out, rt = np.empty_like(lig.xyz0), np.empty((4, 3))
        for _ in range(200):
            ch = random_chromosome(spec, rng)
            rv, tr, to, xyz, n_used = decode_ref(spec, pb, ls, ps, ch)
            assert decode_nb(ch, *args, out, rt) == n_used
            if n_used == -2:
                continue
            rv_nb, tr_nb = rt_to_params(rt, pb.arrays["center"])
            assert np.abs(pb.build(rv_nb, tr_nb, to) - out).max() < 1e-9
            p, q = _pairs(spec, ls, ps, ch, pb.build(np.zeros(3), np.zeros(3), to))
            *_, sel = two_pass_kabsch(p, q, return_sel=True)
            sv = np.linalg.svd((p[sel] - p[sel].mean(0)).T @ (q[sel] - q[sel].mean(0)), compute_uv=False)
            if sv[1] > 1e-8 * max(sv[0], 1e-12):
                assert np.abs(out - xyz).max() < 1e-9
            else:
                pr, _ = _pairs(spec, ls, ps, ch, xyz)
                pn, _ = _pairs(spec, ls, ps, ch, out)
                assert np.sum((pn[sel] - q[sel]) ** 2) == pytest.approx(np.sum((pr[sel] - q[sel]) ** 2), abs=1e-9)
