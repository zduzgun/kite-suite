"""Plan 2 Görev 5: docking boru hattı ve çıktı (sapma 8: aday seçimi, ızgarada cila, kesin skor, simetri duyarlı
kümeleme, en çok 9 poz)."""
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.ligand import Ligand

SMALL = dict(n_runs=3, polish_evals=300)   # 3 koşu 2 işçide: bir işçi art arda iki koşu yürütür


def small_cfg():
    from kitedock.ga_core import GAConfig
    return GAConfig(pop=20, n_ops=3000)


@pytest.fixture(scope="session")
def case(tune_ids):
    """Bu dosyadaki testlerin hepsi docking ya da DockProblem kurar; val kilitli olduğundan tune vakası."""
    return evalkit.load_case(tune_ids[0])


@pytest.fixture(scope="module")
def docked(case, tmp_path_factory):
    from kitedock.dock import dock, write_outputs
    lig = Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"]))
    tmpl = case["query_pdbqt"].read_text(encoding="utf-8")
    out = {}
    for w in (1, 2):
        res = dock(case, seed=7, workers=w, cfg=small_cfg(), **SMALL)
        d = tmp_path_factory.mktemp(f"dock_w{w}")
        write_outputs(res, lig, tmpl, d)
        out[w] = (res, d)
    return out


def test_dock_deterministic_and_worker_independent(docked):
    (r1, d1), (r2, d2) = docked[1], docked[2]
    assert not r1["errors"] and 1 <= len(r1["poses"]) <= 9
    assert (d1 / "poses.pdbqt").read_bytes() == (d2 / "poses.pdbqt").read_bytes()
    assert r1["n_evals"] == r2["n_evals"] and 0 < r1["n_candidates"] <= 3 * small_cfg().n_keep
    assert [p["exact"] for p in r1["poses"]] == [p["exact"] for p in r2["poses"]]


def test_ranking_by_exact_score(docked):
    poses = docked[1][0]["poses"]
    ex = [p["exact"] for p in poses]
    assert ex == sorted(ex) and [p["rank"] for p in poses] == list(range(1, len(poses) + 1))
    assert all(np.isfinite(p["grid"]) and np.isfinite(p["exact"]) for p in poses)
    assert {p["run"] for p in poses} <= {0, 1, 2}


def test_symmetric_clustering_1A():
    from kitedock.dock import cluster_poses, symmetry_maps
    lig = Ligand.from_mol(Chem.MolFromSmiles("Cc1ccc(C)cc1"))
    maps = symmetry_maps(lig)
    assert len(maps) >= 2 and np.array_equal(maps[0], np.arange(len(lig.heavy)))
    x = lig.xyz0[lig.heavy]
    m = next(mm for mm in maps[1:] if np.sqrt(np.mean(np.sum((x - x[mm]) ** 2, axis=1))) > 1.0)
    b = np.empty_like(x)
    b[m] = x                                                   # b[m[q]] = x[q]: eşdeğer poz, düz RMSD büyük

    def full(h):
        f = lig.xyz0.copy()
        f[lig.heavy] = h
        return f

    cands = [dict(xyz=full(x), exact=-2.0, run=0), dict(xyz=full(b), exact=-1.0, run=1),
             dict(xyz=full(x + [2.0, 0, 0]), exact=-0.5, run=0)]
    sel = cluster_poses(cands, lig.heavy, maps)
    assert [c["exact"] for c in sel] == [-2.0, -0.5] and [c["rank"] for c in sel] == [1, 2]
    many = [dict(xyz=full(x + [2.0 * i, 0, 0]), exact=float(i), run=0) for i in range(12)]
    assert len(cluster_poses(many, lig.heavy, maps)) == 9


def test_outputs_readable_by_evalkit(case, docked):
    res, d = docked[1]
    poses = evalkit.poses_rmsd((d / "poses.pdbqt").read_text(encoding="utf-8"), evalkit.Context(case))
    assert len(poses) == len(res["poses"]) and all(np.isfinite(p["rmsd_A"]) for p in poses)
    with (d / "poses.sdf").open("rb") as f:
        mols = [m for m in Chem.ForwardSDMolSupplier(f, removeHs=False)]
    assert len(mols) == len(res["poses"]) and all(m is not None for m in mols)
    assert float(mols[0].GetProp("KITE_EXACT")) == pytest.approx(res["poses"][0]["exact"], abs=1e-4)
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert run["case"] == case["id"] and run["seed"] == 7 and len(run["poses"]) == len(res["poses"])
    import kitedock
    assert run["source_digest"] == kitedock.SOURCE_DIGEST and run["symmetry_fallback"] is False
    from kitedock.dock import write_outputs
    with pytest.raises(FileExistsError):                       # yeni koşu yeni klasöre
        write_outputs(res, Ligand.from_files(str(case["query_sdf"]), str(case["query_pdbqt"])),
                      case["query_pdbqt"].read_text(encoding="utf-8"), d)
    assert all("rmsd" not in k.lower() for p in run["poses"] for k in p)     # docking RMSD hesaplamaz


def test_out_of_box_candidate_scored_finite(case):
    from kitedock.dock import DockProblem, finish_candidate
    pr = DockProblem.from_case(case)
    lo, hi = pr.ga.scorer.ref.lo, pr.ga.scorer.ref.hi
    trans = np.array([hi[0] - lo[0] + 20.0, 0.0, 0.0]) + (hi + lo) / 2 - pr.lig.center
    c = finish_candidate(pr, np.zeros(3), trans, np.zeros(pr.ga.spec.n_tors), 200)
    assert np.isfinite(c["exact"]) and np.isfinite(c["grid"]) and c["polish_evals"] <= 200


def test_refuses_test_ids():
    from kitedock.dock import DockProblem, dock
    tid = evalkit.load_ids("test")[0]
    with pytest.raises(ValueError, match="test"):
        DockProblem.from_case({"id": tid})
    with pytest.raises(ValueError, match="test"):
        dock({"id": tid}, seed=1, n_runs=1, polish_evals=10, workers=1, cfg=small_cfg())
    import kite_dock
    with pytest.raises(ValueError, match="dev"):
        kite_dock.main(["--case", tid, "--seed", "1", "--out", "artifacts/x"])


def test_grid_cache_parallel_build(case, tmp_path):
    from kitedock.dock import warm_grid
    with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as ex:
        flags = list(ex.map(warm_grid, [case, case], [tmp_path, tmp_path]))
    assert flags == [False, False] or sorted(flags) == [False, True]
    files = sorted(tmp_path.iterdir())
    assert len(files) == 1 and files[0].name.endswith(".npz") and ".tmp" not in files[0].name
    assert warm_grid(case, tmp_path) is True
    files[0].write_bytes(b"bozuk")                            # bozuk önbellek yeniden kurulur
    with pytest.warns(UserWarning, match="Bozuk"):
        assert warm_grid(case, tmp_path) is False
    assert warm_grid(case, tmp_path) is True


def test_polish_starts_at_ga_pose(case):
    """Cila bütçesi 1 iken yalnız başlangıç noktası skorlanır: GA'nın skorladığı poz ile aday başlangıcı aynı."""
    from kitedock.chromosome import byte_to_delta, rt_to_params
    from kitedock.dock import DockProblem, finish_candidate
    from kitedock.ga_core import run_ga
    pr = DockProblem.from_case(case)
    r = run_ga(pr.ga, np.random.SeedSequence(11), small_cfg())
    center = pr.ga.builder.arrays["center"]
    for i in np.argsort(r.grid_scores)[:3]:
        rv, tr = rt_to_params(r.rts[i], center)
        c = finish_candidate(pr, rv, tr, byte_to_delta(r.chroms[i, :pr.ga.spec.n_tors]), 1)
        assert c["polish_evals"] == 1 and c["grid"] == pytest.approx(r.grid_scores[i], abs=1e-9)
        assert np.abs(c["xyz"] - r.xyz[i]).max() < 1e-9


def test_symmetry_fallback(case, monkeypatch):
    from kitedock import dock as D
    from kitedock.errors import KiteError
    monkeypatch.setattr(D, "MAX_SYM", 1)
    lig = Ligand.from_mol(Chem.MolFromSmiles("Cc1ccc(C)cc1"))
    with pytest.raises(KiteError) as e:
        D.symmetry_maps(lig)
    assert e.value.code == "E_SYMMETRY"
    res = D.dock(case, seed=3, n_runs=1, polish_evals=50, workers=1, cfg=small_cfg())
    assert res["symmetry_fallback"] is True and res["poses"] and not res["errors"]


@pytest.mark.slow
def test_symmetry_maps_all_dev():
    """Tüm dev sorgu ligandlarında otomorfizmler kurulur (RemoveAllHs ağır atom sırası lig.heavy ile aynı)."""
    from kitedock.dock import symmetry_maps
    n_fallback = 0
    for ident in evalkit.load_ids("dev"):
        c = evalkit.load_case(ident)
        lig = Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"]))
        try:
            m = symmetry_maps(lig)
        except ValueError as e:
            assert getattr(e, "code", None) == "E_SYMMETRY", f"{ident}: {e}"
            n_fallback += 1
            continue
        assert m.shape[1] == len(lig.heavy) and np.array_equal(m[0], np.arange(len(lig.heavy)))
    assert n_fallback == 0


def test_cli_output_rules(tmp_path):
    import kite_dock
    for bad in ("artifacts", "artifacts/sonuc", str(tmp_path / "x")):
        with pytest.raises(ValueError, match="artifacts"):
            kite_dock.check_out(bad)
    with pytest.raises(ValueError, match="boş değil"):
        kite_dock.check_out("artifacts/20261004T064922Z_k0")
    ok = kite_dock.check_out("artifacts/20991231T000000Z_deneme/5SIS_JSM")
    assert ok.parts[-2:] == ("20991231T000000Z_deneme", "5SIS_JSM") and not ok.exists()
