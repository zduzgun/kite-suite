"""Plan 6 Görev 6: kite-judge dock (Kapı T akışı, H2/H1 kolu, sıralı SDF, öznitelik tablosu)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from kite_judge import cli, dock_pipeline as DP
from kite_judge.errors import PackageError
from kitedock import evalkit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "package/tools"))
import prepared_from_pb1 as PFP  # noqa: E402

from conftest import package_runtime, pkg_rt_json  # noqa: E402

need_rt = pytest.mark.skipif(package_runtime() is None, reason="kite-judge çalışma zamanı (ortamlar ve blob deposu) yok")
need_cases = pytest.mark.skipif(not evalkit.CASES.exists(), reason="data/prepared_pb1 yok (yerel veri bağlanmamış)")
FEAT_TUNE = Path.home() / "kite_wsl/judge/20261007T121558Z_judge_feat_tune/features.jsonl"
K3 = ROOT / "artifacts/20261004T202817Z_k3"
SEED = 20260926


def test_rank_stable_ties():
    assert DP.rank(np.array([0.1, 0.3, 0.3, 0.2])).tolist() == [1, 2, 3, 0]


def test_arm_orders_by_selected_scores():
    h2, h1 = np.array([0.9, 0.1, 0.5]), np.array([0.2, 0.8, 0.5])
    assert DP.arm_order("h2", h2, h1).tolist() == [0, 2, 1]
    assert DP.arm_order("h1", h2, h1).tolist() == [1, 2, 0]


def _mol(smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=1)
    return m


def test_ranked_sdf_properties(tmp_path):
    from rdkit import Chem
    recs = [dict(rank=1, src="vina", engine_rank=2, h2=0.75, h1_prob=0.6, chemplp=-80.5, vina=-7.1, rmsd_ref=None, note=None),
            dict(rank=2, src="kite", engine_rank=1, h2=0.25, h1_prob=0.4, chemplp=float("nan"), vina=-6.0, rmsd_ref=1.25, note="heavy_atoms_only")]
    DP.write_ranked_sdf(tmp_path / "r.sdf", [_mol("CCO"), _mol("CCN")], recs)
    ms = list(Chem.SDMolSupplier(str(tmp_path / "r.sdf"), removeHs=False))
    assert [m.GetProp("KITE_JUDGE_RANK") for m in ms] == ["1", "2"]
    assert ms[0].GetProp("KITE_JUDGE_SOURCE") == "vina" and ms[0].GetProp("KITE_JUDGE_ENGINE_RANK") == "2"
    assert float(ms[0].GetProp("KITE_JUDGE_H2")) == 0.75 and float(ms[0].GetProp("KITE_JUDGE_H1_PROB")) == 0.6
    assert float(ms[0].GetProp("KITE_JUDGE_CHEMPLP")) == -80.5 and float(ms[0].GetProp("KITE_JUDGE_VINA")) == -7.1
    assert not ms[0].HasProp("KITE_JUDGE_RMSD_REF") and float(ms[1].GetProp("KITE_JUDGE_RMSD_REF")) == 1.25
    assert ms[1].GetProp("KITE_JUDGE_NOTE") == "heavy_atoms_only" and ms[1].GetProp("KITE_JUDGE_CHEMPLP") == "nan"


def test_features_tsv(tmp_path):
    import kite_judge_feat as F
    poses = [dict(src="kite", rank=1, features=[float(i) for i in range(len(F.FEATURE_NAMES))], errors=["vina_local"])]
    DP.write_features_tsv(tmp_path / "f.tsv", poses, np.array([0.5]), np.array([0.25]))
    lines = (tmp_path / "f.tsv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == ["pool_index", "src", "engine_rank", "h2_score", "h1_prob", *F.FEATURE_NAMES, "errors"]
    assert lines[1].split("\t")[:5] == ["0", "kite", "1", "0.5", "0.25"] and lines[1].endswith("vina_local")


def test_load_prepared_not_prepared_raises(tmp_path):
    (tmp_path / "prep.json").write_text(json.dumps(dict(status="failed")), encoding="utf-8")
    with pytest.raises(PackageError) as e:
        DP.load_prepared(tmp_path)
    assert e.value.code == "E_NOT_PREPARED"


def test_load_prepared_reference_placeholder(tmp_path):
    for n in ("receptor.pdbqt", "query.sdf", "query.pdbqt"):
        (tmp_path / n).write_text("x", encoding="utf-8")
    (tmp_path / "prep.json").write_text(json.dumps(dict(status="prepared_0.2.1")), encoding="utf-8")
    (tmp_path / "box.json").write_text(json.dumps(dict(center_A=[1, 2, 3], size_A=[20, 20, 20])), encoding="utf-8")
    case = DP.load_prepared(tmp_path)
    assert case["has_reference"] is False and case["reference"] == tmp_path / "query.sdf" and case["id"] == "query"
    (tmp_path / "reference_ligand.sdf").write_text("x", encoding="utf-8")
    case = DP.load_prepared(tmp_path)
    assert case["has_reference"] is True and case["box"]["center_A"] == [1.0, 2.0, 3.0]


@need_cases
def test_prepared_from_pb1_refuses_test_id(tmp_path):
    with pytest.raises(PackageError) as e:
        PFP.convert(evalkit.load_ids("test")[0], tmp_path / "p")
    assert e.value.code == "E_LOCKED"


@need_cases
def test_prepared_from_pb1_refuses_val_id(tmp_path):
    with pytest.raises(PackageError) as e:
        PFP.convert(evalkit.load_ids("val")[0], tmp_path / "p")
    assert e.value.code == "E_LOCKED"


def _rt(tmp_path):
    return pkg_rt_json(tmp_path)


@need_rt
def test_dock_not_prepared_exit3(tmp_path):
    (tmp_path / "p").mkdir()
    (tmp_path / "p/prep.json").write_text(json.dumps(dict(status="failed")), encoding="utf-8")
    assert cli.main(["dock", "--prepared", str(tmp_path / "p"), "--out", str(tmp_path / "o"), "--runtime", str(_rt(tmp_path))]) == 3
    assert json.loads((tmp_path / "o/run.json").read_text(encoding="utf-8"))["exit_code"] == 3


def _tune0():
    return sorted(evalkit.load_ids("tune"))[0]


LOCAL_REPO = K3.exists() and Path(__import__("kite_k0").VINA).exists()
need_local = pytest.mark.skipif(not LOCAL_REPO, reason="depo içi K3 dondurması ya da Vina yok (imaj)")


@pytest.mark.slow
@need_local
@need_cases
def test_threads_identical(tmp_path):
    import kite_judge_pool as P
    case = evalkit.load_case(_tune0())
    mcfg = P.motor_a_config()
    t1, _ = DP.kite_run(case, tmp_path / "a", SEED, mcfg, tmp_path / "cache", threads=1)
    t4, run4 = DP.kite_run(case, tmp_path / "b", SEED, mcfg, tmp_path / "cache", threads=4)
    assert t1 == t4 and run4["workers"] == 4


@pytest.mark.slow
@need_rt
@need_local
@pytest.mark.skipif(not FEAT_TUNE.exists(), reason="tune öznitelik çalışması yok (yalnız WSL)")
def test_dock_reproduces_tune_row(tmp_path):
    import kite_dev as KD
    ident = _tune0()
    PFP.convert(ident, tmp_path / "p")
    out = tmp_path / "o"
    # 2.0.0'da varsayılan motor rust; dondurulmuş K3 tune satırının bayt düzeyinde yeniden üretimi Numba motorunun özelliğidir.
    rc = cli.main(["dock", "--prepared", str(tmp_path / "p"), "--out", str(out), "--seed", str(SEED), "--threads", "8", "--engine", "numba",
                   "--runtime", str(_rt(tmp_path))])
    assert rc == 0
    run_dir = out / "_ws/run"
    assert (run_dir / "kite/poses.pdbqt").read_text(encoding="utf-8") == (K3 / "runs" / ident / f"s{SEED}/poses.pdbqt").read_text(encoding="utf-8")
    assert (run_dir / "vina/poses.pdbqt").read_text(encoding="utf-8") == KD._vina_texts([ident], [SEED])[(ident, SEED)]
    ref = next(json.loads(l) for l in FEAT_TUNE.read_text(encoding="utf-8").splitlines() if f'"{ident}"' in l and json.loads(l)["seed"] == SEED)
    got = json.loads((out / "dock_result.json").read_text(encoding="utf-8"))["poses"]
    assert [(p["src"], p["rank"]) for p in got] == [(p["src"], p["rank"]) for p in ref["poses"]]
    worst = 0.0
    for a, b in zip(got, ref["poses"]):
        for x, y in zip(a["features"], b["features"]):
            if not (math.isnan(x) and math.isnan(y)):
                worst = max(worst, abs(x - y))
    assert worst <= 1e-6, worst
    assert (out / "ranked_poses.sdf").exists() and (out / "top1.sdf").exists() and (out / "features.tsv").exists()
    res = json.loads((out / "dock_result.json").read_text(encoding="utf-8"))
    assert res["engine"] == "numba" and res["vina_backend"] == "binary" and res["threads"] == 8 and res["n_cache_miss"] == 0
    import kite_judge
    assert res["package_version"] == kite_judge.__version__


@pytest.mark.slow
@need_local
@need_cases
def test_dock_vina_failure_degraded(tmp_path, monkeypatch):
    import kite_judge_pool as P

    def boom(*a, **k):
        raise RuntimeError("vina çıkış 1: sahte hata")
    from kite_judge import fast
    monkeypatch.setattr(fast, "vina_dock", boom)
    PFP.convert(_tune0(), tmp_path / "p")
    rc = DP.run_dock(tmp_path / "p", tmp_path / "o", seed=SEED, threads=8, arm="h2", work=tmp_path / "w", cache_dir=tmp_path / "cache")
    assert rc == 3
    res = json.loads((tmp_path / "o/dock_result.json").read_text(encoding="utf-8"))
    assert res["degraded"] == "vina_failed" and res["n_vina"] == 0 and res["n_kite"] == 9
    assert any("sahte hata" in e for e in res["errors"])
    assert (tmp_path / "o/ranked_poses.sdf").exists()
