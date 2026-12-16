"""Plan 4 Görev 2: ScoreConfig, parametre geçirme ve motor A özdeşliği.

Motor A referans parmak izi `tests/data/motorA_fingerprints.json`: ScoreConfig eklenmeden ÖNCE, motor A koduyla
(HEAD abb60b6) `tools/kite_fingerprint.py`'nin GA ve dock özetleriyle aynı yöntemle üretildi (tune ilk 2 kimlik).
"""
import dataclasses
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem

from kitedock import evalkit
from kitedock.ligand import Ligand

ROOT = Path(__file__).resolve().parents[1]
REF = json.loads((ROOT / "tests/data/motorA_fingerprints.json").read_text(encoding="utf-8"))


def _fingerprint(ident, score_cfg):
    """GA ve dock özetleri: tools/kite_fingerprint.py ile aynı yöntem, tam SHA256. score_cfg None ya da ScoreConfig."""
    from kitedock.dock import DockProblem, dock
    from kitedock.ga_core import GAConfig, run_ga
    small = GAConfig(**REF["ga_config"])
    case = evalkit.load_case(ident)
    pr = DockProblem.from_case(case, **({} if score_cfg is None else dict(torsion=score_cfg.torsion)))
    r = run_ga(pr.ga, np.random.SeedSequence(REF["ga_seed"]), small)
    ga = hashlib.sha256(r.chroms.tobytes() + r.grid_scores.tobytes() + r.rts.tobytes()).hexdigest()
    res = dock(case, cfg=small, score_cfg=score_cfg, **REF["dock_args"])
    hd = hashlib.sha256()
    for p in res["poses"]:
        hd.update(np.ascontiguousarray(p["xyz"]).tobytes())
        hd.update(np.array([p["exact"], p["grid"], p["run"]], dtype=np.float64).tobytes())
    return dict(ga=ga, dock=hd.hexdigest(), n_poses=len(res["poses"]), best_exact=float(res["poses"][0]["exact"]))


@pytest.mark.parametrize("variant", ["none", "motor_a"])
def test_motor_a_fingerprint(variant):
    from kitedock.scoreconfig import ScoreConfig
    assert evalkit.load_ids("tune")[:2] == REF["ids"]
    # motor_a() varsayılan cila bütçesi 5000'dir; dock polish_evals argümanıyla çelişemez, bu yüzden 300'e eşitlenir.
    cfg = None if variant == "none" else dataclasses.replace(ScoreConfig.motor_a(),
                                                              polish_evals=REF["dock_args"]["polish_evals"])
    for ident in REF["ids"]:
        assert _fingerprint(ident, cfg) == REF["cases"][ident], ident


def test_scoreconfig_defaults_are_motor_a():
    from kitedock.scoreconfig import ScoreConfig
    c = ScoreConfig.motor_a()
    assert c == ScoreConfig()
    assert (c.torsion, c.polish, c.polish_evals, c.rank_weights, c.extra_terms) == ("mmff", "grid", 5000, None, ())
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.torsion = "tripos"


def test_scoreconfig_roundtrip():
    from kitedock.scoreconfig import ScoreConfig
    full = ScoreConfig(torsion="etkdg", polish="exact", polish_evals=2000, rank_weights={"plp": 1.0, "desolv": -0.5},
                       extra_terms=("strain_mmff", "desolv"))
    for c in (ScoreConfig.motor_a(), full):
        d = c.to_dict()
        assert set(d) == {"torsion", "polish", "polish_evals", "rank_weights", "extra_terms"}
        assert ScoreConfig.from_dict(d) == c
        assert ScoreConfig.from_dict(json.loads(json.dumps(d))) == c       # JSON dosyasından geçer
        assert c.digest() == ScoreConfig.from_dict(d).digest()
    assert full.to_dict()["extra_terms"] == ["strain_mmff", "desolv"]
    # eksik alanlar motor A varsayılanıdır
    assert ScoreConfig.from_dict({}) == ScoreConfig.motor_a()
    assert ScoreConfig.from_dict({"polish": "exact"}) == dataclasses.replace(ScoreConfig.motor_a(), polish="exact")


def test_scoreconfig_digest():
    from kitedock.scoreconfig import ScoreConfig
    c = ScoreConfig.motor_a()
    expect = hashlib.sha256(json.dumps(c.to_dict(), sort_keys=True).encode()).hexdigest()[:16]
    assert c.digest() == expect and len(c.digest()) == 16
    assert dataclasses.replace(c, polish_evals=300).digest() != c.digest()
    a = ScoreConfig(rank_weights={"plp": 1.0, "hb": 2.0})
    b = ScoreConfig(rank_weights={"hb": 2.0, "plp": 1.0})                  # sözlük sırası özeti değiştirmez
    assert a.digest() == b.digest()


@pytest.mark.parametrize("bad", [
    {"torsion": "amber"}, {"polish": "fast"}, {"polish_evals": 0}, {"polish_evals": -5}, {"polish_evals": 12.5},
    {"polish_evals": True}, {"polish_evals": "5000"}, {"rank_weights": {"nope": 1.0}}, {"rank_weights": {"plp": "x"}},
    {"rank_weights": {"plp": float("nan")}}, {"rank_weights": [1.0]}, {"extra_terms": "desolv"},
    {"extra_terms": ["desolv", "desolv"]}, {"extra_terms": ["gibbs"]}, {"extra_terms": [1]},
    {"bilinmeyen_alan": 1}, {"torsion": "mmff", "polish_evalz": 5000},
])
def test_scoreconfig_rejects_unknown(bad):
    from kitedock.scoreconfig import ScoreConfig
    with pytest.raises(ValueError):
        ScoreConfig.from_dict(bad)
    with pytest.raises(ValueError):
        ScoreConfig.from_dict(["torsion"])


@pytest.mark.parametrize("bad", [
    dict(torsion="amber"), dict(polish="fast"), dict(polish_evals=0), dict(polish_evals=True),
    dict(rank_weights={"nope": 1.0}), dict(rank_weights={"plp": float("inf")}), dict(extra_terms=("gibbs",)),
    dict(extra_terms=("desolv", "desolv")), dict(extra_terms="desolv"),
])
def test_scoreconfig_constructor_validates(bad):
    from kitedock.scoreconfig import ScoreConfig
    with pytest.raises(ValueError):
        ScoreConfig(**bad)


def test_torsion_sources_agree():
    from kitedock import torsion
    from kitedock.scoreconfig import TORSION_SOURCES
    assert tuple(torsion.SOURCES) == tuple(TORSION_SOURCES) == ("mmff", "tripos", "etkdg")


def test_build_table_source_arg():
    from kitedock import torsion
    lig = Ligand.from_mol(Chem.MolFromSmiles("CCCC"))
    assert np.array_equal(torsion.build_table(lig), torsion.build_table(lig, source="mmff"))
    tri = torsion.build_table(lig, source="tripos")                         # Görev 3: uygulandı
    assert tri.shape == (len(lig.rot_bonds), 360) and np.all(np.isfinite(tri))
    etk = torsion.build_table(lig, source="etkdg")                          # Görev 3b: uygulandı
    assert etk.shape == (len(lig.rot_bonds), 360) and np.all(np.isfinite(etk))
    with pytest.raises(ValueError, match="amber"):
        torsion.build_table(lig, source="amber")
    rigid = Ligand.from_mol(Chem.MolFromSmiles("c1ccccc1"))                 # dönebilen bağ yok: boş tablo
    assert torsion.build_table(rigid, source="etkdg").shape == (0, 360)


@pytest.fixture(scope="module")
def objs(tune_ids):
    from kitedock.receptor import Receptor
    c = evalkit.load_case(tune_ids[0])
    return dict(case=c, lig=Ligand.from_files(str(c["query_sdf"]), str(c["query_pdbqt"])),
                rec=Receptor.from_pdbqt(c["receptor"]))


def test_scorers_take_torsion(objs, tmp_path):
    from kitedock.fastscore import GridScorer
    from kitedock.reference import ReferenceScorer
    lig, rec, box = objs["lig"], objs["rec"], objs["case"]["box"]
    a, b = ReferenceScorer(rec, lig, box), ReferenceScorer(rec, lig, box, torsion="mmff")
    assert np.array_equal(a.tors_table, b.tors_table)
    from kitedock import torsion
    t = ReferenceScorer(rec, lig, box, torsion="tripos")                    # Görev 3: uygulandı
    assert t.torsion_source == "tripos"
    assert np.array_equal(t.tors_table, torsion.build_table(lig, source="tripos"))
    e = ReferenceScorer(rec, lig, box, torsion="etkdg")                     # Görev 3b: uygulandı
    assert e.torsion_source == "etkdg"
    assert np.array_equal(e.tors_table, torsion.build_table(lig, source="etkdg"))
    g = GridScorer(rec, lig, box, cache_dir=tmp_path, torsion="etkdg")
    assert g.ref.torsion_source == "etkdg" and np.array_equal(g.ref.tors_table, e.tors_table)
    with pytest.raises(ValueError):
        ReferenceScorer(rec, lig, box, torsion="amber")


def test_grid_cache_key_ignores_torsion(objs, tmp_path, monkeypatch):
    """Karar: torsiyon terimi ligand içidir ve ızgarada değildir (ızgara yalnız protein ve PLP parametrelerinden
    kurulur); bu yüzden önbellek anahtarı torsiyon kaynağını içermez ve motor A önbellek dosyaları geçerli kalır."""
    from kitedock import torsion
    from kitedock.fastscore import GridScorer
    lig, rec, box = objs["lig"], objs["rec"], objs["case"]["box"]
    assert "torsion" not in inspect.signature(GridScorer._load_or_build).parameters
    g1 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    g2 = GridScorer(rec, lig, box, cache_dir=tmp_path, torsion="mmff")
    assert not g1.from_cache and g2.from_cache
    assert len(list(tmp_path.glob("*.npz"))) == 1
    # Tablo içeriği değişse de (başka bir torsiyon kaynağının yapacağı gibi) anahtar ve ızgara aynı kalır.
    orig = torsion.build_table
    monkeypatch.setattr(torsion, "build_table", lambda l, source="mmff": orig(l, source) + 1.0)
    g3 = GridScorer(rec, lig, box, cache_dir=tmp_path)
    assert g3.from_cache and len(list(tmp_path.glob("*.npz"))) == 1
    assert np.array_equal(g3.grids, g1.grids) and not np.array_equal(g3.ref.tors_table, g1.ref.tors_table)


def test_dock_polish_evals_conflict(objs):
    from kitedock.dock import dock
    from kitedock.scoreconfig import ScoreConfig
    with pytest.raises(ValueError, match="polish_evals"):
        dock(objs["case"], seed=1, n_runs=1, polish_evals=300, workers=1, score_cfg=ScoreConfig.motor_a())


@pytest.mark.parametrize("change,task", [
    (dict(extra_terms=("desolv",)), "Görev 9"), (dict(rank_weights={"plp": 1.0}), "Görev 9"),
])
def test_dock_refuses_unimplemented_values(objs, change, task):
    """Sessiz no-op yok: motor A dışı değer, onu uygulayacak görevin adıyla NotImplementedError verir."""
    from kitedock.dock import dock
    from kitedock.scoreconfig import ScoreConfig
    cfg = dataclasses.replace(ScoreConfig.motor_a(), polish_evals=300, **change)
    with pytest.raises(NotImplementedError, match=task):
        dock(objs["case"], seed=1, n_runs=1, polish_evals=300, workers=1, score_cfg=cfg)


def _run_tool(monkeypatch, tmp_path, tid, name, extra):
    import kite_dock
    import kitedock.dock as D
    calls = []

    def fake_dock(case, seed, n_runs, **kw):
        calls.append(kw)
        return dict(case=case["id"], seed=seed, poses=[], errors=[], timing=dict(wall_s=0.0), n_hit_budget=0,
                    n_candidates=0)

    monkeypatch.setattr(D, "dock", fake_dock)
    monkeypatch.setattr(kite_dock, "ROOT", tmp_path)
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    out = f"artifacts/20261005T000000Z_{name}/{tid}"
    kite_dock.main(["--case", tid, "--seed", "1", "--out", out, "--polish-evals", "300", "--runs", "1", *extra])
    return json.loads((tmp_path / out / "run.json").read_text(encoding="utf-8")), calls


def test_kite_dock_score_config_flag(monkeypatch, tmp_path, tune_ids):
    from kitedock.scoreconfig import ScoreConfig
    tid = tune_ids[0]
    plain, calls = _run_tool(monkeypatch, tmp_path, tid, "plain", [])
    assert calls[0]["score_cfg"] is None and "score_config" not in plain and "score_config_digest" not in plain
    cfg = dataclasses.replace(ScoreConfig.motor_a(), polish_evals=300)
    f = tmp_path / "cfg.json"
    f.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    run, calls = _run_tool(monkeypatch, tmp_path, tid, "flag", ["--score-config", str(f)])
    assert calls[0]["score_cfg"] == cfg
    assert run["score_config"] == cfg.to_dict() and run["score_config_digest"] == cfg.digest()
    assert set(run) - {"score_config", "score_config_digest"} == set(plain)   # bayrak dışında anahtar kümesi aynı
    f.write_text(json.dumps({"torsion": "amber"}), encoding="utf-8")
    with pytest.raises(ValueError):
        _run_tool(monkeypatch, tmp_path, tid, "bad", ["--score-config", str(f)])
