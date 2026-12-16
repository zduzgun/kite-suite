"""Plan 5 Görev 5: poz öznitelikleri (kite_judge_feat)."""
import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import kite_judge_feat as F
from kitedock import evalkit
from kitedock.errors import KiteError


def test_feature_names_fixed():
    assert len(F.FEATURE_NAMES) == 34 and len(set(F.FEATURE_NAMES)) == 34
    assert F.FEATURE_NAMES[:2] == ("chemplp_total", "chemplp_plp") and F.FEATURE_NAMES[-1] == "lig_rings"
    assert F.FEATURE_NAMES.index("src_vina") == 29 and "vina_local_shift" in F.FEATURE_NAMES and "vina_tors" in F.FEATURE_NAMES


def test_tune_case_job_refuses_locked():
    with pytest.raises(KiteError) as e:
        F.tune_case_job(evalkit.load_ids("test")[0], [], "/nonexistent")
    assert e.value.code == "E_LOCKED"


def test_case_job_refuses_locked():
    with pytest.raises(KiteError) as e:
        F.case_job(evalkit.load_ids("test")[0], "/nonexistent", {})
    assert e.value.code == "E_LOCKED"


VINA_OUT = ("Estimated Free Energy of Binding   : -8.487 (kcal/mol) [=(1)+(2)+(3)-(4)]\n(1) Final Intermolecular Energy    : -12.456 (kcal/mol)\n"
            "    Ligand - Receptor              : -12.456 (kcal/mol)\n(2) Final Total Internal Energy    : -1.390 (kcal/mol)\n"
            "(3) Torsional Free Energy          : 3.969 (kcal/mol)\n(4) Unbound System's Energy        : -1.390 (kcal/mol)\n")


def test_parse_vina_terms_127_format():
    t = F.parse_vina_terms(VINA_OUT)
    assert t["vina_inter"] == -12.456 and t["vina_intra"] == -1.39 and t["vina_tors"] == 3.969 and t["vina_efe"] == -8.487
    assert t["vina_total"] == pytest.approx(-13.846)
    with pytest.raises(ValueError):
        F.parse_vina_terms("Estimated Free Energy of Binding   : -7.1\n")


def _poses(xyz_list, srcs, scores):
    return [dict(src=s, rank=i + 1, score=sc, xyz=x) for i, (x, s, sc) in enumerate(zip(xyz_list, srcs, scores))]


def test_feat_single_pose_z_zero():
    pc = F.pool_context(_poses([[[0, 0, 0], [1, 0, 0]]], ["vina"], [-7.0]))
    assert pc[0]["own_z"] == 0.0 and math.isnan(pc[0]["rmsd_other_nearest"]) and pc[0]["neighbors_2A"] == 0.0 and pc[0]["src_vina"] == 1.0


def test_pool_context_neighbors():
    a = [[0, 0, 0], [1, 0, 0]]; b = [[0.5, 0, 0], [1.5, 0, 0]]; c = [[6, 0, 0], [7, 0, 0]]
    pc = F.pool_context(_poses([a, b, c], ["kite", "kite", "vina"], [-50.0, -40.0, -7.0]))
    assert [p["neighbors_2A"] for p in pc] == [1.0, 1.0, 0.0]
    assert [p["own_rank"] for p in pc] == [1.0, 2.0, 3.0] and [p["src_vina"] for p in pc] == [0.0, 0.0, 1.0]
    assert pc[0]["own_z"] == pytest.approx(-1.0) and pc[1]["own_z"] == pytest.approx(1.0) and pc[2]["own_z"] == 0.0
    assert pc[0]["rmsd_other_nearest"] == pytest.approx(6.0) and pc[2]["rmsd_other_nearest"] == pytest.approx(5.5)


def test_contacts_out_of_box():
    rec = cKDTree(np.array([[0, 0, 0], [3, 0, 0], [10, 10, 10]], dtype=float))
    box = dict(center_A=[0, 0, 0], size_A=[10, 10, 10])
    n, per, out = F.contacts(rec, [[0, 0, 0], [2, 0, 0], [20, 0, 0], [0, 6, 0]], box)
    assert n == 4 and per == 1.0 and out == 2


class _Exact:
    def terms(self, xyz):
        return {k: 1.0 for k in F.TERM_KEYS}

    def score(self, xyz):
        return -42.0


class _CS:
    def __init__(self):
        self.case = dict(box=dict(center_A=[0, 0, 0], size_A=[20, 20, 20]), receptor="r", query_pdbqt="q")
        self.ctx = type("Ctx", (), dict(heavy_pos=[0, 1]))()
        self.lig = None
        self.exact = _Exact()
        self.ectx = None
        self.rec_tree = cKDTree(np.array([[0, 0, 0]], dtype=float))
        self.ligdesc = dict(lig_heavy=2.0, lig_rotb=0.0, lig_charge=0.0, lig_rings=0.0)


BLK = ["MODEL 1", "REMARK x", "ATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C ",
       "ATOM      2  O   LIG A   1       1.000   0.000   0.000  1.00  0.00     0.000 OA", "ENDMDL"]


def test_pose_features_term_error_nan(tmp_path, monkeypatch):
    import kite_lib
    from kitedock import extra_terms
    monkeypatch.setattr(kite_lib, "model_params", lambda lig, ctx, blk: (None, None, None, np.zeros((2, 3)), 0.0, 0.0))
    def boom(names, ectx, xyz):
        raise RuntimeError("x")
    monkeypatch.setattr(extra_terms, "compute", boom)
    outs = {"score_only": "(1) Final Intermolecular Energy    : -8.0\n(2) Final Total Internal Energy    : -0.5\n(3) Torsional Free Energy          : 1.5\nEstimated Free Energy of Binding   : -7.0\n",
            "local_only": "(1) Final Intermolecular Energy    : -9.0\n(2) Final Total Internal Energy    : -0.5\nEstimated Free Energy of Binding   : -8.0\n"}
    def fake_vina(case, ligand, mode, out=None):
        if mode == "local_only":
            from pathlib import Path
            Path(out).write_text("MODEL 1\nATOM      1  C   LIG A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
                                 "ATOM      2  O   LIG A   1       1.000   1.000   0.000  1.00  0.00     0.000 OA\nENDMDL\n", encoding="utf-8")
        return outs[mode]
    monkeypatch.setattr(F, "vina_raw", fake_vina)
    f, errors = F.pose_features(_CS(), BLK, tmp_path, "t")
    assert errors == ["strain_mmff", "desolv"] and math.isnan(f["strain_mmff"]) and math.isnan(f["desolv"])
    assert f["chemplp_total"] == -42.0 and f["chemplp_plp"] == 1.0
    assert f["vina_total"] == -8.5 and f["vina_local_total"] == -9.5 and f["vina_local_drop"] == pytest.approx(1.0)
    assert f["vina_local_shift"] == pytest.approx(math.sqrt(0.5)) and f["vina_tors"] == 1.5 and f["vina_efe"] == -7.0
    assert f["contacts_total"] == 2.0 and f["contacts_per_atom"] == 1.0 and f["out_of_box"] == 0.0
    assert f["lig_heavy"] == 2.0


def test_features_length_matches_names(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "pose_features", lambda cs, blk, work, stem: ({k: 1.0 for k in F.FEATURE_NAMES}, []))
    entries = [dict(src="kite", rank=1, rmsd=1.0, score=-1.0, blk=BLK, xyz=[[0, 0, 0], [1, 0, 0]])]
    poses = F._row_features(_CS(), entries, tmp_path, "x")
    assert len(poses[0]["features"]) == 34 and poses[0]["features"][F.FEATURE_NAMES.index("own_rank")] == 1.0


def test_freeze_rehomes_cases_dir_from_pool_freeze(tmp_path, monkeypatch):
    """Havuz dondurması başka evde yapılmışsa cases_dir bu makinenin evine taşınır (TRUBA hatası 08.10.2026)."""
    import json
    import kite_judge_common as C
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path / "judge")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "artifacts").mkdir()
    pool = tmp_path / "artifacts" / "20261007T000000Z_judge_pool_x"
    pool.mkdir()
    (pool / "protocol_freeze.json").write_text(json.dumps(dict(home="/home/other", cases_dir="/home/other/kite_wsl/judge/prep/cases")), encoding="utf-8")
    jd = C.judge_dir(pool)
    (jd / "pools.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(F, "_identity", lambda: dict(tool_sha256="x"))
    monkeypatch.setattr(C, "new_study", lambda name: (tmp_path / "artifacts" / f"20261008T000000Z_judge_{name}").mkdir() or tmp_path / "artifacts" / f"20261008T000000Z_judge_{name}")
    study = F.freeze("feat_x", pool, False)
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    from pathlib import Path
    assert fz["cases_dir"] == str(Path.home() / "kite_wsl/judge/prep/cases")
