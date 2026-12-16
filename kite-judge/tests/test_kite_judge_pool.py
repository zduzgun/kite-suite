"""Plan 5 Görev 4: eğitim havuzu ve etiket (kite_judge_pool)."""
import json

import numpy as np
import pytest

import kite_judge_common as C
import kite_judge_pool as P
from kitedock import evalkit
from kitedock.errors import KiteError


def test_case_job_refuses_locked():
    with pytest.raises(KiteError) as e:
        P.case_job(evalkit.load_ids("test")[0], "/nonexistent")
    assert e.value.code == "E_LOCKED"


def test_kite_config_from_k3_freeze():
    from kitedock.ga_core import GAConfig
    m = P.motor_a_config()
    assert m["n_runs"] == 10 and m["polish_evals"] == 5000
    cfg = GAConfig(**m["cfg"])
    assert (cfg.n_islands, cfg.pop, cfg.n_ops, cfg.n_keep, cfg.niche_rmsd) == (5, 100, 100000, 10, 1.0)
    assert (cfg.p_cross, cfg.p_mut, cfg.p_migr, cfg.sel_pressure) == (0.475, 0.475, 0.05, 1.1)


def test_vina_command_args(tune_ids):
    case = evalkit.load_case(tune_ids[0])
    cmd = P.vina_command(case, 20260926, "/tmp/x/poses.pdbqt")
    assert cmd[0] == str(P.kite_k0.VINA)
    for flag, val in (("--exhaustiveness", "8"), ("--num_modes", "20"), ("--energy_range", "5"), ("--cpu", "1"), ("--seed", "20260926")):
        assert cmd[cmd.index(flag) + 1] == val
    assert cmd[cmd.index("--center_x") + 1] == repr(case["box"]["center_A"][0]) and cmd[-1] == "/tmp/x/poses.pdbqt"


class _Ctx:
    heavy_pos = [0, 1]


def _models(n, prefix="REMARK VINA RESULT:    -7.1      0.000      0.000\nREMARK INTER + INTRA:    -7.1"):
    out = []
    for k in range(n):
        out.append(f"MODEL {k + 1}\n{prefix}\nATOM      1  C   LIG A   1       {k:.3f}   0.000   0.000  1.00  0.00     0.000 C \n"
                   f"ATOM      2  O   LIG A   1       {k:.3f}   1.000   0.000  1.00  0.00     0.000 OA\nENDMDL\n")
    return "".join(out)


def _patch(monkeypatch, rms_by_src):
    calls = iter(rms_by_src)
    monkeypatch.setattr(P.evalkit, "poses_rmsd", lambda text, ctx: [dict(rmsd_A=r) for r in next(calls)])


def test_pool_row_labels(monkeypatch):
    _patch(monkeypatch, [[1.2, 3.0], [0.8, 2.5, 4.0]])
    row = P.pool_row("1abc", _Ctx(), _models(2, "REMARK KITE RESULT: -50.0 -49.0 run 1"), _models(3), kite_scores=[-50.0, -49.0])
    assert row["has_positive"] and row["n_kite"] == 2 and row["n_vina"] == 3 and row["seed"] == 20260926
    assert [p["src"] for p in row["poses"]] == ["kite", "kite", "vina", "vina", "vina"]
    assert [p["rmsd"] for p in row["poses"]] == [1.2, 3.0, 0.8, 2.5, 4.0] and [p["rank"] for p in row["poses"]] == [1, 2, 1, 2, 3]
    assert row["poses"][0]["score"] == -50.0 and row["poses"][2]["score"] == -7.1
    assert row["poses"][1]["xyz"] == [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]


def test_pool_short_vina_recorded(monkeypatch):
    _patch(monkeypatch, [[3.0], [2.1, 2.2, 2.3]])
    row = P.pool_row("1abc", _Ctx(), _models(1, "REMARK KITE RESULT: -50.0 -49.0 run 1"), _models(3), kite_scores=[-50.0])
    assert row["n_vina"] == 3 and row["n_kite"] == 1 and not row["has_positive"]


def test_pool_truncates_to_9_and_5(monkeypatch):
    _patch(monkeypatch, [[5.0] * 12, [5.0] * 20])
    row = P.pool_row("1abc", _Ctx(), _models(12, "REMARK KITE RESULT: -1.0 -1.0 run 1"), _models(20), kite_scores=[-1.0] * 12)
    assert row["n_kite"] == 9 and row["n_vina"] == 5 and len(row["poses"]) == 14


def test_summarize_rates():
    def row(k, v, ok=True):
        poses = [dict(src="kite", rank=i + 1, rmsd=r) for i, r in enumerate(k)] + [dict(src="vina", rank=i + 1, rmsd=r) for i, r in enumerate(v)]
        return dict(id="x", status="ok" if ok else "error", has_positive=any(p["rmsd"] <= 2 for p in poses), poses=poses,
                    n_kite=len(k), n_vina=len(v), kite_wall_s=1.0, vina_wall_s=2.0, wall_s=3.0)
    rows = [row([1.0, 3.0], [3.0, 1.5]), row([3.0], [3.0, 3.0]), row([], [], ok=False)]
    s = P.summarize(rows)
    assert s["n_ok"] == 2 and s["n_error"] == 1 and s["has_positive"] == 0.5
    assert s["top1"] == dict(kite=0.5, vina=0.0) and s["best"] == dict(kite9=0.5, vina5=0.5)
    assert s["n_positive_poses"] == 2 and s["n_poses_total"] == 7


def test_out_path_suffix_and_merge(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path)
    study = tmp_path / "art" / "20261007T000000Z_judge_pool_x"
    assert P.out_path(study) == tmp_path / study.name / "pools.jsonl"
    assert P.out_path(study, "7") == tmp_path / study.name / "pools.7.jsonl"
    C.write_jsonl(P.out_path(study, "0"), [dict(id="a", seed=1)])
    C.write_jsonl(P.out_path(study, "1"), [dict(id="b", seed=1)])
    assert P.merge(study) == 2 and C.done_ids(P.out_path(study)) == {"a", "b"}
