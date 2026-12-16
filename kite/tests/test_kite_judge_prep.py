"""Plan 5 Görev 3: PDBbind hazırlık aracı (kite_judge_prep). Hazırlığın kendisi lipdock_wsl ortamı ister; burada
ebeveyn mantığı (zaman aşımı, yeniden başlatma) ve sabitler sınanır."""
import json
import subprocess
import sys

import pytest

import kite_judge_common as C
import kite_judge_prep as P


def test_constants_match_legacy():
    assert (P.PADDING_A, P.POCKET_KEEP_A, P.COVALENT_A, P.CASE_TIMEOUT_S) == (5.0, 6.0, 2.0, 900)
    assert P.SEEDS == (20260926, 20260927, 20260928)
    legacy = P.LEGACY.read_text(encoding="utf-8")
    for line in ("PADDING_A = 5.0", "POCKET_KEEP_A = 6.0", "COVALENT_A = 2.0", "CASE_TIMEOUT_S = 900"):
        assert line in legacy


def test_prep_child_timeout_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path)
    def fake(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
    monkeypatch.setattr(P.subprocess, "run", fake)
    r = P.run_case(tmp_path / "study", "1abc", timeout=900)
    assert r["status"] == "failed" and r["stage"] == "process" and r["reason"] == "timeout 900 s" and r["id"] == "1abc"


def test_prep_child_crash_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path)
    def fake(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 3, "", "Traceback")
    monkeypatch.setattr(P.subprocess, "run", fake)
    r = P.run_case(tmp_path / "study", "1abc")
    assert r["status"] == "failed" and r["reason"] == "child exit 3, no result"
    assert (tmp_path / "study" / "logs" / "1abc.log").read_text(encoding="utf-8") == "Traceback"


def test_prep_resume_skips_done(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path)
    study = tmp_path / "art" / "20261007T000000Z_judge_prep"
    study.mkdir(parents=True)
    (study / "ids.txt").write_text("1abc\n2def\n", encoding="utf-8")
    (study / "protocol_freeze.json").write_text(json.dumps(dict(tool_sha256=C.sha256_file(P.__file__))), encoding="utf-8")
    jd = C.judge_dir(study)
    C.append_jsonl(jd / "cases.jsonl", dict(id="1abc", status="prepared_0.2.1", stage="done", reason="", wall_seconds=1.0))
    seen = []
    monkeypatch.setattr(P, "run_case", lambda s, i, timeout=900: seen.append(i) or dict(id=i, status="failed", stage="x", reason="", wall_seconds=0.0))
    P.run(study, workers=1)
    assert seen == ["2def"] and C.done_ids(jd / "cases.jsonl") == {"1abc", "2def"}


def test_child_command_uses_lipdock_python(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "JUDGE_ROOT", tmp_path)
    seen = {}
    def fake(cmd, **kw):
        seen.update(cmd=cmd, env=kw["env"], timeout=kw["timeout"])
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(P.subprocess, "run", fake)
    P.run_case(tmp_path / "study", "1abc")
    assert seen["cmd"][0] == str(P.LIPDOCK_PY) and seen["cmd"][3] == "one" and seen["timeout"] == 900
    assert seen["env"]["OMP_NUM_THREADS"] == "1" and "src" in seen["env"]["PYTHONPATH"]


def test_common_imports_only_kitedock_errors():
    code = "import sys; sys.path[:0]=['src','tools']; import kite_judge_common; print(sorted(m for m in sys.modules if m.startswith('kitedock')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(C.ROOT), check=True).stdout
    assert out.strip() == "['kitedock', 'kitedock.errors']"


@pytest.mark.slow
def test_prepare_judge_case_box_padding(tmp_path):
    """lipdock_wsl ortamı ve LIPDock_Codex yoksa atlanır; gerçek bir PDBbind vakasında kutu = referans sınır kutusu + 10 Å."""
    import kite_judge_data as D
    if not (P.LIPDOCK_PY.exists() and P.LIPDOCK_ROOT.exists() and (C.PDBBIND / "P-L").exists()):
        pytest.skip("lipdock ortamı yok")
    ident = D.pdbbind_ids()[0]
    env = dict(PYTHONPATH=f"{C.ROOT / 'src'}:{C.ROOT / 'tools'}")
    code = (f"import json, kite_judge_prep as P, kite_judge_data as D; r=P.prepare_judge_case(D.pdbbind_dir({ident!r}), {ident!r}, "
            f"{str(tmp_path / 'c')!r}, ccd_cache={str(tmp_path / 'ccd')!r}); print(json.dumps(r))")
    out = subprocess.run([str(P.LIPDOCK_PY), "-c", code], capture_output=True, text=True, env=env, cwd=str(C.ROOT), timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r["status"].startswith("prepared_"), r
    import numpy as np
    from rdkit import Chem
    ref = Chem.RemoveHs(Chem.MolFromMolFile(str(tmp_path / "c" / "reference_ligand.sdf"), removeHs=False))
    xyz = ref.GetConformer().GetPositions()
    assert np.allclose(r["box"]["size_A"], xyz.max(0) - xyz.min(0) + 10.0, atol=1e-6)
    assert (tmp_path / "c" / "receptor.pdbqt").exists() and (tmp_path / "c" / "query.pdbqt").exists()
