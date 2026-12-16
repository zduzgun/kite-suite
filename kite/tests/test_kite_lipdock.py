"""LIPDock 0.3.0 betimleyici karşılaştırması: yol çevirisi, komut, özet ve tek vaka uçtan uca."""
import pytest

import kite_lipdock as L


def test_win_path():
    assert L.win("/mnt/c/Users/x/a b/c.pdbqt") == "C:\\Users\\x\\a b\\c.pdbqt"


def test_command_fixed_params(tune_ids):
    from kitedock import evalkit
    case = evalkit.load_case(tune_ids[0])
    cmd = L.command(case, 20260926, L.ROOT / "artifacts/x/poses.pdbqt", L.ROOT / "artifacts/x/s.json")
    assert cmd[0] == str(L.EXE)
    for flag, val in (("--exhaustiveness", "8"), ("--num_modes", "9"), ("--seed", "20260926")):
        assert cmd[cmd.index(flag) + 1] == val
    assert cmd[cmd.index("-l") + 1].endswith("query.pdbqt") and ":\\" in cmd[cmd.index("-r") + 1]
    assert cmd[cmd.index("--center_x") + 1] == repr(case["box"]["center_A"][0])


def test_summarize_failures_in_denominator():
    ids, seeds = ["a", "b"], [1, 2]
    lip = {("a", 1): [1.0, 5.0], ("a", 2): [3.0, 1.5], ("b", 1): [0.5]}          # (b, 2) hata: yok
    vina = {("a", 1): [3.0], ("a", 2): [1.0], ("b", 1): [1.0], ("b", 2): [1.0]}
    kite = {("a", 1): [], ("a", 2): [3.0], ("b", 1): [3.0], ("b", 2): [1.9]}
    o = L.summarize(ids, seeds, lip, vina, kite, 200, 1)
    assert o["top1"] == dict(lipdock=0.5, vina=0.75, kite_a=0.25)
    assert o["lipdock_top5"] == 0.75 and o["lipdock_best9"] == 0.75
    assert o["paired"]["vina"]["only_lipdock"] == 1 and o["paired"]["vina"]["only_other"] == 2
    assert o["paired"]["kite_a"]["diff"] == pytest.approx(0.25)


@pytest.mark.skipif(not L.EXE.exists(), reason="LIPDock ikilisi yok (WSL dışında)")
def test_case_job_one(tune_ids, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "TIMEOUT_S", 300)
    rows = L.case_job(tune_ids[0], [20260926], tmp_path)
    assert rows[0]["status"] == "ok", rows[0].get("error")
    assert 1 <= len(rows[0]["poses"]) <= 9 and rows[0]["poses"][0]["score"] is not None
