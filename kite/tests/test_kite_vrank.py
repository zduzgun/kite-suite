"""Vina ile yeniden sıralama sınaması: kurallar ve tek vaka uçtan uca."""
import kite_vrank as V


def test_pick_rules():
    poses = [dict(exact=-60.0, rmsd=5.0, vina_so=-6.0, vina_lo=-6.5, rmsd_lo=5.1),
             dict(exact=-55.0, rmsd=1.0, vina_so=-8.0, vina_lo=-8.2, rmsd_lo=1.2),
             dict(exact=-50.0, rmsd=3.0, so_error="x", lo_error="x")]
    assert V.pick(poses, "R0") == (0, 5.0)
    assert V.pick(poses, "R1") == (1, 1.0)
    assert V.pick(poses, "R2") == (1, 1.2)
    assert V.pick(poses, "R3") == (1, 1.0)              # sıra toplamı 0+1 ile 1+0 eşit: vina sırası
    assert V.pick([dict(exact=0.0, rmsd=1.0, so_error="x")], "R1") is None


def test_case_job_one(tune_ids, tmp_path):
    rows = V.case_job(tune_ids[0], [20260926], str(tmp_path))
    assert rows[0]["status"] == "ok", rows[0].get("error")
    q = rows[0]["poses"]
    assert len(q) >= 1 and all("vina_so" in p or "so_error" in p for p in q)
    assert sum("vina_lo" in p for p in q) >= 1
