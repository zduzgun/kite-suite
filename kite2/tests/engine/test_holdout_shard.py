"""`tools/mn5/holdout_shard.py` kilit, süre bütçesi ve çıkış kodu mantığı (GPU ve veri yok; motor, `run_task` ve ağır denetimler taklit edilir)."""
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/mn5"), str(ROOT / "tools"), str(ROOT / "src")]
hs = pytest.importorskip("holdout_shard")


def test_claim_release_and_stale(tmp_path):
    lock = tmp_path / "A_1.lock"
    assert hs.claim(lock, "t1")
    assert not hs.claim(lock, "t2")  # taze kilit devralınmaz
    assert (lock / "sahip.json").is_file()
    old = time.time() - hs.LOCK_STALE_S - 10
    os.utime(lock, (old, old))
    assert hs.claim(lock, "t3")  # bayat kilit devralınır
    assert json.loads((lock / "sahip.json").read_text())["tag"] == "t3"
    assert not list(tmp_path.glob("*.bayat.*"))
    hs.release(lock)
    assert not lock.exists()


def test_claimable(tmp_path):
    dest, lock = tmp_path / "A_1", tmp_path / "A_1.lock"
    assert hs.claimable(dest, lock)
    lock.mkdir()
    assert not hs.claimable(dest, lock)  # taze kilit
    old = time.time() - hs.LOCK_STALE_S - 10
    os.utime(lock, (old, old))
    assert hs.claimable(dest, lock)  # bayat kilit
    dest.mkdir()
    (dest / "result.json").write_text("{}")
    assert not hs.claimable(dest, lock)  # bitmiş


def _setup(tmp_path, monkeypatch, run_task):
    ids = (ROOT / "splits/holdout_ids.txt").read_text().split()[:3]
    shard = tmp_path / "shard.txt"
    shard.write_text("\n".join(ids) + "\n")
    for i in ids:  # girdisi var (no_input False): karantina kurali girdili gorevlere uygulanir
        q = tmp_path / "cases" / i / "docking_girdileri/query.sdf"
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text("x")
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"git_head": "x", "frozen_sha256": {}}))
    monkeypatch.setattr(hs, "verify_frozen", lambda f, r: {"ok": 0, "bad": [], "not_transferred": []})
    monkeypatch.setattr(hs, "gpu_info", lambda: "fake gpu")
    monkeypatch.setattr(hs, "torch_info", lambda env: "fake torch")
    monkeypatch.setattr(hs.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="x\nFILES {}", stderr=""))
    monkeypatch.setattr(hs.kr, "run_task", run_task)
    return ids, ["--shard-ids", str(shard), "--cases", str(tmp_path / "cases"), "--freeze", str(freeze), "--out", str(tmp_path / "out")]


def _fake_ok(cmd, out, env, timeout=900):
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps({"status": "ok", "n_valid": 4}))
    (out / "poses.sdf").write_text("x")
    return {"rc": 0, "wall_s": 1.0, "status": "ok", "timed_out": False}


def test_full_run_then_nothing_left(tmp_path, monkeypatch):
    ids, argv = _setup(tmp_path, monkeypatch, _fake_ok)
    assert hs.main(argv + ["--budget-s", "5000"]) == 0
    runs = tmp_path / "out/runs"
    assert len(list(runs.glob("*/result.json"))) == 9  # 3 vaka x 3 tohum
    assert not list(runs.glob("*.lock"))  # kilit kalmadı
    assert hs.main(argv + ["--budget-s", "5000"]) == 0  # yeniden koşu: alınabilir görev yok, ön denetimsiz çıkış


def test_locked_by_other_copy_exits_11(tmp_path, monkeypatch):
    ids, argv = _setup(tmp_path, monkeypatch, _fake_ok)
    runs = tmp_path / "out/runs"
    runs.mkdir(parents=True)
    for s in hs.SEEDS:
        for i in ids:
            (runs / f"{i}_{s}.lock").mkdir()  # hepsi başka kopyada (taze kilit)
    assert hs.main(argv + ["--budget-s", "5000"]) == 11
    assert not list(runs.glob("*/result.json"))  # hiçbir görev çalışmadı


def test_shortened_timeout_is_discarded_not_recorded(tmp_path, monkeypatch):
    calls = []

    def fake(cmd, out, env, timeout=900):
        calls.append(timeout)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"status": "E_TIMEOUT"}))
        return {"rc": -9, "wall_s": timeout, "status": "E_TIMEOUT", "timed_out": True}

    ids, argv = _setup(tmp_path, monkeypatch, fake)
    # ön denetim de `fake` ile koşar ve E_TIMEOUT ile düşer: önce ön denetimi geçecek bir taklit kur
    state = {"n": 0}

    def fake2(cmd, out, env, timeout=900):
        state["n"] += 1
        if state["n"] == 1:  # ön denetim
            return _fake_ok(cmd, out, env, timeout)
        return fake(cmd, out, env, timeout)

    monkeypatch.setattr(hs.kr, "run_task", fake2)
    rc = hs.main(argv + ["--budget-s", "200"])  # kalan ~200 s: görev zaman aşımı 900'den kısa -> sığdırılmış
    assert rc == 10
    assert calls and calls[0] < 900
    runs = tmp_path / "out/runs"
    assert not list(runs.glob("*/result.json"))  # sığdırılmış zaman aşımı sonuç olarak kaydedilmedi
    assert not list(runs.glob("*.lock"))
    assert not list(runs.iterdir())  # atılan görevin dizini de silindi


def test_real_timeout_is_recorded(tmp_path, monkeypatch):
    state = {"n": 0}

    def fake(cmd, out, env, timeout=900):
        state["n"] += 1
        if state["n"] == 1:
            return _fake_ok(cmd, out, env, timeout)
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"status": "E_TIMEOUT"}))
        return {"rc": -9, "wall_s": 900.0, "status": "E_TIMEOUT", "timed_out": True}

    ids, argv = _setup(tmp_path, monkeypatch, fake)
    rc = hs.main(argv + ["--budget-s", "100000"])  # bol butce: zaman asimi tam 900 s, gercek sonuc sayilir
    # E_TIMEOUT bilimsel olmayan durumdur: art arda 5 tanesi ortam bozuk sayilir (karantina, is durur)
    assert rc == 4
    assert len(list((tmp_path / "out/quarantine").iterdir())) == 5
    assert not list((tmp_path / "out/runs").glob("*.lock"))
