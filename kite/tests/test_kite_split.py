"""Plan 4 Görev 1: dev kümesinin tune/val bölmesi ve val kilidi."""
import json

import pytest

import kite_split as KS
from kitedock import evalkit
from kitedock.errors import KiteError

# Katman başına örnek dönebilir bağ sayıları (sınır değerleri dahil)
VALUES = ([0, 3, 1, 2], [4, 7, 5, 6], [8, 11, 9, 10], [12, 13, 20, 30])


def synthetic(counts):
    """counts: katman başına vaka sayısı -> (kimlikler, kimlik -> n_rot)."""
    ids, nrot = [], {}
    for k, n in enumerate(counts):
        for j in range(n):
            ident = f"S{k}_{j:03d}"
            ids.append(ident)
            nrot[ident] = VALUES[k][j % 4]
    return ids, nrot


def test_n_rot_counts_branch(tmp_path):
    p = tmp_path / "query.pdbqt"
    p.write_text("ROOT\nATOM  x\nENDROOT\nBRANCH 1 2\nATOM y\nBRANCH 2 3\nENDBRANCH 2 3\nENDBRANCH 1 2\n"
                 "BRANCH 3 4\nENDBRANCH 3 4\nTORSDOF 3\n", encoding="utf-8")
    assert KS.n_rot({"query_pdbqt": p}) == 3
    p.write_text("ROOT\nENDROOT\nTORSDOF 0\n", encoding="utf-8")
    assert KS.n_rot({"query_pdbqt": p}) == 0


def test_stratum_boundaries():
    assert [KS.stratum_index(n) for n in (0, 3, 4, 7, 8, 11, 12, 40)] == [0, 0, 1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError):
        KS.stratum_index(-1)


@pytest.mark.parametrize("counts, shares", [
    ((40, 63, 52, 31), (14, 21, 17, 10)),       # kesirli paylar 1/3, 0, 1/3, 1/3: eşitlikte katman sırası (0. katman)
    ((39, 61, 50, 36), (13, 20, 17, 12)),       # kesirli payı en büyük katman (2/3, 2. katman) önce
    ((41, 62, 52, 31), (14, 21, 17, 10)),       # iki vaka eklenir: 2/3 ve 2/3 olan 0. ve 1. katman
])
def test_make_split_strata(counts, shares):
    ids, nrot = synthetic(counts)
    tune, val = KS.make_split(ids, nrot)
    assert len(ids) == 186 and len(tune) == 124 and len(val) == 62
    assert set(tune) | set(val) == set(ids) and not set(tune) & set(val)
    assert tune == [i for i in ids if i in set(tune)] and val == [i for i in ids if i in set(val)]   # dev sırası
    got = [sum(1 for i in val if KS.stratum_index(nrot[i]) == k) for k in range(4)]
    assert tuple(got) == shares
    assert KS.make_split(ids, nrot) == (tune, val)                                  # aynı tohum, aynı çıktı
    assert KS.make_split(ids, nrot, seed=1)[1] != val                               # başka tohum, başka küme
    counts_out = KS.strata_counts(ids, nrot, val)
    assert [c["val"] for c in counts_out] == list(shares) and [c["n"] for c in counts_out] == list(counts)
    assert [c["tune"] for c in counts_out] == [n - s for n, s in zip(counts, shares)]


def test_make_split_unreachable_total():
    ids, nrot = synthetic((40, 63, 52, 31))
    with pytest.raises(ValueError):
        KS.make_split(ids, nrot, n_val=70)
    with pytest.raises(ValueError):
        KS.make_split(ids, nrot, n_val=40)


@pytest.fixture
def fake_split(tmp_path, monkeypatch):
    """Geçici tune/val listeleri ve split.json; evalkit bu kopyayı okur (gerçek bölmeye dokunmaz)."""
    d = tmp_path / "split"
    d.mkdir()
    (d / "tune_ids.txt").write_text("T1\nT2\nT3\n", encoding="utf-8")
    (d / "val_ids.txt").write_text("V1\nV2\n", encoding="utf-8")
    (d / "split.json").write_text(json.dumps(dict(
        tune_ids_sha256=evalkit.sha256(d / "tune_ids.txt"), val_ids_sha256=evalkit.sha256(d / "val_ids.txt"))),
        encoding="utf-8")
    monkeypatch.setitem(evalkit.IDS, "tune", d / "tune_ids.txt")
    monkeypatch.setitem(evalkit.IDS, "val", d / "val_ids.txt")
    monkeypatch.setattr(evalkit, "SPLIT_JSON", d / "split.json")
    return d


def test_load_ids_val_sha(fake_split):
    assert evalkit.load_ids("val") == ["V1", "V2"] and evalkit.load_ids("tune") == ["T1", "T2", "T3"]
    (fake_split / "val_ids.txt").write_text("V1\nV2\nV3\n", encoding="utf-8")        # bozulan liste
    with pytest.raises(ValueError, match="split.json"):
        evalkit.load_ids("val")
    assert evalkit.load_ids("tune") == ["T1", "T2", "T3"]
    (fake_split / "tune_ids.txt").write_text("T1\nT2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split.json"):
        evalkit.load_ids("tune")


def test_load_ids_without_split(tmp_path, monkeypatch):
    monkeypatch.setattr(evalkit, "SPLIT_JSON", tmp_path / "yok" / "split.json")
    for name in ("tune", "val"):
        with pytest.raises(KiteError) as e:
            evalkit.load_ids(name)
        assert e.value.code == "E_NO_SPLIT"


def test_refuse_locked(fake_split):
    test_id = evalkit.load_ids("test")[0]
    for allow in (False, True):                                                       # test hiçbir zaman açılmaz
        with pytest.raises(KiteError, match="test") as e:
            evalkit.refuse_locked(test_id, allow_val=allow)
        assert e.value.code == "E_LOCKED"
    with pytest.raises(KiteError, match="val") as e:
        evalkit.refuse_locked("V1")
    assert e.value.code == "E_LOCKED"
    evalkit.refuse_locked("V1", allow_val=True)                                       # yalnız val açılır
    evalkit.refuse_locked("T1")
    evalkit.refuse_locked("T1", allow_val=True)


def test_refuse_locked_fails_closed_without_split(tmp_path, monkeypatch):
    """split.json yoksa (silinmiş, taşınmış) kilit açılmaz: val sorgusu E_NO_SPLIT atar; test kimliği yine E_LOCKED."""
    monkeypatch.setattr(evalkit, "SPLIT_JSON", tmp_path / "yok" / "split.json")
    dev_id = evalkit.load_ids("dev")[0]
    with pytest.raises(KiteError) as e:
        evalkit.refuse_locked(dev_id)
    assert e.value.code == "E_NO_SPLIT"
    with pytest.raises(KiteError) as e:
        evalkit.refuse_locked(evalkit.load_ids("test")[0])
    assert e.value.code == "E_LOCKED"
    from kitedock import dock as D
    for call in (lambda: D.DockProblem.from_case({"id": dev_id}), lambda: D.warm_grid({"id": dev_id}),
                 lambda: D.dock({"id": dev_id}, 1, polish_evals=5),
                 lambda: D.calibrate_case({"id": dev_id}, 1, 1, (5,))):
        with pytest.raises(KiteError) as e:
            call()
        assert e.value.code == "E_NO_SPLIT"


def test_dock_refuses_val(fake_split, case, monkeypatch):
    from kitedock import dock as D
    for ident in ("V1", evalkit.load_ids("test")[0]):
        c = {"id": ident}
        with pytest.raises(KiteError) as e:
            D.DockProblem.from_case(c)
        assert e.value.code == "E_LOCKED"
        for fn, args in ((D.dock, (c, 1)), (D.warm_grid, (c,)), (D.calibrate_case, (c, 1, 1, (5,)))):
            with pytest.raises(KiteError) as e:
                fn(*args, **({"polish_evals": 5} if fn is D.dock else {}))
            assert e.value.code == "E_LOCKED"
    with pytest.raises(KiteError):                                                    # allow_val test kümesini açmaz
        D.DockProblem.from_case({"id": evalkit.load_ids("test")[0]}, allow_val=True)
    (fake_split / "val_ids.txt").write_text(case["id"] + "\n", encoding="utf-8")      # gerçek bir vakayı val yap
    (fake_split / "split.json").write_text(json.dumps(dict(
        tune_ids_sha256=evalkit.sha256(fake_split / "tune_ids.txt"),
        val_ids_sha256=evalkit.sha256(fake_split / "val_ids.txt"))), encoding="utf-8")
    with pytest.raises(KiteError) as e:
        D.DockProblem.from_case(case)
    assert e.value.code == "E_LOCKED"
    assert isinstance(D.DockProblem.from_case(case, allow_val=True), D.DockProblem)


def _from_case(ident):
    from kitedock.dock import DockProblem
    return DockProblem.from_case({"id": ident})


# Görev 6, 7 ve 9 araçlarının giriş noktaları görevleri geldikçe bu listeye eklenir: (ad, kimlikle çağıran işlev)
def _calib_exact(ident):
    import kite_b
    return kite_b.calibrate_exact_case({"id": ident}, 1, 1, (5,))


def _lib_build(ident):
    import kite_lib
    return kite_lib.build_case({"id": ident}, {})


def _lib_eval(ident):
    import kite_lib
    return kite_lib.eval_case({"id": ident}, [], kite_lib.CONFIGS["C_mmff_exact"])


def _lipgnn(ident):
    import kite_lipdock_gnn
    return kite_lipdock_gnn.case_job(ident, [], "/nonexistent", "exe")


def _rmsdpred(ident):
    import kite_rmsdpred
    return kite_rmsdpred.case_job(ident, [], "/nonexistent", {})


def _lipdock(ident):
    import kite_lipdock
    return kite_lipdock.case_job(ident, [], "/nonexistent")


def _judge_pool(ident):
    import kite_judge_pool
    return kite_judge_pool.case_job(ident, "/nonexistent")


def _judge_test(ident):
    import kite_judge_test
    return kite_judge_test.case_job(ident, "/nonexistent")


def _judge_eval(ident):
    import kite_judge_eval
    return kite_judge_eval.case_pick(ident, [], None, None)


def _judge_feat(ident):
    import kite_judge_feat
    return kite_judge_feat.tune_case_job(ident, [], "/nonexistent")


NEW_ENTRY_POINTS = [("DockProblem.from_case", _from_case), ("kite_b.calibrate_exact_case", _calib_exact),
                    ("kite_lib.build_case", _lib_build), ("kite_lib.eval_case", _lib_eval),
                    ("kite_lipdock.case_job", _lipdock), ("kite_rmsdpred.case_job", _rmsdpred),
                    ("kite_lipdock_gnn.case_job", _lipgnn), ("kite_judge_pool.case_job", _judge_pool),
                    ("kite_judge_feat.tune_case_job", _judge_feat), ("kite_judge_eval.case_pick", _judge_eval),
                    ("kite_judge_test.case_job", _judge_test)]


@pytest.mark.parametrize("name, call", NEW_ENTRY_POINTS, ids=[n for n, _ in NEW_ENTRY_POINTS])
def test_new_tools_refuse_val(fake_split, name, call):
    with pytest.raises(KiteError) as e:
        call("V1")
    assert e.value.code == "E_LOCKED", name
    with pytest.raises(KiteError) as e:
        call(evalkit.load_ids("test")[0])
    assert e.value.code == "E_LOCKED", name


def test_run_writes_split(tmp_path, monkeypatch):
    """Tek seferlik koşu: gerçek dev kümesi, geçici klasörlere; dosyalar, SHA256'lar ve var olan bölmeyi reddetme."""
    split_dir, art = tmp_path / "splits" / "motorB", tmp_path / "artifacts"
    info = KS.run(split_dir=split_dir, art_root=art)
    sj = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))
    assert sj["seed"] == 20261006 and sj["n_tune"] == 124 and sj["n_val"] == 62
    assert sj["tune_ids_sha256"] == evalkit.sha256(split_dir / "tune_ids.txt")
    assert sj["val_ids_sha256"] == evalkit.sha256(split_dir / "val_ids.txt")
    assert sj["dev_ids_sha256"] == evalkit.sha256(evalkit.IDS["dev"])
    assert sum(c["val"] for c in sj["strata_counts"]) == 62 and sum(c["tune"] for c in sj["strata_counts"]) == 124
    tune = (split_dir / "tune_ids.txt").read_text(encoding="utf-8").split()
    val = (split_dir / "val_ids.txt").read_text(encoding="utf-8").split()
    assert set(tune) | set(val) == set(evalkit.load_ids("dev")) and not set(tune) & set(val)
    rec = list(art.glob("*_split"))
    assert len(rec) == 1 and (rec[0] / "split.json").read_bytes() == (split_dir / "split.json").read_bytes()
    assert info["val"] == val
    with pytest.raises(FileExistsError):
        KS.run(split_dir=split_dir, art_root=art)
