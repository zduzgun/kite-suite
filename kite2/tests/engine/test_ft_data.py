"""Plan 5 Görev 1: `tools/ft_data.py` bölme ve hedef saklama (GPU yok, yapay veri)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ft_data as fd  # noqa: E402


def _groups(n_group=40, per=5):
    return {f"c{g:03d}_{k}": g for g in range(n_group) for k in range(per)}


def test_split_is_group_wise_and_deterministic():
    g = _groups()
    train, val = fd.split_groups(g, 0.05)
    assert set(train) | set(val) == set(g) and not set(train) & set(val)
    gt, gv = {g[i] for i in train}, {g[i] for i in val}
    assert not (gt & gv), "bir grup iki tarafa düşmemeli"
    assert train == sorted(train) and val == sorted(val)
    assert fd.split_groups(g, 0.05) == (train, val), "aynı girdi aynı bölme"


def test_split_fraction_reaches_target_once():
    g = _groups(n_group=100, per=2)  # 200 vaka, %5 = 10
    _, val = fd.split_groups(g, 0.05)
    assert 10 <= len(val) < 10 + 2, "hedefe ulaşıldığında durur (grup bölünmediği için taşma bir grup kadar)"
    _, val20 = fd.split_groups(g, 0.20)
    assert len(val20) >= len(val)


def test_split_salt_changes_assignment():
    g = _groups()
    _, a = fd.split_groups(g, 0.1, "TUZ-A:")
    _, b = fd.split_groups(g, 0.1, "TUZ-B:")
    assert a != b


def test_read_groups_rejects_bad_header(tmp_path):
    p = tmp_path / "g.tsv"
    p.write_text("kimlik\tgrup\na\t1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="beklenmeyen başlık"):
        fd.read_groups(p)


def test_split_cmd_writes_receipt(tmp_path):
    gp = tmp_path / "groups.tsv"
    gp.write_text("id\tgroup\n" + "".join(f"{i}\t{g}\n" for g, i in zip([0, 0, 1, 1, 2, 2, 3, 3],
                                                                       "abcdefgh")), encoding="utf-8")
    out = tmp_path / "out"
    assert fd.main(["split", "--groups", str(gp), "--out", str(out), "--fraction", "0.25"]) == 0
    train = (out / "train_ids.txt").read_text(encoding="utf-8").split()
    val = (out / "val_ids.txt").read_text(encoding="utf-8").split()
    assert len(train) + len(val) == 8 and not set(train) & set(val)
    rep = json.loads((out / "split_report.json").read_text(encoding="utf-8"))
    assert rep["n_total"] == 8 and rep["rule"]["unit"] == "group"
    assert rep["outputs"]["train_ids_sha256"] == fd.sha256_text("".join(i + "\n" for i in train))


def test_load_targets_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    data = {"aaa": rng.normal(size=(3, 5, 3)).astype(np.float32),
            "bbb": rng.normal(size=(1, 7, 3)).astype(np.float32)}
    ids, flat, offs, ns, na = [], [], [], [], []
    pos = 0
    for pid, t in data.items():
        ids.append(pid)
        flat.append(t.reshape(-1))
        offs.append(pos)
        pos += t.size
        ns.append(t.shape[0])
        na.append(t.shape[1])
    npz = tmp_path / "targets.npz"
    np.savez_compressed(npz, ids=np.array(ids), offset=np.array(offs, dtype=np.int64),
                        n_sym=np.array(ns, dtype=np.int16), n_atom=np.array(na, dtype=np.int16),
                        target=np.concatenate(flat).astype(np.float32),
                        n_sym_all=np.array(ns, dtype=np.int32))
    back = fd.load_targets(npz)
    assert set(back) == set(data)
    for pid in data:
        assert np.array_equal(back[pid], data[pid])
