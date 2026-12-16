"""Plan 6 Görev 7: train düzenleyicisi (adım sırası, sürdürme) ve R3 raporu."""
import json
from pathlib import Path

import pytest

from kite_judge import compare, train
from kite_judge.errors import PackageError

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "package/assets"


class FakeWS:
    def __init__(self, tmp):
        self.out, self.root, self.home = tmp, tmp / "_ws/kite", tmp / "_ws/home"
        self.root.mkdir(parents=True)
        self.kite_python, self.prep_python = Path("/k/python"), Path("/p/python")
        self.calls = []
        self.n = 0

    def run(self, python, args, *, log, timeout=None):
        self.calls.append([str(python), *map(str, args)])
        if args[1] == "freeze":
            self.n += 1
            name = args[args.index("--name") + 1]
            (self.root / f"artifacts/2026100{self.n}T000000Z_judge_{name}").mkdir(parents=True)
        return 0


def test_parse_steps():
    assert train.parse_steps("data,prep,pool,feat,train") == list(train.STEPS)
    assert train.parse_steps("feat,pool") == ["pool", "feat"]
    with pytest.raises(PackageError):
        train.parse_steps("pool,nope")


def test_train_steps_order_and_resume(tmp_path):
    ws = FakeWS(tmp_path)
    dev = []
    state = tmp_path / "train_state.json"
    st = train.run_train(ws, pdbbind=tmp_path, pb_zip=tmp_path / "pb.zip", steps=["data", "prep"], workers=4, state_path=state,
                         prepare_dev=lambda: dev.append(1))
    assert dev == [1]
    tools = [c[1] for c in ws.calls]
    assert tools == ["tools/kite_judge_data.py"] * 3 + ["tools/kite_judge_prep.py"] * 3
    assert [c[2] for c in ws.calls] == ["freeze", "run", "analyze"] * 2
    assert ws.calls[3][ws.calls[3].index("--data") + 1] == st["data"]
    assert (ws.out / "_ws/PDBbind v2020.R1").is_symlink() and (ws.root / "data/posebusters_v1/source/posebusters_paper_data.zip").is_symlink()
    ws.calls.clear()
    st2 = train.run_train(ws, pdbbind=tmp_path, pb_zip=tmp_path / "pb.zip", steps=list(train.STEPS), workers=4, state_path=state,
                          prepare_dev=lambda: dev.append(2))
    assert dev == [1]                                                            # data bitti, dev hazırlığı yeniden yok
    assert [c[1] for c in ws.calls][::3] == ["tools/kite_judge_pool.py", "tools/kite_judge_feat.py", "tools/kite_judge_train.py"]
    tr = ws.calls[-3]
    assert tr[tr.index("--feat") + 1] == st2["feat"] and tr[tr.index("--data") + 1] == st2["data"]
    assert json.loads(state.read_text(encoding="utf-8")) == st2


def test_r3_report():
    cv = json.loads((ASSETS / "train_cv.json").read_text(encoding="utf-8"))
    imp = json.loads((ASSETS / "train_importance.json").read_text(encoding="utf-8"))
    r = compare.r3_report(cv, cv, imp, imp)
    assert r["selected_same"] is True and r["within_tol"] is True and r["top5_overlap"] == dict(h1=5, h2=5)
    cv2 = json.loads(json.dumps(cv))
    cv2["selected"]["lambdarank"]["cv_top1"] += 0.011
    r2 = compare.r3_report(cv2, cv, imp, imp)
    assert r2["within_tol"] is False and abs(r2["cv_top1_diff"]["lambdarank"] - 0.011) < 1e-9
