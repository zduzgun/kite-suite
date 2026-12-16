"""Plan 4 Görev 5: `tools/ranker_dev_compare.py` karar kuralı ve aday seçimi (GPU yok)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ranker_dev_compare as rdc  # noqa: E402
from test_ranker_train import _row  # noqa: E402


def test_decide_rule():
    assert rdc.decide(100, 101, 101) == dict(candidate="L1", proceed=True, n_candidate=101, n_f2c=100)
    assert rdc.decide(100, 100, 105)["candidate"] == "L2" and rdc.decide(100, 100, 105)["proceed"]
    assert not rdc.decide(100, 100, 100)["proceed"]
    d = rdc.decide(100, 99, 100)
    assert d["candidate"] == "L2" and not d["proceed"]


class _Fixed:
    def __init__(self, p, width):
        self.p, self.width = np.asarray(p), width

    def predict_proba(self, x):
        assert x.shape == (len(self.p), self.width)
        return np.stack([1 - self.p, self.p], axis=1)


def test_choose_argmax_first_and_trunk_width():
    feats = [_row(0), _row(1, kind="flip0"), _row(2, kind="flip1")]
    w = len(rdc.rt.COLUMNS)
    assert rdc.choose(dict(kind="L1", model=_Fixed([0.1, 0.7, 0.7], w)), feats, None) == 1
    trunk = np.zeros((2, 384), np.float32)
    assert rdc.choose(dict(kind="L2", model=_Fixed([0.9, 0.2, 0.3], w + 768)), feats, trunk) == 0
