"""Plan 4 Görev 5: `rescore="learned"` (öğrenilmiş sıralayıcının motora bağlanması). Kristal ligand yalnız teknik poz
kaynağıdır; GPU testi yapay veriyle eğitilmiş küçük bir modelle koşar (gerçek model ayrı dumanda)."""
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

import boltz_profile as bp
from kite2.engine import ranker, refine, rerank
from kite2.engine.config import EngineConfig, config_sha, load_config
from kite2.engine.driver import EngineError
from test_rerank import _poses

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import ranker_dev_compare as rdc  # noqa: E402
import ranker_train as rt  # noqa: E402
from test_ranker_dev_compare import _Fixed  # noqa: E402
from test_ranker_train import _row  # noqa: E402

SHA = "0" * 64


def _bundle(path: Path, kind="L1", columns=None) -> str:
    """Yapay veride eğitilmiş küçük demet (`ranker_train` demet biçimi); dosyanın SHA256'sı."""
    import joblib
    rng = np.random.default_rng(3)
    width = len(rt.COLUMNS) + (rt.TRUNK_DIM if kind == "L2" else 0)
    x = rng.normal(size=(200, width)).astype(np.float32)
    y = (x[:, 1] > 0).astype(np.int8)
    model = rt.make_model(kind, rt.GRID_L1[0] if kind == "L1" else rt.GRID_L2[0]).fit(x, y)
    joblib.dump(dict(kind=kind, columns=list(rt.COLUMNS) if columns is None else columns, trunk_dim=rt.TRUNK_DIM,
                     model=model), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_columns_and_matrix_match_ranker_train():
    assert ranker.COLUMNS == rt.COLUMNS and ranker.KINDS == rt.KINDS and ranker.TRUNK_DIM == rt.TRUNK_DIM
    feats = [_row(0), _row(1, kind="flip2", chemplp=float("inf")), _row(2, kind="flip0")]
    del feats[2]["lig_pae"]
    a, b = ranker.task_matrix(feats), rt.task_matrix(feats)[0]
    assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)


def test_choose_matches_dev_compare():
    feats = [_row(0), _row(1, kind="flip0"), _row(2, kind="flip1")]
    w = len(rt.COLUMNS)
    for kind, p, width in (("L1", [0.1, 0.7, 0.7], w), ("L2", [0.9, 0.2, 0.3], w + 768)):
        b = dict(kind=kind, model=_Fixed(p, width))
        trunk = np.arange(768, dtype=np.float32).reshape(2, 384)
        assert ranker.choose(b, feats, trunk)[0] == rdc.choose(b, feats, trunk)
        assert ranker.choose(b, feats, trunk)[1] == pytest.approx(max(p))


def test_config_learned_fields():
    with pytest.raises(EngineError):
        EngineConfig(rescore="learned")
    with pytest.raises(EngineError):
        EngineConfig(rescore="learned", ranker_model="m.joblib", ranker_sha256="abc")
    with pytest.raises(EngineError):
        EngineConfig(rescore="chemplp_flip", ranker_model="m.joblib", ranker_sha256=SHA)
    cfg = EngineConfig(rescore="learned", ranker_model="m.joblib", ranker_sha256=SHA)
    assert config_sha(cfg) != config_sha(EngineConfig(rescore="learned", ranker_model="m.joblib",
                                                      ranker_sha256="1" * 64))


def test_config_sha_unchanged_for_v1():
    """Plan 4 alanları boşken özete girmez: `kite2_v1` özeti dev kapısı koşusunun `poses.sdf` değeriyle aynı."""
    v1 = load_config(ROOT / "configs/kite2_v1.json")
    assert config_sha(v1) == "c3f959b7c4f8dd8e4a728b1bacb849695d32862e597babf0a08cdc2811267ea0"
    # Boşken özete girmeyen alanlar modülden okunur (Plan 4 ranker_*, Plan 5 weights_*).
    from kite2.engine.config import OPTIONAL_FIELDS
    doc = {k: v for k, v in asdict(EngineConfig()).items() if k not in OPTIONAL_FIELDS}
    assert config_sha(EngineConfig()) == hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def test_load_bundle_checks_sha_and_columns(tmp_path):
    path = tmp_path / "model_L1.joblib"
    sha = _bundle(path)
    b = ranker.load_bundle(str(path), sha)
    assert b["kind"] == "L1" and ranker.load_bundle(str(path), sha) is b
    with pytest.raises(EngineError) as e:
        ranker.load_bundle(str(path), SHA)
    assert e.value.code == ranker.E_RANKER
    bad = tmp_path / "bad.joblib"
    with pytest.raises(EngineError):
        ranker.load_bundle(str(bad), _bundle(bad, columns=list(rt.COLUMNS)[::-1]))
    with pytest.raises(EngineError):
        ranker.load_bundle(str(tmp_path / "yok.joblib"), SHA)


def test_rerank_choose_keeps_pool_and_final_step():
    inp, q, poses = _poses()
    rec = refine.receptor_atoms(inp.receptor_pdb)
    a, ia = rerank.chemplp_flip(q, inp, poses, rec)
    pool = []
    b, ib = rerank.chemplp_flip(q, inp, poses, rec, keep_pool=pool,
                                choose=lambda p: (int(np.argmin([c["score"] for c in p])), {"t": 1}))
    assert ib["method"] == "learned" and ib["ranker"] == {"t": 1} and ia["chosen"] == ib["chosen"]
    assert all(np.array_equal(x[1].GetConformer().GetPositions(), y[1].GetConformer().GetPositions())
               for x, y in zip(a, b))
    last = len(pool) - 1
    c, ic = rerank.chemplp_flip(q, inp, poses, rec, choose=lambda p: (len(p) - 1, {}))
    assert (ic["chosen"]["sample"], ic["chosen"]["kind"]) == (pool[last]["sample"], pool[last]["kind"])
    assert c[0][0] == pool[last]["sample"] and c[0][2]["KITE2_KIND"] == pool[last]["kind"] + "+clash"


@pytest.mark.gpu
def test_learned_smoke_and_determinism(tmp_path):
    """`rescore="learned"` gerçek modelde çalışır; aynı tohumla `poses.sdf` bayt olarak aynı; seçim modelin
    olasılığına göre; sıralayıcı süresi görev başına < 1 s (yapay L1 ve L2 demetleri, hızlı ayar, 9PSQ)."""
    from test_dock import _cli
    case = bp.INPUTS / "9PSQ"
    base = dict(json.loads((ROOT / "configs/kite2_v1.json").read_text()), sampling_steps=20, diffusion_samples=3,
                use_kernels=False)
    for kind in ("L1", "L2"):
        model = tmp_path / f"model_{kind}.joblib"
        cfg = dict(base, rescore="learned", ranker_model=str(model), ranker_sha256=_bundle(model, kind))
        path = tmp_path / f"{kind}.json"
        path.write_text(json.dumps(cfg))
        assert _cli(case, path, tmp_path / f"{kind}a") == 0
        assert _cli(case, path, tmp_path / f"{kind}b") == 0
        assert (tmp_path / f"{kind}a/poses.sdf").read_bytes() == (tmp_path / f"{kind}b/poses.sdf").read_bytes()
        res = json.loads((tmp_path / f"{kind}a/result.json").read_text(encoding="utf-8"))
        r = res["rescore"]
        print(kind, r["chosen"], r["ranker"], r["pool_size"], "timings", res["timings_s"])
        assert r["method"] == "learned" and r["ranker"]["kind"] == kind and r["ranker"]["s"] < 1.0
        assert res["top1_sample"] == r["chosen"]["sample"] and 0.0 <= r["ranker"]["p"] <= 1.0
