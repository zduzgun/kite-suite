"""Plan 5 Görev 2: ince ayarlı ağırlığın yapılandırmadan yüklenmesi (GPU yok)."""
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from kite2.engine import fastload
from kite2.engine.config import EngineConfig, config_sha, load_config
from kite2.engine.driver import EngineError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
SHA = "0" * 64


def _cache(tmp_path: Path, body: bytes = b"agirlik") -> tuple[Path, str]:
    d = tmp_path / "ft_weights"
    d.mkdir(parents=True, exist_ok=True)
    (d / "state_dict.pt").write_bytes(body)
    return d, hashlib.sha256(body).hexdigest()


def test_fields_must_come_in_pairs():
    with pytest.raises(EngineError, match="birlikte verilir"):
        EngineConfig(weights_cache="a/b")
    with pytest.raises(EngineError, match="birlikte verilir"):
        EngineConfig(weights_sha256=SHA)
    cfg = EngineConfig(weights_cache="a/b", weights_sha256=SHA)
    assert cfg.weights_cache == "a/b"


def test_sha256_must_be_hex64():
    with pytest.raises(EngineError, match="64 haneli"):
        EngineConfig(weights_cache="a/b", weights_sha256="kisa")
    with pytest.raises(EngineError, match="64 haneli"):
        EngineConfig(weights_cache="a/b", weights_sha256="z" * 64)


def test_config_sha_unchanged_when_empty():
    """Plan 5 alanları boşken özete girmez: `kite2_v1` özeti dev kapısı koşusundaki değerle aynı kalmalı."""
    v1 = load_config(ROOT / "configs/kite2_v1.json")
    assert v1.weights_cache == "" and v1.weights_sha256 == ""
    assert config_sha(v1) == "c3f959b7c4f8dd8e4a728b1bacb849695d32862e597babf0a08cdc2811267ea0"
    doc = {k: v for k, v in asdict(EngineConfig()).items()
           if not k.startswith("ranker_") and not k.startswith("weights_") and k not in ("skip_confidence", "matmul_precision")}
    assert config_sha(EngineConfig()) == hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def test_config_sha_changes_when_set():
    a = EngineConfig(weights_cache="a/b", weights_sha256=SHA)
    b = EngineConfig(weights_cache="a/b", weights_sha256="1" * 64)
    assert config_sha(a) != config_sha(b) != config_sha(EngineConfig())


def test_resolve_cache_defaults_to_boltz():
    assert fastload.resolve_cache("", "") == fastload.CACHE_DIR


def test_resolve_cache_checks_sha_and_existence(tmp_path):
    d, sha = _cache(tmp_path)
    assert fastload.resolve_cache(str(d), sha) == d
    with pytest.raises(EngineError, match="SHA256"):
        fastload.resolve_cache(str(d), SHA)
    with pytest.raises(EngineError, match="eksik"):
        fastload.resolve_cache(str(tmp_path / "yok"), SHA)


def test_resolve_cache_relative_is_repo_root(tmp_path, monkeypatch):
    d, sha = _cache(tmp_path)
    monkeypatch.setattr(fastload, "ROOT", tmp_path)
    assert fastload.resolve_cache("ft_weights", sha) == d


@pytest.mark.gpu
def test_weights_cache_wiring_does_not_change_output(tmp_path):
    """Boş `weights_cache` ile aynı ağırlığı gösteren `weights_cache` aynı `poses.sdf`'i vermeli (bağlama
    davranışı değiştirmez), ve aynı tohumla iki koşu bayt eşit olmalı."""
    import json

    import boltz_profile as bp
    from test_dock import _cli

    src = fastload.CACHE_DIR
    link = tmp_path / "weights"
    link.mkdir()
    for name in ("state_dict.pt", "hparams.pt", "receipt.json"):
        (link / name).symlink_to(src / name)
    sha = fastload._sha256(link / "state_dict.pt")

    case = bp.INPUTS / "9PSQ"
    base = dict(json.loads((ROOT / "configs/kite2_v1.json").read_text()), sampling_steps=20,
                diffusion_samples=2, use_kernels=False)
    p_def = tmp_path / "varsayilan.json"
    p_def.write_text(json.dumps(base))
    p_ft = tmp_path / "agirlikli.json"
    p_ft.write_text(json.dumps(dict(base, weights_cache=str(link), weights_sha256=sha)))

    assert _cli(case, p_def, tmp_path / "a") == 0
    assert _cli(case, p_ft, tmp_path / "b") == 0
    assert _cli(case, p_ft, tmp_path / "c") == 0

    def sans_config_sha(path: Path) -> bytes:
        """`poses.sdf` her pozun özelliklerine `KITE2_CONFIG_SHA` yazar; ağırlık alanları yapılandırma özetini
        değiştirdiği için iki yapılandırmanın dosyaları bu değer dışında karşılaştırılır."""
        lines = path.read_text(encoding="utf-8").split("\n")
        out, skip = [], False
        for ln in lines:
            if skip:
                skip = False
                continue
            if ln.startswith(">") and "<KITE2_CONFIG_SHA>" in ln:  # RDKit biçimi: ">  <AD>  (1) "
                skip = True
                continue
            out.append(ln)
        return "\n".join(out).encode()

    assert sans_config_sha(tmp_path / "a/poses.sdf") == sans_config_sha(tmp_path / "b/poses.sdf"), \
        "aynı ağırlık, yapılandırma özeti dışında aynı çıktı"
    assert (tmp_path / "a/poses.sdf").read_bytes() != (tmp_path / "b/poses.sdf").read_bytes(), \
        "yapılandırma özeti farklı olduğundan dosyalar bayt eşit olmamalı"
    assert (tmp_path / "b/poses.sdf").read_bytes() == (tmp_path / "c/poses.sdf").read_bytes(), "belirlenimci"
    # yapılandırma özeti ağırlık verilince değişir, çıktıya da yazılır
    ra = json.loads((tmp_path / "a/result.json").read_text(encoding="utf-8"))
    rb = json.loads((tmp_path / "b/result.json").read_text(encoding="utf-8"))
    assert ra["config_sha"] != rb["config_sha"]
    assert rb["config"]["weights_sha256"] == sha


@pytest.mark.gpu
def test_engine_refuses_wrong_weight_sha(tmp_path):
    import json

    import boltz_profile as bp
    from test_dock import _cli

    src = fastload.CACHE_DIR
    link = tmp_path / "weights"
    link.mkdir()
    for name in ("state_dict.pt", "hparams.pt", "receipt.json"):
        (link / name).symlink_to(src / name)
    base = dict(json.loads((ROOT / "configs/kite2_v1.json").read_text()), sampling_steps=10,
                diffusion_samples=1, use_kernels=False)
    p = tmp_path / "yanlis.json"
    p.write_text(json.dumps(dict(base, weights_cache=str(link), weights_sha256="1" * 64)))
    out = tmp_path / "x"
    assert _cli(bp.INPUTS / "9PSQ", p, out) != 0
    res = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert res["status"] == fastload.E_WEIGHT_CACHE and "SHA256" in res["error"]
