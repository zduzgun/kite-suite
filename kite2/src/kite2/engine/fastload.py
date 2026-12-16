"""Hızlı model yükleme: Lightning checkpoint'i yerine yalnız ağırlıklar ve hiperparametreler.

`Boltz2.load_from_checkpoint` her süreçte bütün checkpoint'i (iyileştirici durumu dahil) açar, modeli CPU'da
rastgele ilklendirir ve sonra GPU'ya taşır. Burada model doğrudan GPU'da kurulur ve ağırlıklar bellek eşlemeli
(`mmap`) bir `state_dict` dosyasından kopyalanır. Sonuç Lightning yoluyla bayt olarak aynı olmalıdır
(`tests/engine/test_fastload.py`).

Önbellek: `~/kite2_wsl/cache/kite2/boltz2_conf/{state_dict.pt, hparams.pt, receipt.json}`. Makbuz kaynak
checkpoint'in ve önbellek dosyalarının SHA256'sını taşır. Yükleme her seferinde boyut ve değişiklik zamanını
denetler (ucuz); tam SHA256 denetimi `verify_weight_cache` ile toplu koşu başında ve testlerde yapılır.
"""
import hashlib
import inspect
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from kite2.engine.driver import EngineError, InferenceSettings, _predict_args, require_cuda

E_WEIGHT_CACHE = "E_WEIGHT_CACHE"
ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = Path.home() / "kite2_wsl/cache/kite2/boltz2_conf"
# BENCH_F ile aynı ağırlık (Plan 1 Görev 5 kaydı, `artifacts/20261020T182749Z_boltz_env`).
CKPT_SHA256 = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"
FILES = ("state_dict.pt", "hparams.pt")

# KITE2: `boltz.main` dataclass varsayılanlarının sabit kopyası (`boltz/main.py:79-157`); `boltz.main`'i içe
# aktarmak süreç başına ~1 s sürüyor. `driver.model_kwargs` ile eşitliği `tests/engine/test_fastload.py`'de.
_PAIRFORMER_V2 = {"num_blocks": 64, "num_heads": 16, "dropout": 0.0, "activation_checkpointing": False,
                  "offload_to_cpu": False, "v2": True}
_MSA_MODULE = {"msa_s": 64, "msa_blocks": 4, "msa_dropout": 0.0, "z_dropout": 0.0, "use_paired_feature": True,
               "pairwise_head_width": 32, "pairwise_num_heads": 4, "activation_checkpointing": False,
               "offload_to_cpu": False, "subsample_msa": False, "num_subsampled_msa": 1024}
_DIFFUSION_V2 = {"gamma_0": 0.8, "gamma_min": 1.0, "noise_scale": 1.003, "rho": 7, "step_scale": 1.5,
                 "sigma_min": 0.0001, "sigma_max": 160.0, "sigma_data": 16.0, "P_mean": -1.2, "P_std": 1.5,
                 "coordinate_augmentation": True, "alignment_reverse_diff": True, "synchronize_sigmas": True}
_STEERING = {"fk_steering": False, "num_particles": 3, "fk_lambda": 4.0, "fk_resampling_interval": 3,
             "physical_guidance_update": False, "contact_guidance_update": True, "num_gd_steps": 20}


def fast_model_kwargs(settings: InferenceSettings, use_kernels: bool) -> dict:
    """`driver.model_kwargs` ile aynı sözlük, `boltz.main` içe aktarılmadan."""
    return {
        "predict_args": _predict_args(settings),
        "diffusion_process_args": dict(_DIFFUSION_V2, step_scale=settings.step_scale),
        "ema": False,
        "use_kernels": use_kernels,
        "pairformer_args": dict(_PAIRFORMER_V2),
        "msa_args": dict(_MSA_MODULE),
        "steering_args": dict(_STEERING),
    }


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def build_weight_cache(ckpt: Path, out: Path = CACHE_DIR) -> dict:
    """Checkpoint'ten `state_dict` ve hiperparametreleri ayrı dosyalara yazar; makbuzu döndürür."""
    ckpt = Path(ckpt)
    ckpt_sha = _sha256(ckpt)
    if ckpt_sha != CKPT_SHA256:
        raise EngineError(f"{E_WEIGHT_CACHE}: beklenmeyen checkpoint {ckpt_sha}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data = torch.load(ckpt, map_location="cpu", weights_only=False)  # güvenilir, SHA256'sı doğrulanmış dosya
    state = data["state_dict"]
    torch.save(state, out / "state_dict.pt")
    torch.save(data["hyper_parameters"], out / "hparams.pt")
    receipt = {
        "source_checkpoint": str(ckpt),
        "source_checkpoint_sha256": ckpt_sha,
        "tensors": len(state),
        "dtypes": sorted({str(v.dtype) for v in state.values()}),
        "files": {},
    }
    for name in FILES:
        p = out / name
        st = p.stat()
        receipt["files"][name] = {"sha256": _sha256(p), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    return receipt


def _receipt(cache_dir: Path) -> dict:
    try:
        return json.loads((Path(cache_dir) / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise EngineError(f"{E_WEIGHT_CACHE}: makbuz okunamadı: {e}") from e


def check_weight_cache(cache_dir: Path = CACHE_DIR) -> dict:
    """Ucuz denetim: her dosyanın boyutu ve değişiklik zamanı makbuzla aynı."""
    receipt = _receipt(cache_dir)
    for name in FILES:
        p = Path(cache_dir) / name
        rec = receipt["files"][name]
        if not p.is_file():
            raise EngineError(f"{E_WEIGHT_CACHE}: eksik {name}")
        st = p.stat()
        if (st.st_size, st.st_mtime_ns) != (rec["bytes"], rec["mtime_ns"]):
            raise EngineError(f"{E_WEIGHT_CACHE}: değişmiş {name}")
    return receipt


def verify_weight_cache(cache_dir: Path = CACHE_DIR) -> dict:
    """Tam denetim: ucuz denetim ve her dosyanın SHA256'sı."""
    receipt = check_weight_cache(cache_dir)
    for name in FILES:
        if _sha256(Path(cache_dir) / name) != receipt["files"][name]["sha256"]:
            raise EngineError(f"{E_WEIGHT_CACHE}: SHA256 farklı {name}")
    return receipt


CU13_LIBS = ("libnvrtc.so.13", "libcublas.so.13", "libcublasLt.so.13")
# Triton çekirdek başlatıcısını derlemek için C derleyicisi ister; WSL'de gcc yok (Plan 3 Görev 3,
# `tools/wsl/setup_zigcc.sh`).
KERNEL_CC = Path.home() / "kite2_wsl/bin/zig-0.15.2/zigcc"


def kernel_env() -> None:
    """KITE2: `use_kernels=True` için ortam: CUDA 13 kitaplıkları önceden yüklenir, `CC` tanımlı değilse
    `zig cc` sarmalayıcısı."""
    import os

    preload_cu13_libs()
    if "CC" not in os.environ:
        if not KERNEL_CC.is_file():
            raise EngineError(f"{E_WEIGHT_CACHE}: çekirdekler için C derleyicisi yok ({KERNEL_CC})")
        os.environ["CC"] = str(KERNEL_CC)


def preload_cu13_libs() -> None:
    """KITE2: cuEquivariance çekirdekleri (Görev 10) için. torch 2.14.1+cu130 CUDA 13 kitaplıklarını
    `site-packages/nvidia/cu13/lib` altına koyar ve gerektiğinde yükler; `libcue_ops.so` ise `libnvrtc.so.13`'ü
    kendi aradığı yolda bulamaz. Kitaplıklar küresel olarak önceden yüklenir. Yalnız `use_kernels=True` iken."""
    import ctypes
    import os
    import sysconfig

    lib = os.path.join(sysconfig.get_paths()["purelib"], "nvidia/cu13/lib")
    for name in CU13_LIBS:
        path = os.path.join(lib, name)
        if not os.path.isfile(path):
            raise EngineError(f"{E_WEIGHT_CACHE}: çekirdek kitaplığı yok {path}")
        ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


@contextmanager
def _skip_trunc_normal_init():
    """KITE2: kurulumda Boltz'un CPU'da scipy `truncnorm` ile yaptığı ilklendirmeyi atlar
    (`boltz/model/layers/initialize.py:47-58`; 9PSQ ölçümünde kurulumun ~9,3 s'si). Bu ağırlıkların hepsi hemen
    ardından `load_state_dict(strict=True)` ile ezilir; bayt eşdeğerliği `tests/engine/test_fastload.py`'de."""
    from boltz.model.layers import initialize

    original = initialize.trunc_normal_init_
    initialize.trunc_normal_init_ = lambda weights, scale=1.0, fan="fan_in": None
    try:
        yield
    finally:
        initialize.trunc_normal_init_ = original


def resolve_cache(weights_cache: str = "", weights_sha256: str = "") -> Path:
    """Plan 5: yapılandırmanın ağırlık önbelleği; boşsa Boltz-2 ağırlığı (`CACHE_DIR`).

    Verilmişse `state_dict.pt`'nin SHA256'sı yapılandırmadakiyle karşılaştırılır; uyuşmazsa model yüklenmez.
    Göreli yol depo köküne göredir (`ranker.resolve` ile aynı kural)."""
    if not weights_cache:
        return CACHE_DIR
    p = Path(weights_cache)
    if not p.is_absolute():
        p = ROOT / p
    state = p / "state_dict.pt"
    if not state.is_file():
        raise EngineError(f"{E_WEIGHT_CACHE}: eksik {state}")
    got = _sha256(state)
    if got != weights_sha256:
        raise EngineError(f"{E_WEIGHT_CACHE}: ağırlık SHA256 {got} != yapılandırma {weights_sha256}")
    return p


def load_fast(cache_dir: Path = CACHE_DIR, use_kernels: bool = False,
              settings: InferenceSettings = InferenceSettings()):
    """`driver.load_model` ile aynı model; doğrudan GPU'da kurulur, ağırlıklar mmap ile kopyalanır."""
    from boltz.model.models.boltz2 import Boltz2

    require_cuda()
    if use_kernels:
        kernel_env()
    cache_dir = Path(cache_dir)
    check_weight_cache(cache_dir)
    hparams = torch.load(cache_dir / "hparams.pt", map_location="cpu", weights_only=False)  # kendi önbelleğimiz
    hparams.update(fast_model_kwargs(settings, use_kernels))
    # Lightning `_load_state` gibi: kurucu **kwargs almıyorsa imzada olmayan anahtarlar atılır.
    params = inspect.signature(Boltz2.__init__).parameters
    if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        hparams = {k: v for k, v in hparams.items() if k in params}
    with torch.device("cuda"), _skip_trunc_normal_init():
        model = Boltz2(**hparams)
    state = torch.load(cache_dir / "state_dict.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.setup("predict")
    return model
