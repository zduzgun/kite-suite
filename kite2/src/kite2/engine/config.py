"""Motor yapılandırması. Her alan geliştirme diliminde seçilir (`# DEV_TUNED`); varsayılanlar kaynak değerleridir."""
import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from kite2.engine.driver import EngineError, InferenceSettings

E_CONFIG = "E_CONFIG"
MODES = ("inpaint", "free_kabsch")
GUIDANCE = ("none", "chiral", "physical")
REFINE = ("none", "clash")
RANK_BY = ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt")
RESCORE = ("none", "chemplp_flip", "learned")
RANKER_FIELDS = ("ranker_model", "ranker_sha256")
WEIGHTS_FIELDS = ("weights_cache", "weights_sha256")
MATMUL = ("highest", "high")  # torch.set_float32_matmul_precision: "high" fp32 matmul'ları TF32 tensör çekirdeğinde koşar
OMIT_WHEN = {"matmul_precision": "highest"}  # varsayılan değerdeyken config_sha'ya girmeyen alanlar
SPEED_FIELDS = ("skip_confidence",) + tuple(OMIT_WHEN)  # hız (23.11.2026); kapalıyken/varsayılandayken özete girmez
OPTIONAL_FIELDS = RANKER_FIELDS + WEIGHTS_FIELDS + SPEED_FIELDS
HEX = "0123456789abcdef"


def _hex64(value: str) -> bool:
    return len(value) == 64 and not set(value) - set(HEX)


@dataclass(frozen=True)
class EngineConfig:
    mode: str = "inpaint"  # DEV_TUNED: mode
    # Kırpma: kaynak `AffinityCropper` değerleri (`boltz/data/crop/affinity.py:16-17`,
    # `boltz/data/module/inferencev2.py:240-244`).
    crop_neighborhood: int = 10  # DEV_TUNED: crop_neighborhood
    crop_max_tokens: int = 256  # DEV_TUNED: crop_max_tokens
    crop_max_tokens_protein: int = 200  # DEV_TUNED: crop_max_tokens_protein
    crop_max_atoms: int = 2048  # DEV_TUNED: crop_max_atoms
    pocket_condition: bool = False  # DEV_TUNED: pocket_condition
    # Çıkarım: Boltz-2 CLI varsayılanları (`boltz/main.py:852-888`).
    recycling_steps: int = 3  # DEV_TUNED: recycling_steps
    sampling_steps: int = 200  # DEV_TUNED: sampling_steps
    diffusion_samples: int = 1  # DEV_TUNED: diffusion_samples
    max_parallel_samples: int = 5  # DEV_TUNED: max_parallel_samples
    step_scale: float = 1.5  # DEV_TUNED: step_scale
    guidance: str = "none"  # DEV_TUNED: guidance
    rank_by: str = "confidence_score"  # DEV_TUNED: rank_by
    refine: str = "none"  # DEV_TUNED: refine (Plan 3 Görev 2)
    use_kernels: bool = False  # DEV_TUNED: use_kernels (Plan 3 Görev 3)
    # "chemplp_flip": Plan 3B F2c (ChemPLP cilası + ters çevirme adayları, seçilene çakışma gidericisi).
    # "learned": Plan 4 öğrenilmiş sıralayıcı (aynı F2c havuzu, seçimi model yapar; `kite2.engine.ranker`).
    rescore: str = "none"  # DEV_TUNED: rescore (Plan 3B, Plan 4)
    # Plan 4: yalnız rescore="learned" ile; model demeti (depo köküne göre yol) ve SHA256'sı. Boşken config_sha'ya
    # girmez (eski yapılandırmaların özeti ve `poses.sdf` dosyaları değişmesin).
    ranker_model: str = ""  # DEV_TUNED: ranker_model (Plan 4 Görev 5)
    ranker_sha256: str = ""  # DEV_TUNED: ranker_sha256 (Plan 4 Görev 5)
    # Plan 5: ince ayarlı ağırlık önbelleği (`fastload` biçimi: state_dict.pt, hparams.pt, receipt.json; depo
    # köküne göre yol) ve `state_dict.pt`'nin SHA256'sı. İkisi birlikte verilir; boşken Boltz-2 ağırlığı
    # kullanılır ve `config_sha`'ya girmez (eski yapılandırmaların özeti ve `poses.sdf` dosyaları değişmesin).
    weights_cache: str = ""  # DEV_TUNED: weights_cache (Plan 5 Görev 2)
    weights_sha256: str = ""  # DEV_TUNED: weights_sha256 (Plan 5 Görev 2)
    # Hız (23.11.2026): güven modülü çalıştırılmaz. `rescore="chemplp_flip"` ile son poz bütün adaylar arasında en iyi
    # ChemPLP puanıdır (`rerank.chemplp_flip`), güven sırası seçimi etkilemez; yalnız adayların cila sırası (ve
    # çıktı özelliklerindeki güven alanları) değişir. Varsayılan (False) `config_sha`'ya girmez.
    skip_confidence: bool = False  # DEV_TUNED: skip_confidence
    # Hız (TF32 ön kaydı, 23.11.2026): "high" iken yalnız `driver.predict` süresince fp32 matmul'lar TF32 çalışır
    # (difüzyon ağı; gövde bf16 autocast altında zaten tensör çekirdeğinde). Sayısal sonuç değişir. Varsayılan
    # "highest" PyTorch varsayılanıdır, hiçbir şeyi değiştirmez ve `config_sha`'ya girmez.
    matmul_precision: str = "highest"  # DEV_TUNED: matmul_precision

    def __post_init__(self):
        if self.skip_confidence and self.rescore != "chemplp_flip":
            raise EngineError(f"{E_CONFIG}: skip_confidence yalnız rescore=chemplp_flip ile")
        if self.matmul_precision not in MATMUL:
            raise EngineError(f"{E_CONFIG}: matmul_precision {self.matmul_precision}")
        if self.rescore not in RESCORE:
            raise EngineError(f"{E_CONFIG}: rescore {self.rescore}")
        if self.rescore == "learned":
            if not self.ranker_model or not _hex64(self.ranker_sha256):
                raise EngineError(f"{E_CONFIG}: rescore=learned ranker_model ve 64 haneli ranker_sha256 ister")
        elif self.ranker_model or self.ranker_sha256:
            raise EngineError(f"{E_CONFIG}: ranker_model yalnız rescore=learned ile")
        if bool(self.weights_cache) != bool(self.weights_sha256):
            raise EngineError(f"{E_CONFIG}: weights_cache ve weights_sha256 birlikte verilir")
        if self.weights_sha256 and not _hex64(self.weights_sha256):
            raise EngineError(f"{E_CONFIG}: weights_sha256 64 haneli onaltılık olmalı")
        if self.mode not in MODES:
            raise EngineError(f"{E_CONFIG}: mode {self.mode}")
        if self.guidance not in GUIDANCE:
            raise EngineError(f"{E_CONFIG}: guidance {self.guidance}")
        if self.refine not in REFINE:
            raise EngineError(f"{E_CONFIG}: refine {self.refine}")
        if self.rank_by not in RANK_BY:
            raise EngineError(f"{E_CONFIG}: rank_by {self.rank_by}")
        ints = (self.crop_neighborhood, self.crop_max_tokens, self.crop_max_tokens_protein, self.crop_max_atoms,
                self.sampling_steps, self.diffusion_samples, self.max_parallel_samples)
        if min(ints) < 1 or self.recycling_steps < 0 or not self.step_scale > 0:
            raise EngineError(f"{E_CONFIG}: geçersiz sayı")

    def inference_settings(self) -> InferenceSettings:
        return InferenceSettings(recycling_steps=self.recycling_steps, sampling_steps=self.sampling_steps,
                                 diffusion_samples=self.diffusion_samples,
                                 max_parallel_samples=self.max_parallel_samples, step_scale=self.step_scale)


def load_config(path: Path) -> EngineConfig:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise EngineError(f"{E_CONFIG}: {path}: {e}") from e
    known = {f.name for f in fields(EngineConfig)}
    unknown = sorted(set(doc) - known)
    if unknown:
        raise EngineError(f"{E_CONFIG}: bilinmeyen alan {unknown}")
    return EngineConfig(**doc)


def config_sha(cfg: EngineConfig) -> str:
    doc = asdict(cfg)
    for k in OPTIONAL_FIELDS:  # Plan 4, 5 ve hız alanları boşken/kapalıyken/varsayılandayken eski özetler aynı kalır
        if (doc[k] == OMIT_WHEN[k]) if k in OMIT_WHEN else not doc[k]:
            del doc[k]
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
