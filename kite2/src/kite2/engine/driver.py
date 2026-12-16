"""Lightning Trainer'sız Boltz-2 sürücüsü.

`boltz predict` ile aynı model kurulumu (`boltz/main.py:1228-1326`) ve aynı tahmin adımı
(`Boltz2.predict_step`, `boltz/model/models/boltz2.py:1057-1130`); Trainer'ın `bf16-mixed` hassasiyeti
`torch.autocast(bfloat16)` ile, tahmin kipi `torch.inference_mode()` ile taklit edilir. Boltz'un veri
kümesindeki sessiz `__getitem__(0)` yedeği (`boltz/data/module/inferencev2.py:236`, `:299`) burada yoktur:
her hata `EngineError` olarak yükselir.
"""
import os
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

# Plan 3B Görev 4 (belirlenimcilik): Boltz potansiyel gradyanları CUDA'da `scatter_reduce(sum)` ile toplanır (atomik
# toplama; sıra koşudan koşuya değişir). Yönlendirme açıkken örnekleme PyTorch belirlenimci kipinde koşar; cuBLAS'ın
# belirlenimci çalışması için çalışma alanı ayarı CUDA başlamadan önce verilir.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

E_NO_CUDA = "E_NO_CUDA"
E_OOM = "E_OOM"
E_FEATURIZE = "E_FEATURIZE"

# Boltz özniteliklerinden cihaza taşınmayanlar (`boltz/data/module/inferencev2.py:421-431`).
HOST_KEYS = ("all_coords", "all_resolved_mask", "crop_to_all_atom_map", "chain_symmetries",
             "amino_acids_symmetries", "ligand_symmetries", "record", "affinity_mw")
# Boltz veri kümesinin sabit öznitelik tohumu (`boltz/data/module/inferencev2.py:272-273`).
FEATURIZER_SEED = 42


class EngineError(RuntimeError):
    """Motor hatası; mesaj `E_<KOD>: ayrıntı` biçimindedir."""

    @property
    def code(self) -> str:
        return str(self).split(":", 1)[0]


@dataclass(frozen=True)
class InferenceSettings:
    """Boltz CLI çıkarım seçenekleri; varsayılanlar Boltz-2 CLI varsayılanları (`boltz/main.py:852-888`)."""
    recycling_steps: int = 3
    sampling_steps: int = 200
    diffusion_samples: int = 1
    max_parallel_samples: int = 5
    step_scale: float = 1.5


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise EngineError(E_NO_CUDA)


def _predict_args(settings: InferenceSettings) -> dict:
    return {
        "recycling_steps": settings.recycling_steps,
        "sampling_steps": settings.sampling_steps,
        "diffusion_samples": settings.diffusion_samples,
        "max_parallel_samples": settings.max_parallel_samples,
        "write_confidence_summary": True,
        "write_full_pae": False,
        "write_full_pde": False,
    }


def model_kwargs(settings: InferenceSettings, use_kernels: bool) -> dict:
    """`boltz predict`'in checkpoint hiperparametrelerini ezdiği argümanlar (`boltz/main.py:1299-1325`)."""
    from boltz.main import Boltz2DiffusionParams, BoltzSteeringParams, MSAModuleArgs, PairformerArgsV2

    diffusion_params = Boltz2DiffusionParams()
    diffusion_params.step_scale = settings.step_scale
    steering_args = BoltzSteeringParams()  # --use_potentials kapalı: fk_steering ve physical_guidance False
    return {
        "predict_args": _predict_args(settings),
        "diffusion_process_args": asdict(diffusion_params),
        "ema": False,
        "use_kernels": use_kernels,
        "pairformer_args": asdict(PairformerArgsV2()),
        "msa_args": asdict(MSAModuleArgs(subsample_msa=False, num_subsampled_msa=1024, use_paired_feature=True)),
        "steering_args": asdict(steering_args),
    }


def load_model(cache: Path, use_kernels: bool = False, settings: InferenceSettings = InferenceSettings()):
    """`Boltz2.load_from_checkpoint` ile `boltz predict`'teki argümanların aynısı; değerlendirme kipinde, GPU'da."""
    from boltz.model.models.boltz2 import Boltz2

    require_cuda()
    model = Boltz2.load_from_checkpoint(Path(cache) / "boltz2_conf.ckpt", strict=True, map_location="cpu",
                                        **model_kwargs(settings, use_kernels))
    model.eval()
    model.setup("predict")
    return model.to("cuda")


def featurize_processed(processed_dir: Path, mol_dir: Path, record_index: int = 0) -> dict:
    """`boltz predict`'in işlediği bir klasörden tek kaydın öznitelikleri (yığın boyu 1, cihazda).

    `PredictionDataset.__getitem__` (`boltz/data/module/inferencev2.py:206-303`) ile aynı adımlar, sessiz
    yedek olmadan. Yalnız sürücü eşdeğerlik testi için; motorun kendi yolu Görev 3 ve 4'tedir.
    """
    from boltz.data import const
    from boltz.data.feature.featurizerv2 import Boltz2Featurizer
    from boltz.data.module.inferencev2 import load_input
    from boltz.data.mol import load_canonicals, load_molecules
    from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
    from boltz.data.types import Manifest

    processed_dir = Path(processed_dir)
    optional = {name: (processed_dir / name if (processed_dir / name).exists() else None)
                for name in ("constraints", "templates", "mols")}
    record_id = f"record[{record_index}]"
    try:
        record = Manifest.load(processed_dir / "manifest.json").records[record_index]
        record_id = record.id
        input_data = load_input(record=record, target_dir=processed_dir / "structures",
                                msa_dir=processed_dir / "msa", constraints_dir=optional["constraints"],
                                template_dir=optional["templates"], extra_mols_dir=optional["mols"])
        tokenized = Boltz2Tokenizer().tokenize(input_data)
        molecules = dict(load_canonicals(mol_dir))
        molecules.update(input_data.extra_mols)
        missing = set(tokenized.tokens["res_name"].tolist()) - set(molecules)
        molecules.update(load_molecules(mol_dir, missing))
        options = record.inference_options
        pocket, contact = (None, None) if options is None else (options.pocket_constraints,
                                                                options.contact_constraints)
        features = Boltz2Featurizer().process(
            tokenized, molecules=molecules, random=np.random.default_rng(FEATURIZER_SEED), training=False,
            max_atoms=None, max_tokens=None, max_seqs=const.max_msa_seqs, pad_to_max_seqs=False,
            single_sequence_prop=0.0, compute_frames=True, inference_pocket_constraints=pocket,
            inference_contact_constraints=contact, compute_constraint_features=True, override_method=None,
            compute_affinity=False)
    except Exception as e:  # noqa: BLE001
        raise EngineError(f"{E_FEATURIZE}: {record_id}: {type(e).__name__}: {e}") from e
    features["record"] = record
    return to_device(collate_one(features))


def collate_one(features: dict) -> dict:
    """Boltz `collate` ile yığın boyu 1 (`boltz/data/module/inferencev2.py:112-154`)."""
    from boltz.data.module.inferencev2 import collate

    return collate([features])


def to_device(batch: dict, device: str = "cuda") -> dict:
    return {k: (v if k in HOST_KEYS else v.to(device)) for k, v in batch.items()}


@contextmanager
def deterministic(enabled: bool):
    """`enabled` iken PyTorch belirlenimci algoritmaları (warn_only: belirlenimci karşılığı olmayan işlem hata
    vermez, uyarı verir); çıkışta önceki ayar geri gelir."""
    prev, prev_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    if enabled:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=prev_warn)


@contextmanager
def matmul_precision(mode: str):
    """`mode == "highest"` (PyTorch varsayılanı) hiçbir şeyi değiştirmez; "high" iken fp32 matmul'lar çıkışa kadar TF32 çalışır,
    çıkışta önceki ayar geri gelir."""
    if mode == "highest":
        yield
        return
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(mode)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prev)


def predict(model, batch: dict, settings: InferenceSettings, seed: int, fixed_coords=None, fixed_mask=None,
            extra_potentials=None, trace: bool = False, steering_override: dict | None = None,
            confidence: bool = True, matmul: str = "highest") -> dict:
    """`Boltz2.predict_step` çıktısı; örnekleme KITE2 örnekleyicisiyle (`sampler.kite_sample`).

    `fixed_mask` verilirse reseptör sabitlenir ve çıktı reseptör çerçevesindedir. Örnekleyici tanıları
    `out["diagnostics"]`. Bellek taşmasında Boltz kaydı atlar; burada `E_OOM` yükselir.
    `confidence=False`: güven modülü çalıştırılmaz (Boltz `confidence_prediction` bayrağı çağrı süresince kapatılır,
    sonra eski değer geri gelir); çıktıda güven alanları (`plddt`, `iptm`, `confidence_score`...) bulunmaz. Örnekleme
    güven modülünden önce biter ve onu hiç kullanmaz, bu yüzden koordinatlar değişmez.
    `matmul="high"`: bu çağrı süresince fp32 matmul'lar TF32 (difüzyon ağı fp32 çalıştığından asıl etkilenen o); sayısal sonuç değişir."""
    from pytorch_lightning import seed_everything

    from kite2.engine import sampler

    model.predict_args = _predict_args(settings)
    model.structure_module.step_scale = settings.step_scale
    diagnostics = {"trace": []} if trace else {}
    seed_everything(seed, verbose=False)
    guided = bool(extra_potentials) or steering_override is not None
    prev_confidence = model.confidence_prediction
    model.confidence_prediction = bool(confidence) and prev_confidence
    try:
        with sampler.install(model, fixed_coords, fixed_mask, extra_potentials, diagnostics,
                             steering_override=steering_override), deterministic(guided), \
                torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16), matmul_precision(matmul):
            out = model.predict_step(batch, 0)
    finally:
        model.confidence_prediction = prev_confidence
    if out.get("exception"):
        raise EngineError(f"{E_OOM}: {batch['record'][0].id}")
    out["diagnostics"] = diagnostics
    return out
