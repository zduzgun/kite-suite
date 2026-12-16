"""Plan 5 Görev 2: sabit reseptör koşulunda difüzyon modülünün ince ayarı (boltz_venv; GPU gerekir).

Kaynak Boltz-2'nin eğitim yolu (`docs/BOLTZ_NOTES.md` bölüm 8) temel alınır; kaynak dosyalar değiştirilmez.
Hiperparametreler checkpoint'ten okunur (`hparams.pt` -> `training_args`, `diffusion_loss_args`,
`diffusion_process_args`); yalnız aşağıdaki sapmalar KITE2'ye özgüdür.

`# SOURCE_GAP` (DESIGN bölüm 9'a yazılır):
 1. Parametre seçimi: yalnız `structure_module` eğitilir; gövde, güven ve afinite donuk. Kaynakta iki kip vardır
    (`structure_prediction_training` true: her şey; false: yalnız güven başlığı), ikisi de bu değildir.
 2. Çerçeve ve artırım (yalnız T1): `center_random_augmentation` yerine sabit atomların ortalamasına merkezleme,
    rastgele döndürme ve öteleme yok. Çıkarımda `fixed_mask` verildiğinde örnekleyici de böyle davranır
    (`src/kite2/engine/sampler.py`); eğitimi çıkarımın gördüğü koşula taşır.
 3. Kayıp maskesi: ağırlıklı MSE yalnız ligand atomlarında (kaynakta çözülmüş bütün atomlarda). Hizalama yalnız
    sabit atomlarda (kaynakta çözülmüş bütün atomlarda), çıkarımdaki `align_x0` ile aynı.
 4. Simetri: hedefin bütün simetri eşleşmeleri arasından kaybı en küçük olan alınır (`ft_data.py` saklar).
    Sabit bir eşleşme seçmek simetrik gruplarda fiziksel olarak aynı pozu cezalandırır.
 5. EMA: `boltz/model/optim/ema.py` Lightning geri çağrısıdır; aynı matematik (decay 0,999, ısınma
    `min(decay, (1+adım)/(10+adım))`) burada Trainer'sız uygulanır.
 6. Gradyan kırpma: global norm 10,0. Boltz eğitim yapılandırması paket anlık görüntüsünde yok; değer AF3 ve
    Boltz-1 yapılandırmasından anımsanan değerdir ve kaynaktan DOĞRULANMADI.
 7. `--freeze-massive` (varsayılan kapalı, B4 tanı 2 nedensellik sınaması): `s`'in kanal 259 ve 601'ini okuyan ağırlıklar
    donar. `docs/DESIGN.md` bölüm 9'a yazıldı; yanında `single_conditioner`'ın gradyan almaması (etkinleştirme kontrol
    noktası yolu) kaydı var.

ÇERÇEVE (Plan 5 Görev 2 duman koşusunda bulunan hata): reseptör koordinatları `feats.fixed_coords`'tan alınır,
`batch["coords"]`'tan DEĞİL. Öznitelikleyici `batch["coords"]`'u kaydırır (ölçüm, 5 kompleks: sabit atomlarda
22 ile 82 Å fark, kristal ligand reseptörden 11 ile 65 Å uzakta kalır); `fixed_coords` ise çıkarımda örnekleyicinin
kullandığı reseptör çerçevesidir ve hedefler (kristal koordinatlar) bu çerçevededir. `check_frame` her adımda
ligand ile reseptör arasındaki uzaklığı denetler; tutarsızsa kompleks atlanır ve sayılır.

İki formülasyon (Plan 5, önceden yazıldı; pilotta karşılaştırılır, eşitlikte T1):
  T1  çıkarımla eşleşen: bütün atomlar `x + sigma * z` ile gürültülenir (çıkarımda sabit atomlar her adımda
      aynı biçimde yazılır), çerçeve sabit, artırım yok.
  T2  temiz reseptör: yalnız ligand gürültülenir, sabit atomlar gürültüsüz.

  ft_train.py --ids IDS --cases CASES --cache CACHE --targets targets.npz --out ARTIFACT --work WORK
Çıktı: `--out` (küçük: rapor, günlük), `--work` altında `weights/` (2 GB; `fastload` biçimi).

KONTROL NOKTASI VE DEVAM (MN5'te SLURM süre sınırı ve kesinti için): `--ckpt-every N` her N adımda
`WORK/ckpt/last.pt` yazar (eğitilen parametreler, AdamW, zamanlayıcı, EMA, adım, karıştırma sırası, numpy ve
torch RNG durumları, günlük; yaklaşık 4,5 GB, atomik yazım). SIGTERM ya da SIGUSR1 (SLURM `--signal`) ve
`--max-minutes` aşımı: kontrol noktası yazılır, çıkış kodu 75 (yeniden kuyruğa alınabilir). `--resume` varsa
oradan sürer; imza (formülasyon, çokluk, lr, ısınma, tohum, EMA, kimlik listesi, hedefler, başlangıç
ağırlığı) değişmişse reddeder. Kontrol noktası yoksa `--resume` baştan başlar (SLURM betiği hep verebilir).
"""
import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

FORMULATIONS = ("T1", "T2")
CONFIG = ROOT / "configs/kite2_v1.json"
DEFAULT_SEED = 20261201
GRAD_CLIP = 10.0  # SOURCE_GAP 6: kaynaktan doğrulanmadı
MASSIVE_CHANNELS = (259, 601)  # `s` (768) içinde taban Boltz-2 ağırlıklarında aykırı kanallar (TANI2.md bölüm 4)
FRAME_MIN = 1.0  # Å: ligand-reseptör en küçük uzaklığı bunun altındaysa çarpışma, çerçeve yanlış
FRAME_MAX = 6.0  # Å: üstündeyse ligand reseptörden kopuk, çerçeve yanlış
CKPT_VERSION = 1
EXIT_REQUEUE = 75  # EX_TEMPFAIL: kontrol noktası yazıldı, iş yarım; aynı komut `--resume` ile sürer


class FrameError(RuntimeError):
    """Ligand hedefi ile reseptör aynı çerçevede değil."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class EMA:
    """`boltz/model/optim/ema.py` ile aynı matematik, Lightning'siz."""

    def __init__(self, params, decay: float = 0.999, device=None):
        """`device`: gölge kopyanın aygıtı (boşsa parametreninki). 8 GB dizüstü GPU'da "cpu": kopya GPU'ya sığmıyor."""
        self.decay = decay
        self.step = 0
        self.shadow = [p.detach().clone().float().to(device or p.device) for p in params]

    def update(self, params):
        self.step += 1
        d = min(self.decay, (1 + self.step) / (10 + self.step))
        with torch.no_grad():
            for s, p in zip(self.shadow, params):
                s.mul_(d).add_(p.detach().to(s.device, torch.float32), alpha=1 - d)

    def copy_to(self, params):
        with torch.no_grad():
            for s, p in zip(self.shadow, params):
                p.copy_(s.to(p.dtype))


def trainable_parameters(model):
    """SOURCE_GAP 1: yalnız difüzyon modülü. Gövde, güven ve afinite donuk."""
    for p in model.parameters():
        p.requires_grad_(False)
    named = []
    for n, p in model.structure_module.named_parameters():
        p.requires_grad_(True)
        named.append((f"structure_module.{n}", p))
    if not named:
        raise RuntimeError("eğitilecek parametre yok")
    return named


def massive_masks(named) -> list:
    """`--freeze-massive` (SOURCE_GAP 7, B4 tanı 2 varsayımı H*): `s`'in büyük kanallarını (259, 601) okuyan ağırlıklar.
    Dönüş: [(ad, parametre, maske)]. Kapsam yalnız token dönüştürücü ve `s_to_a_linear`: `adaln.s_norm.weight` ve
    `s_to_a_linear.0` (LayerNorm ağırlık ve bias) bu kanal ÖĞELERİ; `adaln.s_scale.weight`, `adaln.s_bias.weight`,
    ham `s`'i okuyan geçitler (`output_projection_linear.weight`, `transition.output_projection.0.weight`) ve
    `s_to_a_linear.1.weight` bu kanal SÜTUNLARI (girdi kanalı)."""
    out = []
    for n, p in named:
        s = n.replace("structure_module.score_model.", "")
        if not s.startswith(("token_transformer.layers.", "s_to_a_linear.")):
            continue
        m = None
        if s.endswith("adaln.s_norm.weight") or s.startswith(("s_to_a_linear.0.weight", "s_to_a_linear.0.bias")):
            m = torch.zeros_like(p, dtype=torch.bool)
            m[list(MASSIVE_CHANNELS)] = True
        elif s.endswith(("adaln.s_scale.weight", "adaln.s_bias.weight", "output_projection_linear.weight",
                         "transition.output_projection.0.weight", "s_to_a_linear.1.weight")):
            m = torch.zeros_like(p, dtype=torch.bool)
            m[:, list(MASSIVE_CHANNELS)] = True
        if m is not None:
            out.append((n, p, m))
    return out


def center_on_fixed(coords: torch.Tensor, fixed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """SOURCE_GAP 2: çerçeve sabit atomların ortalamasına merkezlenir (çıkarımla aynı).
    Dönüş: (merkezlenmiş koordinatlar, çıkarılan ortalama)."""
    w = fixed.float().unsqueeze(-1)
    mean = (coords * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp(min=1.0)
    return coords - mean, mean


def training_coords(fixed_coords: torch.Tensor, fixed: torch.Tensor, lig_idx: torch.Tensor,
                    target0: torch.Tensor) -> torch.Tensor:
    """Gerçek koordinatlar (1, M, 3): sabit atomlar `feats.fixed_coords` (reseptör çerçevesi), ligand kristal
    hedefin ilk simetri eşleşmesi, diğer atomlar (dolgu) sıfır. `batch["coords"]` KULLANILMAZ (modül belgesi)."""
    coords = fixed_coords.float().clone()
    coords[:, ~fixed[0], :] = 0.0
    coords[:, lig_idx, :] = target0.unsqueeze(0).to(coords)
    return coords


def check_frame(fixed_coords: torch.Tensor, fixed: torch.Tensor, targets: torch.Tensor,
                lo: float = FRAME_MIN, hi: float = FRAME_MAX) -> float:
    """Hedef ligandın (bütün simetri eşleşmeleri) sabit reseptör atomlarına en küçük uzaklığı [lo, hi] içinde mi?
    Yanlış çerçevede ligand ya reseptörün içine girer ya da ondan onlarca Å uzakta kalır. Uzaklığı döndürür."""
    rec = fixed_coords[0][fixed[0]].float()
    worst = None
    for s in range(targets.shape[0]):  # her simetri eşleşmesi ayrı denetlenir (gerçek veride hepsi aynı kümedir)
        d = float(torch.cdist(targets[s].to(rec), rec).min())
        if not lo <= d <= hi:
            raise FrameError(f"E_FRAME: ligand-reseptör en küçük uzaklık {d:.2f} Å (eşleşme {s}), "
                             f"beklenen [{lo}, {hi}]")
        worst = d if worst is None else min(worst, d)
    return worst


def ligand_loss(denoised: torch.Tensor, coords: torch.Tensor, targets: torch.Tensor,
                lig_idx: torch.Tensor, fixed: torch.Tensor, sigma: torch.Tensor, sigma_data: float,
                reduce: bool = True):
    """SOURCE_GAP 3 ve 4: hizalama yalnız sabit atomlarda, MSE yalnız ligandda, simetrilerin en küçüğü.

    Her simetri eşleşmesi için gerçek koordinatlar ayrı kurulur ve tahmine hizalanır; hizalamayı yalnız sabit
    atomlar belirlediği için dönüşüm eşleşmeden bağımsızdır, ligand hedefi onunla taşınır.
    `targets`: (n_sym, n_lig, 3), `denoised` ve `coords`: (B, M, 3) aynı çerçevede.
    `reduce` false ise (örnek başına ağırlıksız MSE, ağırlıklı kayıp) döner: değerlendirme için."""
    from boltz.model.loss.diffusionv2 import weighted_rigid_align

    w = fixed.float()
    pred = denoised[:, lig_idx, :]
    best = None
    for s in range(targets.shape[0]):
        true_s = coords.detach().clone()
        true_s[:, lig_idx, :] = targets[s].unsqueeze(0).to(true_s)
        aligned = weighted_rigid_align(true_s.float(), denoised.float().detach(), w, mask=w).to(denoised)
        mse = ((pred - aligned[:, lig_idx, :]) ** 2).sum(dim=-1).mean(dim=-1)  # (B,)
        best = mse if best is None else torch.minimum(best, mse)
    weight = (sigma ** 2 + sigma_data ** 2) / ((sigma * sigma_data) ** 2)
    if not reduce:
        return best, best * weight
    return (best * weight).mean()


class Batcher:
    """Bir kompleksin eğitim adımı: önbellekten koşullama, hedefle gerçek koordinatlar, gürültü ve kayıp."""

    def __init__(self, model, cfg, canon, mol_dir: Path, cache: Path, targets: dict, formulation: str):
        import ft_cache as fc
        self.model, self.cfg, self.canon, self.mol_dir = model, cfg, canon, mol_dir
        self.cache, self.targets, self.formulation = cache, targets, formulation
        self.fc = fc
        self.module = model.structure_module
        self.sigma_data = float(self.module.sigma_data)

    def inputs(self, pid: str, cases: Path) -> dict:
        """Bir kompleksin gürültüsüz girdileri: koşullama, merkezlenmiş gerçek koordinatlar ve hedefler."""
        from kite2.engine import driver
        _, feats = self.fc.build_feats(Path(cases) / pid, self.cfg, self.canon, self.mol_dir)
        batch = driver.to_device(feats.batch)
        stored = torch.load(self.fc.cache_path(self.cache, pid), map_location="cuda", weights_only=True)
        fixed = feats.fixed_mask.cuda()  # (1, M)
        fixed_coords = feats.fixed_coords.cuda()  # (1, M, 3) reseptör çerçevesi
        lig_idx = torch.as_tensor(np.asarray(feats.query_atoms), device="cuda", dtype=torch.long)
        tgt = torch.as_tensor(self.targets[pid], device="cuda", dtype=torch.float32)  # (n_sym, n_lig, 3)
        dist = check_frame(fixed_coords, fixed, tgt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rel = self.model.rel_pos(batch)
            q, c, to_keys, aeb, adb, ttb = self.model.diffusion_conditioning(
                s_trunk=stored["s_trunk"], z_trunk=stored["z_trunk"],
                relative_position_encoding=rel, feats=batch)
        cond = {"q": q, "c": c, "to_keys": to_keys, "atom_enc_bias": aeb,
                "atom_dec_bias": adb, "token_trans_bias": ttb}
        coords = training_coords(fixed_coords, fixed, lig_idx, tgt[0])
        coords, mean = center_on_fixed(coords, fixed)
        return dict(batch=batch, stored=stored, cond=cond, fixed=fixed, lig_idx=lig_idx, coords=coords,
                    tgt=tgt - mean[0], frame_dist=dist)

    def noise(self, inp: dict, sigma: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Formülasyona göre gürültülü koordinatlar; `sigma` (m,), `noise` (m, M, 3)."""
        coords_m = inp["coords"].repeat_interleave(sigma.shape[0], 0)
        ps = sigma.view(-1, 1, 1)
        if self.formulation == "T1":
            return coords_m + ps * noise
        noised = coords_m.clone()  # T2: reseptör gürültüsüz
        lig = inp["lig_idx"]
        noised[:, lig, :] = coords_m[:, lig, :] + ps * noise[:, lig, :]
        return noised

    def denoise(self, inp: dict, noised: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.module.preconditioned_network_forward(
                noised, sigma,
                network_condition_kwargs=dict(s_inputs=inp["stored"]["s_inputs"], s_trunk=inp["stored"]["s_trunk"],
                                              feats=inp["batch"], multiplicity=sigma.shape[0],
                                              diffusion_conditioning=inp["cond"]))

    def step(self, pid: str, cases: Path, gen: torch.Generator, multiplicity: int):
        inp = self.inputs(pid, cases)
        m = multiplicity
        sigma = (self.sigma_data * (self.module.P_mean + self.module.P_std
                                    * torch.randn((m,), device="cuda", generator=gen)).exp())
        noise = torch.randn((m,) + tuple(inp["coords"].shape[1:]), device="cuda", generator=gen)
        denoised = self.denoise(inp, self.noise(inp, sigma, noise), sigma)
        loss = ligand_loss(denoised.float(), inp["coords"].repeat_interleave(m, 0), inp["tgt"], inp["lig_idx"],
                           inp["fixed"].repeat_interleave(m, 0), sigma, self.sigma_data)
        return loss, dict(n_atom=int(inp["coords"].shape[1]), n_lig=int(inp["lig_idx"].numel()),
                          n_sym=int(inp["tgt"].shape[0]), sigma_median=float(sigma.median()),
                          frame_dist=round(inp["frame_dist"], 3))


def run_signature(**kw) -> dict:
    """Devamda değişmemesi gereken ayarlar. `--steps` imzada değildir: aynı koşu uzatılabilir."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in sorted(kw.items())}


def save_checkpoint(path: Path, *, step: int, named, opt, sched, ema, rng, gen, order, bad_ids, log,
                    signature: dict, resumed_at: list) -> int:
    """Eğitim durumunun tamamı; önce geçici dosyaya, sonra atomik yeniden adlandırma (yarım dosya kalmaz)."""
    state = dict(version=CKPT_VERSION, step=step, signature=signature, resumed_at=list(resumed_at),
                 params={n: p.detach().to("cpu") for n, p in named},
                 opt=opt.state_dict(), sched=sched.state_dict(),
                 ema=None if ema is None else dict(step=ema.step, shadow=[s.to("cpu") for s in ema.shadow]),
                 np_rng=rng.bit_generator.state, gen=gen.get_state(), order=[int(i) for i in order],
                 bad_ids=sorted(bad_ids), log=log, torch_cpu=torch.get_rng_state(),
                 torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)
    return path.stat().st_size


def load_checkpoint(path: Path, *, named, opt, sched, ema, rng, gen, signature: dict) -> dict:
    """Durumu yerinde geri yükler; adım, sıra, atlanan kimlikler, günlük ve devam geçmişini döndürür."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("version") != CKPT_VERSION:
        raise SystemExit(f"E_RESUME: kontrol noktası sürümü {st.get('version')} != {CKPT_VERSION}")
    if st["signature"] != signature:
        diff = {k: (st["signature"].get(k), signature.get(k)) for k in set(st["signature"]) | set(signature)
                if st["signature"].get(k) != signature.get(k)}
        raise SystemExit(f"E_RESUME: imza farklı (kayıtlı, şimdiki): {diff}")
    if sorted(st["params"]) != sorted(n for n, _ in named):
        raise SystemExit("E_RESUME: parametre adları farklı")
    if (ema is None) != (st["ema"] is None):
        raise SystemExit("E_RESUME: EMA durumu farklı")
    with torch.no_grad():
        for n, p in named:
            p.copy_(st["params"][n].to(p))
        if ema is not None:
            ema.step = st["ema"]["step"]
            for s, v in zip(ema.shadow, st["ema"]["shadow"]):
                s.copy_(v.to(s))
    opt.load_state_dict(st["opt"])  # durum parametrenin aygıtına taşınır
    sched.load_state_dict(st["sched"])
    rng.bit_generator.state = st["np_rng"]
    gen.set_state(st["gen"])
    torch.set_rng_state(st["torch_cpu"])
    if st["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda"])
    return dict(step=st["step"], order=list(st["order"]), bad_ids=set(st["bad_ids"]), log=list(st["log"]),
                resumed_at=list(st["resumed_at"]))


def write_log(out: Path, log: list) -> None:
    with (out / "train_log.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for r in log:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class StopRequest:
    """SIGTERM/SIGUSR1 ya da süre sınırı: döngü adım sonunda kontrol noktası yazıp çıkar."""

    def __init__(self, max_minutes: float | None = None):
        self.signal = None
        self.deadline = time.monotonic() + max_minutes * 60 if max_minutes else None

    def __call__(self, signum, frame):
        self.signal = signum

    def reason(self) -> str | None:
        if self.signal is not None:
            return f"sinyal {signal.Signals(self.signal).name}"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "süre sınırı"
        return None


def save_weights(model, out: Path, src_cache: Path) -> dict:
    """`fastload` biçiminde ağırlık önbelleği: state_dict.pt, hparams.pt, receipt.json (SHA256 ve boyut)."""
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    torch.save(state, out / "state_dict.pt")
    shutil.copy2(src_cache / "hparams.pt", out / "hparams.pt")
    files = {}
    for name in ("state_dict.pt", "hparams.pt"):
        p = out / name
        st = p.stat()
        files[name] = dict(sha256=sha256_file(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    receipt = dict(source_checkpoint=str(src_cache), tensors=len(state),
                   dtypes=sorted({str(v.dtype) for v in state.values()}), files=files,
                   kite2_finetune=True)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    return receipt


def main(argv=None) -> int:
    import ft_cache as fc
    import ft_data as fd
    from boltz.data.mol import load_canonicals
    from kite2.engine import fastload
    from kite2.engine.config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True, help="rapor ve günlük (artifacts/<damga>_ft_train)")
    ap.add_argument("--work", required=True, help="ağırlıklar buraya (~/kite2_wsl/work/<damga>_ft_train/weights)")
    ap.add_argument("--init", default=None, help="başlangıç ağırlık önbelleği; boşsa Boltz-2")
    ap.add_argument("--formulation", choices=FORMULATIONS, default="T1")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--multiplicity", type=int, default=4, help="gürültü örneği (kaynak eğitimi 32)")
    ap.add_argument("--lr", type=float, default=None, help="boşsa checkpoint max_lr")
    ap.add_argument("--warmup", type=int, default=None, help="boşsa checkpoint lr_warmup_no_steps")
    ap.add_argument("--no-ema", action="store_true", help="EMA yerine ham ağırlıklar (pilot ızgarasının bir ekseni)")
    ap.add_argument("--ema-device", choices=("cuda", "cpu"), default="cuda",
                    help="EMA gölge kopyası; dizüstünde cpu (8 GB GPU'da kopya sığmıyor)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--skip-spike", type=float, default=0.0,
                    help="gradyan normu bu eşiği aşarsa adım uygulanmaz (0: kapalı). Kırpma büyüklük bilgisini "
                         "silip patolojik örneğin yönünde normal boyda adım attırıyor; B4 tanısına bakın")
    ap.add_argument("--freeze-massive", action="store_true",
                    help="`s` kanal 259 ve 601'i okuyan ağırlıklar donar (gradyan sıfırlanır, her adımdan sonra eski "
                         "değerine döner); B4 tanı 2 nedensellik sınaması, varsayılan kapalı")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ckpt-every", type=int, default=0, help="her N adımda WORK/ckpt/last.pt (0: yalnız durdurmada)")
    ap.add_argument("--resume", action="store_true", help="WORK/ckpt/last.pt varsa oradan sür")
    ap.add_argument("--max-minutes", type=float, default=None, help="aşılınca kontrol noktası ve çıkış 75")
    ap.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
    a = ap.parse_args(argv)

    out, work = Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=a.resume)
    work.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    mol_dir = Path(a.mol_dir)
    ids = [i for i in Path(a.ids).read_text(encoding="utf-8").split()
           if fc.cache_path(Path(a.cache), i).exists()]
    if not ids:
        raise SystemExit("E_NO_CACHE: önbelleği olan kimlik yok")
    targets = fd.load_targets(a.targets)
    ids = [i for i in ids if i in targets]
    if not ids:
        raise SystemExit("E_NO_TARGET: hedefi olan kimlik yok")

    torch.manual_seed(a.seed)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(a.seed)
    canon = load_canonicals(mol_dir)
    src_cache = Path(a.init) if a.init else fastload.CACHE_DIR
    model = fc.load_model(cfg, src_cache)
    named = trainable_parameters(model)
    params = [p for _, p in named]
    n_param = sum(p.numel() for p in params)

    hp = torch.load(fastload.CACHE_DIR / "hparams.pt", map_location="cpu", weights_only=False)
    ta = dict(hp["training_args"])
    lr = a.lr if a.lr is not None else float(ta["max_lr"])
    warmup = a.warmup if a.warmup is not None else int(ta["lr_warmup_no_steps"])
    opt = torch.optim.AdamW(params, lr=lr, betas=(float(ta["adam_beta_1"]), float(ta["adam_beta_2"])),
                            eps=float(ta["adam_eps"]), weight_decay=float(ta["weight_decay"]))
    from boltz.model.optim.scheduler import AlphaFoldLRScheduler
    sched = AlphaFoldLRScheduler(opt, base_lr=0.0, max_lr=lr, warmup_no_steps=warmup,
                                 start_decay_after_n_steps=int(ta["lr_start_decay_after_n_steps"]),
                                 decay_every_n_steps=int(ta["lr_decay_every_n_steps"]),
                                 decay_factor=float(ta["lr_decay_factor"]))
    # --no-ema: EMA kopyası (parametre kadar GPU belleği, ~1,1 GB) hiç ayrılmaz; 8 GB dizüstü GPU'da pay açar.
    ema = None if a.no_ema else EMA(params, decay=float(hp.get("ema_decay", 0.999)), device=a.ema_device)
    batcher = Batcher(model, cfg, canon, mol_dir, Path(a.cache), targets, a.formulation)

    model.train()
    log, t0, order = [], time.perf_counter(), []
    rng = np.random.default_rng(a.seed)
    print(f"eğitilen parametre {n_param / 1e6:.1f} M, vaka {len(ids)}, formülasyon {a.formulation}, "
          f"lr {lr}, ısınma {warmup}, çokluk {a.multiplicity}, kırpma {GRAD_CLIP}", flush=True)
    done = 0
    bad_ids = set()  # çerçeve denetimini geçemeyen kompleksler: bir kez sayılır, sonra atlanır
    ckpt = work / "ckpt" / "last.pt"
    signature = run_signature(formulation=a.formulation, multiplicity=a.multiplicity, lr=lr, warmup=warmup,
                              seed=a.seed, ema=ema is not None, init=src_cache, skip_spike=a.skip_spike,
                              **({"freeze_massive": True} if a.freeze_massive else {}),
                              ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                              targets_sha256=sha256_file(a.targets))
    resumed_at = []
    if a.resume and ckpt.exists():
        st = load_checkpoint(ckpt, named=named, opt=opt, sched=sched, ema=ema, rng=rng, gen=gen,
                             signature=signature)
        done, order, bad_ids, log, resumed_at = st["step"], st["order"], st["bad_ids"], st["log"], st["resumed_at"]
        resumed_at.append(done)
        print(f"devam: {ckpt} adım {done}", flush=True)
    elif a.resume:
        print(f"devam: kontrol noktası yok ({ckpt}), baştan", flush=True)
    frozen, frozen_init = [], []
    if a.freeze_massive:
        frozen = massive_masks(named)
        frozen_init = [p.detach()[m].clone() for _, p, m in frozen]
        n_fz = sum(int(m.sum()) for _, _, m in frozen)
        print(f"donuk (kanal {MASSIVE_CHANNELS}): {len(frozen)} tensör, {n_fz} öğe ({100 * n_fz / n_param:.4f}% parametre)",
              flush=True)
        if not frozen:
            raise SystemExit("E_FREEZE: donacak tensör bulunamadı")
    stop = StopRequest(a.max_minutes)
    for s in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(s, stop)

    def checkpoint(step: int) -> None:
        nbytes = save_checkpoint(ckpt, step=step, named=named, opt=opt, sched=sched, ema=ema, rng=rng, gen=gen,
                                 order=order, bad_ids=bad_ids, log=log, signature=signature,
                                 resumed_at=resumed_at)
        write_log(out, log)
        print(f"kontrol noktası: adım {step}, {nbytes / 1e9:.2f} GB", flush=True)

    while done < a.steps:
        if not order:
            order = list(rng.permutation(len(ids)))
        pid = ids[int(order.pop())]
        if pid in bad_ids:
            continue
        t_step = time.perf_counter()
        try:
            loss, info = batcher.step(pid, Path(a.cases), gen, a.multiplicity)
        except FrameError as e:
            bad_ids.add(pid)
            log.append(dict(step=done + 1, id=pid, frame_error=str(e)))
            print(f"ATLANDI {pid}: {e}", flush=True)
            if len(bad_ids) > max(5, len(ids) // 10):  # tekil kompleks sayısı; tur sayısına bağlı değil
                raise SystemExit("DUR: çerçeve hatası çok sık, veri ya da kod bozuk")
            continue
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log.append(dict(step=done + 1, id=pid, oom=True))
            n_oom = sum(1 for r in log if r.get("oom"))
            if n_oom > max(20, a.steps // 10):  # her adım taşıyorsa döngü sonsuza dek dönmesin
                raise SystemExit(f"DUR: bellek hatası çok sık ({n_oom}); çokluğu düşürün")
            continue
        done += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gfull = None
        if frozen:
            gfull = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))  # donuk öğeler dahil, yalnız günlük için
            for _, p, m in frozen:
                if p.grad is not None:
                    p.grad[m] = 0.0
        gnorm = torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        # Patlayan adımı uygulama: kırpma normu eşiğe indirir ama yönü patolojik örnek belirler, büyüklük
        # bilgisi tamamen silinir. Adım yine sayılır ve takvim ilerler, böylece veri sırası ve lr aynı kalır.
        atlandi = a.skip_spike > 0 and float(gnorm) > a.skip_spike
        if atlandi:
            opt.zero_grad(set_to_none=True)
        else:
            opt.step()
            if frozen:  # AdamW ağırlık sönümü donuk öğeleri de oynatır: eski değere dön
                with torch.no_grad():
                    for (_, p, m), v in zip(frozen, frozen_init):
                        p[m] = v
        sched.step()
        if ema is not None and not atlandi:
            ema.update(params)
        rec = dict(step=done, id=pid, loss=float(loss.detach()), grad_norm=float(gnorm),
                   lr=float(opt.param_groups[0]["lr"]), sec=round(time.perf_counter() - t_step, 3),
                   spike=atlandi, **info)
        if gfull is not None:
            rec["grad_norm_full"] = gfull
        log.append(rec)
        if done % a.log_every == 0 or done == 1:
            print(f"adim {done:5d}  kayip {rec['loss']:10.4f}  grad {rec['grad_norm']:8.2f}  "
                  f"lr {rec['lr']:.2e}  ({time.perf_counter() - t0:.0f} s)", flush=True)
        if not math.isfinite(rec["loss"]):
            print(f"DUR: kayip sonlu degil (adim {done})", flush=True)
            break
        why = stop.reason()
        if why or (a.ckpt_every and done % a.ckpt_every == 0 and done < a.steps):
            checkpoint(done)
        if why:
            print(f"DUR: {why}; adım {done}/{a.steps}, devam için aynı komut --resume ile", flush=True)
            return EXIT_REQUEUE

    if a.ckpt_every:  # EMA ağırlıklara yazılmadan önce: koşu daha sonra --steps artırılıp sürdürülebilir
        checkpoint(done)
    if ema is not None:
        ema.copy_to(params)
    model.eval()
    receipt = save_weights(model, work / "weights", src_cache)
    losses = [r["loss"] for r in log if "loss" in r]
    secs = [r["sec"] for r in log if "sec" in r]
    k = max(1, len(losses) // 5)
    report = dict(formulation=a.formulation, steps_requested=a.steps, steps_done=len(losses),
                  n_cases=len(ids), multiplicity=a.multiplicity, seed=a.seed,
                  trainable_params=n_param, lr=lr, warmup=warmup, grad_clip=GRAD_CLIP,
                  skip_spike=a.skip_spike or None, n_spike=sum(1 for r in log if r.get("spike")),
                  freeze_massive=dict(channels=list(MASSIVE_CHANNELS), tensors=len(frozen),
                                      elements=sum(int(m.sum()) for _, _, m in frozen),
                                      max_abs_change=max([float((p.detach()[m] - v).abs().max())
                                                          for (_, p, m), v in zip(frozen, frozen_init)] or [0.0]))
                  if frozen else None,
                  ema=ema is not None, ema_decay=ema.decay if ema is not None else None,
                  ema_device=a.ema_device if ema is not None else None,
                  seconds_per_step=dict(median=float(np.median(secs)), p90=float(np.percentile(secs, 90)),
                                        n=len(secs)) if secs else None,
                  loss=dict(first_k_median=float(np.median(losses[:k])) if losses else None,
                            last_k_median=float(np.median(losses[-k:])) if losses else None, k=k),
                  n_oom=sum(1 for r in log if r.get("oom")), resumed_at=resumed_at,
                  checkpoint=dict(path=str(ckpt), every=a.ckpt_every) if a.ckpt_every else None,
                  n_frame_error=len(bad_ids), frame_error_ids=sorted(bad_ids)[:50],
                  weights=dict(dir=str(work / "weights"),
                               state_dict_sha256=receipt["files"]["state_dict.pt"]["sha256"]),
                  init=str(src_cache), training_args_source=str(fastload.CACHE_DIR / "hparams.pt"),
                  inputs=dict(ids=str(a.ids), cache=str(a.cache), targets=str(a.targets),
                              targets_sha256=sha256_file(a.targets)),
                  env=dict(script_sha256=sha256_file(__file__), python=platform.python_version(),
                           torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                           gpu_peak_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                           use_kernels=fc.use_kernels(cfg),
                           seconds=round(time.perf_counter() - t0, 1)))
    (out / "train_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    write_log(out, log)
    print(json.dumps({k2: report[k2] for k2 in ("formulation", "steps_done", "loss", "n_oom", "n_frame_error",
                                                "weights")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
