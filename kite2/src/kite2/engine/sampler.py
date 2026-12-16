"""Reseptör sabitleme (inpainting) örnekleyicisi (Plan 2 Görev 5).

`kite_sample`, Boltz-2 2.2.1 `AtomDiffusion.sample` (`boltz/model/modules/diffusionv2.py:295-530`; kaynak
lucidrains/alphafold3-pytorch'tan, MIT) kopyasıdır. Değişiklikler `# KITE2:` ile işaretli:
1. Parçalama `ceil(multiplicity / max_parallel_samples)` (kaynakta `multiplicity % max + 1`, `:383-385`).
2. `fixed_mask` verilirse: rastgele artırım ve `alignment_reverse_diff` kapalı; çerçeve sabit atomların
   ortalamasına merkezli reseptör çerçevesi; başlangıçta ve her adımda gürültü eklendikten sonra sabit atomlar
   `K + sigma * z`; gürültü giderici çıktısı önce bütünüyle, önerdiği sabit atomları `K`'ya oturtan katı
   dönüşümle taşınır (`align_x0`), sonra `x0[sabit] = K` (yönlendirmede sabit atomlar oynamaz); son adımdan
   sonra sabit atomlar tam olarak `K`. Çıktı reseptör çerçevesindedir.
3. `extra_potentials` verilirse varsayılan potansiyel listesine eklenir (örneğin yalnız `ChiralAtomPotential`).
4. Tanı: sabit atomlar için ağın son adımdaki `x0` önerisi ile `K` arasındaki Kabsch RMSD (`fixed_x0_rmsd`).
`fixed_mask` ve `extra_potentials` verilmezse davranış, parçalama dışında kaynakla aynıdır.
"""
from contextlib import contextmanager
from functools import partial
from math import ceil, sqrt

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812


def chiral_potential():
    """Boltz'un fiziksel yönlendirmedeki `ChiralAtomPotential` parametreleri (`potentials.py`
    `get_potentials`, `physical_guidance_update` açıkken)."""
    from boltz.model.potentials.potentials import ChiralAtomPotential

    return ChiralAtomPotential(parameters={"guidance_interval": 1, "guidance_weight": 0.1,
                                           "resampling_weight": 1.0, "buffer": 0.52360})


def _kabsch_rmsd(true_coords: torch.Tensor, pred_coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Örnek başına, maskeli atomlarda `true` `pred`'e hizalandıktan sonra RMSD."""
    from boltz.model.loss.diffusionv2 import weighted_rigid_align

    w = mask.float()
    aligned = weighted_rigid_align(true_coords.float(), pred_coords.float(), w, w)
    sq = ((aligned - pred_coords.float()) ** 2).sum(-1)
    return torch.sqrt((sq * w).sum(-1) / w.sum(-1).clamp(min=1))


def kite_sample(  # noqa: C901, PLR0912, PLR0915
    self,
    atom_mask,
    num_sampling_steps=None,
    multiplicity=1,
    max_parallel_samples=None,
    steering_args=None,
    fixed_coords=None,
    fixed_mask=None,
    extra_potentials=None,
    diagnostics=None,
    align_x0=True,
    steering_override=None,
    **network_condition_kwargs,
):
    from boltz.model.modules.utils import compute_random_augmentation, default
    from boltz.model.loss.diffusionv2 import weighted_rigid_align
    from boltz.model.potentials.potentials import get_potentials

    if steering_override is not None:  # KITE2: yönlendirme seçeneği (Plan 3 Görev 1)
        steering_args = steering_override

    potentials = []  # KITE2: kaynakta yalnız koşullu tanımlanır
    if steering_args is not None and (
        steering_args["fk_steering"]
        or steering_args["physical_guidance_update"]
        or steering_args["contact_guidance_update"]
    ):
        potentials = get_potentials(steering_args, boltz2=True)
    if extra_potentials:  # KITE2
        potentials = list(potentials) + list(extra_potentials)

    if steering_args["fk_steering"]:
        multiplicity = multiplicity * steering_args["num_particles"]
        energy_traj = torch.empty((multiplicity, 0), device=self.device)
        resample_weights = torch.ones(multiplicity, device=self.device).reshape(
            -1, steering_args["num_particles"]
        )
    guided = bool(steering_args["physical_guidance_update"] or steering_args["contact_guidance_update"]
                  or extra_potentials)  # KITE2: ek potansiyel varsa yönlendirme çalışır
    if guided:
        scaled_guidance_update = torch.zeros(
            (multiplicity, *atom_mask.shape[1:], 3),
            dtype=torch.float32,
            device=self.device,
        )
    if max_parallel_samples is None:
        max_parallel_samples = multiplicity

    num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
    atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

    shape = (*atom_mask.shape, 3)

    # KITE2: sabit atomlar, sabit atomların ortalamasına merkezli reseptör çerçevesinde
    inpaint = fixed_mask is not None and bool(fixed_mask.any())
    if inpaint:
        fixed_mask = fixed_mask.to(self.device).bool().repeat_interleave(multiplicity, 0)
        fixed_coords = fixed_coords.to(self.device).float().repeat_interleave(multiplicity, 0)
        center = (fixed_coords * fixed_mask[..., None]).sum(1, keepdim=True) / fixed_mask.sum(
            1, keepdim=True)[..., None]  # SOURCE_GAP: merkez seçimi (sabit atom ortalaması) kaynakta yok
        known = (fixed_coords - center) * fixed_mask[..., None]
        fm = fixed_mask[..., None]

    sigmas = self.sample_schedule(num_sampling_steps)
    gammas = torch.where(sigmas > self.gamma_min, self.gamma_0, 0.0)
    sigmas_and_gammas = list(zip(sigmas[:-1], sigmas[1:], gammas[1:]))
    if self.training and self.step_scale_random is not None:
        step_scale = np.random.choice(self.step_scale_random)
    else:
        step_scale = self.step_scale

    init_sigma = sigmas[0]
    atom_coords = init_sigma * torch.randn(shape, device=self.device)
    if inpaint:  # KITE2
        atom_coords = torch.where(fm, known + atom_coords, atom_coords)
    token_repr = None
    atom_coords_denoised = None

    for step_idx, (sigma_tm, sigma_t, gamma) in enumerate(sigmas_and_gammas):
        if not inpaint:  # KITE2: sabit çerçevede artırım yok
            random_R, random_tr = compute_random_augmentation(
                multiplicity, device=atom_coords.device, dtype=atom_coords.dtype
            )
            atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
            atom_coords = (
                torch.einsum("bmd,bds->bms", atom_coords, random_R) + random_tr
            )
            if atom_coords_denoised is not None:
                atom_coords_denoised -= atom_coords_denoised.mean(dim=-2, keepdims=True)
                atom_coords_denoised = (
                    torch.einsum("bmd,bds->bms", atom_coords_denoised, random_R)
                    + random_tr
                )
            if guided and scaled_guidance_update is not None:
                scaled_guidance_update = torch.einsum(
                    "bmd,bds->bms", scaled_guidance_update, random_R
                )

        sigma_tm, sigma_t, gamma = sigma_tm.item(), sigma_t.item(), gamma.item()

        t_hat = sigma_tm * (1 + gamma)
        steering_t = 1.0 - (step_idx / num_sampling_steps)
        noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
        eps = sqrt(noise_var) * torch.randn(shape, device=self.device)
        atom_coords_noisy = atom_coords + eps
        if inpaint:  # KITE2: sabit atomlar t_hat gürültü düzeyinde bilinen konumdan (SOURCE_GAP: RePaint tarzı)
            z = torch.randn(shape, device=self.device)
            atom_coords_noisy = torch.where(fm, known + t_hat * z, atom_coords_noisy)

        with torch.no_grad():
            atom_coords_denoised = torch.zeros_like(atom_coords_noisy)
            sample_ids = torch.arange(multiplicity).to(atom_coords_noisy.device)
            sample_ids_chunks = sample_ids.chunk(
                ceil(multiplicity / max_parallel_samples)  # KITE2: kaynakta multiplicity % max + 1
            )

            for sample_ids_chunk in sample_ids_chunks:
                atom_coords_denoised_chunk = self.preconditioned_network_forward(
                    atom_coords_noisy[sample_ids_chunk],
                    t_hat,
                    network_condition_kwargs=dict(
                        multiplicity=sample_ids_chunk.numel(),
                        **network_condition_kwargs,
                    ),
                )
                atom_coords_denoised[sample_ids_chunk] = atom_coords_denoised_chunk

            if inpaint:  # KITE2
                if step_idx == len(sigmas_and_gammas) - 1 and diagnostics is not None:
                    diagnostics["fixed_x0_rmsd"] = _kabsch_rmsd(known, atom_coords_denoised, fixed_mask)
                if diagnostics is not None and "trace" in diagnostics:  # isteğe bağlı adım izi
                    n = fixed_mask.sum(1).clamp(min=1)
                    raw = (((atom_coords_denoised - known) ** 2).sum(-1) * fixed_mask).sum(1) / n
                    shift = ((atom_coords_denoised - known) * fm).sum(1) / n[:, None]
                    free = atom_mask.bool() & ~fixed_mask
                    lig = (atom_coords_denoised * free[..., None]).sum(1) / free.sum(1).clamp(min=1)[:, None]
                    diagnostics["trace"].append({
                        "step": step_idx, "t_hat": t_hat,
                        "fixed_x0_raw_rmsd": raw.sqrt().tolist(),
                        "fixed_x0_kabsch_rmsd": _kabsch_rmsd(known, atom_coords_denoised, fixed_mask).tolist(),
                        "fixed_x0_mean_shift": shift.norm(dim=-1).tolist(),
                        "free_x0_centroid_norm": lig.norm(dim=-1).tolist(),
                    })
                # KITE2 (BOLTZ_NOTES bölüm 2 (b)): ağın x0 önerisi bütünüyle, önerdiği sabit atomları bilinen
                # konuma oturtan katı dönüşümle taşınır; ligandın önerilen proteine göre yeri korunur. Sonra
                # sabit atomlar bilinen değere yazılır. Hizalamasız değiştirme ligandı yanlış çerçevede bırakır
                # (Görev 5 bulgusu: orta gürültüde önerilen protein ~10 Å kayık, ligand dışarı itiliyor).
                if align_x0:  # SOURCE_GAP: x0 hizalaması kaynakta yok; Görev 5 ölçümüyle seçildi
                    with torch.autocast("cuda", enabled=False):
                        atom_coords_denoised = weighted_rigid_align(
                            atom_coords_denoised.float(), known, fixed_mask.float(), fixed_mask.float()
                        ).to(atom_coords_denoised)
                atom_coords_denoised = torch.where(fm, known, atom_coords_denoised)

            if steering_args["fk_steering"] and (
                (
                    step_idx % steering_args["fk_resampling_interval"] == 0
                    and noise_var > 0
                )
                or step_idx == num_sampling_steps - 1
            ):
                energy = torch.zeros(multiplicity, device=self.device)
                for potential in potentials:
                    parameters = potential.compute_parameters(steering_t)
                    if parameters["resampling_weight"] > 0:
                        component_energy = potential.compute(
                            atom_coords_denoised,
                            network_condition_kwargs["feats"],
                            parameters,
                        )
                        energy += parameters["resampling_weight"] * component_energy
                energy_traj = torch.cat((energy_traj, energy.unsqueeze(1)), dim=1)

                if step_idx == 0:
                    log_G = -1 * energy
                else:
                    log_G = energy_traj[:, -2] - energy_traj[:, -1]

                if guided and noise_var > 0:
                    ll_difference = (
                        eps**2 - (eps + scaled_guidance_update) ** 2
                    ).sum(dim=(-1, -2)) / (2 * noise_var)
                else:
                    ll_difference = torch.zeros_like(energy)

                resample_weights = F.softmax(
                    (ll_difference + steering_args["fk_lambda"] * log_G).reshape(
                        -1, steering_args["num_particles"]
                    ),
                    dim=1,
                )

            if guided and step_idx < num_sampling_steps - 1:
                guidance_update = torch.zeros_like(atom_coords_denoised)
                for guidance_step in range(steering_args["num_gd_steps"]):
                    energy_gradient = torch.zeros_like(atom_coords_denoised)
                    for potential in potentials:
                        parameters = potential.compute_parameters(steering_t)
                        if (
                            parameters["guidance_weight"] > 0
                            and (guidance_step) % parameters["guidance_interval"]
                            == 0
                        ):
                            energy_gradient += parameters[
                                "guidance_weight"
                            ] * potential.compute_gradient(
                                atom_coords_denoised + guidance_update,
                                network_condition_kwargs["feats"],
                                parameters,
                            )
                    guidance_update -= energy_gradient
                if inpaint:  # KITE2: sabit atomlar yönlendirmeyle kaymaz
                    guidance_update = guidance_update.masked_fill(fm, 0.0)
                atom_coords_denoised += guidance_update
                scaled_guidance_update = (
                    guidance_update
                    * -1
                    * self.step_scale
                    * (sigma_t - t_hat)
                    / t_hat
                )

            if steering_args["fk_steering"] and (
                (
                    step_idx % steering_args["fk_resampling_interval"] == 0
                    and noise_var > 0
                )
                or step_idx == num_sampling_steps - 1
            ):
                resample_indices = (
                    torch.multinomial(
                        resample_weights,
                        resample_weights.shape[1]
                        if step_idx < num_sampling_steps - 1
                        else 1,
                        replacement=True,
                    )
                    + resample_weights.shape[1]
                    * torch.arange(
                        resample_weights.shape[0], device=resample_weights.device
                    ).unsqueeze(-1)
                ).flatten()

                atom_coords = atom_coords[resample_indices]
                atom_coords_noisy = atom_coords_noisy[resample_indices]
                atom_mask = atom_mask[resample_indices]
                if atom_coords_denoised is not None:
                    atom_coords_denoised = atom_coords_denoised[resample_indices]
                energy_traj = energy_traj[resample_indices]
                if guided:
                    scaled_guidance_update = scaled_guidance_update[
                        resample_indices
                    ]
                if token_repr is not None:
                    token_repr = token_repr[resample_indices]
                if inpaint:  # KITE2: sabit tensörler de yeniden örneklenir (satırlar aynı)
                    known, fm, fixed_mask, center = (known[resample_indices], fm[resample_indices],
                                                     fixed_mask[resample_indices], center[resample_indices])

        if self.alignment_reverse_diff and not inpaint:  # KITE2: sabit çerçevede hizalama yok
            with torch.autocast("cuda", enabled=False):
                atom_coords_noisy = weighted_rigid_align(
                    atom_coords_noisy.float(),
                    atom_coords_denoised.float(),
                    atom_mask.float(),
                    atom_mask.float(),
                )

            atom_coords_noisy = atom_coords_noisy.to(atom_coords_denoised)

        denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
        atom_coords_next = (
            atom_coords_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma
        )

        atom_coords = atom_coords_next

    if inpaint:  # KITE2: sabit atomlar tam olarak bilinen konumda; reseptör çerçevesine dönüş
        atom_coords = torch.where(fm, known, atom_coords) + center

    return dict(sample_atom_coords=atom_coords, diff_token_repr=token_repr)


def physical_steering() -> dict:
    """Boltz `--use_potentials`'ın yönlendirme kısmı, FK olmadan: `physical_guidance_update` açık, `fk_steering`
    kapalı (`boltz/main.py:1309-1311`, `boltz/model/potentials/potentials.py` `get_potentials`). Değerler
    Boltz `BoltzSteeringParams` varsayılanları (`boltz/main.py:147-157`)."""
    from kite2.engine.fastload import _STEERING

    return dict(_STEERING, fk_steering=False, physical_guidance_update=True)


@contextmanager
def install(model, fixed_coords=None, fixed_mask=None, extra_potentials=None, diagnostics=None, align_x0=True,
            steering_override=None):
    """`model.structure_module.sample`'ı bu blok boyunca `kite_sample`'a yönlendirir (örnek özniteliği,
    sınıf metodu değişmez). Boltz2'nin `forward`'ı (`boltz2.py:533-543`) değişmeden çağırır."""
    module = model.structure_module
    module.sample = partial(kite_sample, module, fixed_coords=fixed_coords, fixed_mask=fixed_mask,
                            extra_potentials=extra_potentials, diagnostics=diagnostics, align_x0=align_x0,
                            steering_override=steering_override)
    try:
        yield
    finally:
        del module.sample
