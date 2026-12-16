"""Reseptör sabitleme örnekleyicisi (Plan 2 Görev 5). CPU testleri sahte gürültü giderici kullanır."""
import numpy as np
import pytest
import torch

from kite2.engine import kabsch, sampler

OFF = {"fk_steering": False, "num_particles": 3, "fk_lambda": 4.0, "fk_resampling_interval": 3,
       "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 20}


class FakeDiffusion:
    """`AtomDiffusion.sample`'ın kullandığı öznitelikler; ağ yerine belirlenimci, RNG tüketmeyen bir dönüşüm."""

    def __init__(self, alignment=True):
        from boltz.model.modules.diffusionv2 import AtomDiffusion
        self._schedule = AtomDiffusion.sample_schedule
        self.sigma_min, self.sigma_max, self.sigma_data, self.rho = 0.0001, 160.0, 16.0, 7
        self.gamma_0, self.gamma_min, self.noise_scale = 0.8, 1.0, 1.003
        self.step_scale, self.step_scale_random = 1.5, None
        self.num_sampling_steps, self.training = 20, False
        self.alignment_reverse_diff = alignment
        self.calls = []
        g = torch.Generator().manual_seed(0)
        self.target = torch.randn(1, 40, 3, generator=g) * 5

    device = torch.device("cpu")

    def sample_schedule(self, n=None):
        return self._schedule(self, n)

    def preconditioned_network_forward(self, noised, sigma, network_condition_kwargs):
        self.calls.append(int(noised.shape[0]))
        w = 1.0 / (1.0 + sigma / 16.0)
        return w * self.target.expand_as(noised) + (1 - w) * noised


def _run(fn, fake, seed=1, **kw):
    torch.manual_seed(seed)
    mask = torch.ones(1, 40)
    mask[:, -4:] = 0  # dolgu atomları
    return fn(fake, mask, num_sampling_steps=20, steering_args=OFF, **kw)["sample_atom_coords"]


def test_free_mode_matches_boltz_sample():
    from boltz.model.modules.diffusionv2 import AtomDiffusion
    for mult, maxp in ((1, 5), (3, 3), (4, 4)):
        a = _run(AtomDiffusion.sample, FakeDiffusion(), multiplicity=mult, max_parallel_samples=maxp)
        b = _run(sampler.kite_sample, FakeDiffusion(), multiplicity=mult, max_parallel_samples=maxp)
        assert torch.equal(a, b), (mult, maxp)


@pytest.mark.parametrize("mult,maxp,expected", [(10, 5, [5, 5]), (7, 5, [4, 3]), (5, 5, [5]), (3, 1, [1, 1, 1])])
def test_sample_chunking(mult, maxp, expected):
    fake = FakeDiffusion()
    _run(sampler.kite_sample, fake, multiplicity=mult, max_parallel_samples=maxp)
    assert fake.calls[:len(expected)] == expected and len(fake.calls) == 20 * len(expected)
    assert max(fake.calls) <= maxp


def _fixed():
    g = torch.Generator().manual_seed(3)
    fixed_mask = torch.zeros(1, 40, dtype=torch.bool)
    fixed_mask[:, :30] = True
    fixed_coords = (torch.randn(1, 40, 3, generator=g) * 8 + torch.tensor([30.0, -12.0, 5.0])) * fixed_mask[..., None]
    return fixed_coords, fixed_mask


def test_inpaint_fixed_atoms_exact(monkeypatch):
    from boltz.model.modules import utils

    def boom(*a, **k):
        raise AssertionError("artırım çağrıldı")

    monkeypatch.setattr(utils, "compute_random_augmentation", boom)
    fixed_coords, fixed_mask = _fixed()
    diag = {}
    out = _run(sampler.kite_sample, FakeDiffusion(), multiplicity=2, max_parallel_samples=2,
               fixed_coords=fixed_coords, fixed_mask=fixed_mask, diagnostics=diag)
    assert torch.isfinite(out).all()
    for s in range(2):
        assert torch.max(torch.abs(out[s][fixed_mask[0]] - fixed_coords[0][fixed_mask[0]])) <= 1e-4
    assert diag["fixed_x0_rmsd"].shape == (2,)


class _PushAll:
    """Her atoma sabit gradyan veren sahte potansiyel."""

    def compute_parameters(self, t):
        return {"guidance_weight": 1.0, "guidance_interval": 1, "resampling_weight": 0.0}

    def compute_gradient(self, coords, feats, parameters):
        return torch.full_like(coords, 0.01)


def test_guidance_never_moves_fixed_atoms():
    fixed_coords, fixed_mask = _fixed()
    base = _run(sampler.kite_sample, FakeDiffusion(), fixed_coords=fixed_coords, fixed_mask=fixed_mask)
    pushed = _run(sampler.kite_sample, FakeDiffusion(), fixed_coords=fixed_coords, fixed_mask=fixed_mask,
                  extra_potentials=[_PushAll()], feats={})
    free = ~fixed_mask[0]
    assert torch.allclose(pushed[0][fixed_mask[0]], base[0][fixed_mask[0]], atol=1e-5)
    assert not torch.allclose(pushed[0][free], base[0][free])


def test_install_restores_class_method():
    class M:
        pass

    from boltz.model.modules.diffusionv2 import AtomDiffusion
    m = M()
    m.structure_module = FakeDiffusion()
    m.structure_module.sample = None
    del m.structure_module.sample
    with sampler.install(m):
        assert m.structure_module.sample.func is sampler.kite_sample
    assert not hasattr(m.structure_module, "sample")
    assert AtomDiffusion.sample is not sampler.kite_sample


@pytest.mark.gpu
def test_inpaint_on_dev_case():
    """9PSQ, kırpılmış cep, fast ayar, 2 örnek. Kristal ligand kullanılmaz: denetimler sabit atomların yerinde
    kalması, ligandın kutuda olması ve sonluluktur."""
    import time

    import boltz_profile as bp
    from boltz.data.mol import load_canonicals
    from kite2.engine import crop, driver, fastload, featurize, inputs, structure
    from kite2.engine.config import EngineConfig

    mols = bp.CACHE / "mols"
    case = inputs.from_case_dir(bp.INPUTS / "9PSQ")
    box = inputs.load_box(case.box_json)
    kt = structure.build_target(case, 20261201, mols)
    cropped, rep = crop.pocket_crop(kt, box, EngineConfig())
    feats = featurize.featurize(cropped, 20261201, featurize.molecules_for(cropped, load_canonicals(mols), mols))
    settings = driver.InferenceSettings(recycling_steps=0, sampling_steps=50, diffusion_samples=2)
    model = fastload.load_fast(settings=settings)
    batch = driver.to_device(feats.batch)
    t = time.perf_counter()
    out = driver.predict(model, batch, settings, 20261201, feats.fixed_coords.cuda(), feats.fixed_mask.cuda())
    torch.cuda.synchronize()
    wall = time.perf_counter() - t
    coords = out["coords"].float().cpu()
    fm = feats.fixed_mask[0]
    assert coords.shape[0] == 2 and torch.isfinite(coords).all()
    for s in range(2):
        dev = torch.max(torch.abs(coords[s][fm] - feats.fixed_coords[0][fm])).item()
        lig = coords[s][feats.query_atoms].numpy()
        centroid_in_box = float(box.distance(lig.mean(0)[None])[0])
        print(f"sample={s} fixed_max_dev_A={dev:.2e} ligand_centroid_box_dist_A={centroid_in_box:.2f} "
              f"conf={float(out['confidence_score'][s]):.3f}")
        assert dev <= 1e-4
        assert centroid_in_box == 0.0
    rms = out["diagnostics"]["fixed_x0_rmsd"].cpu().tolist()
    print(f"tokens={rep['tokens_after']} predict_s={wall:.2f} fixed_x0_rmsd_A={[round(x, 3) for x in rms]}")


def test_kabsch_align():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 6, (12, 3))
    lig = rng.normal(0, 3, (7, 3))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    t = np.array([4.0, -2.0, 9.0])
    moved_ca, moved_lig = ref @ q + t, lig @ q + t
    back, rmsd = kabsch.align_ligand_by_pocket(moved_ca, ref, moved_lig)
    assert rmsd < 1e-9 and np.abs(back - lig).max() < 1e-6
