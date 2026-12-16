"""Plan 5 Görev 2: `tools/ft_train.py` kayıp, çerçeve, EMA ve parametre seçimi (GPU yok, yapay veri)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ft_train as ft  # noqa: E402


def _fixed(n_atom, n_lig):
    """Son `n_lig` atom ligand, kalanı sabit (reseptör)."""
    f = torch.ones(1, n_atom, dtype=torch.bool)
    lig = torch.arange(n_atom - n_lig, n_atom)
    f[0, lig] = False
    return f, lig


def test_center_uses_only_fixed_atoms():
    coords = torch.zeros(1, 5, 3)
    coords[0, :3] = torch.tensor([[1.0, 1, 1], [3.0, 1, 1], [2.0, 4, 1]])  # sabit
    coords[0, 3:] = torch.tensor([[100.0, 100, 100], [-100.0, -100, -100]])  # ligand, uç değerler
    fixed, _ = _fixed(5, 2)
    out, mean = ft.center_on_fixed(coords, fixed)
    assert torch.allclose(mean[0, 0], torch.tensor([2.0, 2.0, 1.0]))
    assert torch.allclose(out[0, :3].mean(0), torch.zeros(3), atol=1e-6), "sabit atomlar merkezde"
    assert torch.allclose(out[0, 3], coords[0, 3] - mean[0, 0]), "ligand aynı kaydırmayla taşınır"


def test_ligand_loss_zero_when_prediction_matches_target():
    torch.manual_seed(0)
    n_atom, n_lig = 12, 4
    fixed, lig = _fixed(n_atom, n_lig)
    coords = torch.randn(1, n_atom, 3) * 5
    targets = coords[0, lig].unsqueeze(0).clone()  # tek simetri, tam hedef
    sigma = torch.tensor([1.0])
    loss = ft.ligand_loss(coords.clone(), coords, targets, lig, fixed, sigma, 16.0)
    assert float(loss) < 1e-6


def test_ligand_loss_takes_min_over_symmetry():
    torch.manual_seed(1)
    n_atom, n_lig = 10, 3
    fixed, lig = _fixed(n_atom, n_lig)
    coords = torch.randn(1, n_atom, 3) * 5
    good = coords[0, lig].unsqueeze(0).clone()
    bad = good + 10.0
    sigma = torch.tensor([1.0])
    only_bad = ft.ligand_loss(coords.clone(), coords, bad, lig, fixed, sigma, 16.0)
    with_good = ft.ligand_loss(coords.clone(), coords, torch.cat([bad, good]), lig, fixed, sigma, 16.0)
    assert float(with_good) < float(only_bad), "doğru eşleşme varsa kayıp ona göre"
    assert float(with_good) < 1e-6


def test_ligand_loss_ignores_receptor_error():
    """Kayıp yalnız ligandda: reseptör tahmini bozulunca değişmemeli (hizalama katı olduğu için kaydırma yeter)."""
    torch.manual_seed(2)
    n_atom, n_lig = 14, 4
    fixed, lig = _fixed(n_atom, n_lig)
    coords = torch.randn(1, n_atom, 3) * 5
    targets = coords[0, lig].unsqueeze(0).clone()
    sigma = torch.tensor([1.0])
    base = ft.ligand_loss(coords.clone(), coords, targets, lig, fixed, sigma, 16.0)
    shifted = coords.clone()
    shifted[0] += torch.tensor([3.0, -2.0, 1.0])  # bütün yapı katı olarak kayar
    moved = ft.ligand_loss(shifted, coords, targets, lig, fixed, sigma, 16.0)
    assert abs(float(base) - float(moved)) < 1e-4, "katı kaydırma hizalamayla giderilir"


def test_loss_weight_follows_edm():
    """EDM ağırlığı: (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2."""
    torch.manual_seed(3)
    n_atom, n_lig = 8, 2
    fixed, lig = _fixed(n_atom, n_lig)
    coords = torch.randn(1, n_atom, 3)
    pred = coords.clone()
    pred[0, lig] += 1.0
    targets = coords[0, lig].unsqueeze(0).clone()
    sd = 16.0
    for s in (0.5, 4.0):
        sig = torch.tensor([s])
        got = float(ft.ligand_loss(pred, coords, targets, lig, fixed, sig, sd))
        expect = 3.0 * (s ** 2 + sd ** 2) / ((s * sd) ** 2)  # her atomda kare hata 3 (birim kaydırma)
        assert got == pytest.approx(expect, rel=1e-4)


def test_ema_matches_boltz_warmup_formula():
    p = [torch.zeros(3)]
    ema = ft.EMA(p, decay=0.999)
    p[0].fill_(1.0)
    ema.update(p)
    d1 = min(0.999, (1 + 1) / (10 + 1))
    assert torch.allclose(ema.shadow[0], torch.full((3,), 1 - d1), atol=1e-6)
    ema.update(p)
    d2 = min(0.999, (1 + 2) / (10 + 2))
    assert torch.allclose(ema.shadow[0], torch.full((3,), (1 - d1) * d2 + (1 - d2)), atol=1e-6)


def test_ema_copy_to_writes_back():
    p = [torch.ones(2)]
    ema = ft.EMA(p, decay=0.5)
    p[0].fill_(3.0)
    ema.update(p)
    shadow = ema.shadow[0].clone()
    ema.copy_to(p)
    assert torch.allclose(p[0], shadow)


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.structure_module = torch.nn.Linear(2, 2)
        self.trunk = torch.nn.Linear(2, 2)
        self.confidence_module = torch.nn.Linear(2, 2)


def test_only_structure_module_is_trainable():
    m = _Tiny()
    named = ft.trainable_parameters(m)
    assert named and all(n.startswith("structure_module.") for n, _ in named)
    assert all(p.requires_grad for _, p in named)
    assert not any(p.requires_grad for p in m.trunk.parameters())
    assert not any(p.requires_grad for p in m.confidence_module.parameters())


def test_formulations_are_the_two_written_in_plan():
    assert ft.FORMULATIONS == ("T1", "T2")


def test_training_coords_comes_from_fixed_coords_and_target():
    """Çerçeve hatası (duman koşusu): reseptör `fixed_coords`'tan, ligand hedeften, kalan atomlar sıfır."""
    n_atom, n_lig = 9, 3
    fixed, lig = _fixed(n_atom, n_lig)
    fixed[0, 5] = False  # bilinmeyen (ligand olmayan, sabit olmayan) bir atom
    fixed_coords = torch.arange(n_atom * 3, dtype=torch.float32).reshape(1, n_atom, 3) + 100.0
    target0 = torch.full((n_lig, 3), -7.0)
    out = ft.training_coords(fixed_coords, fixed, lig, target0)
    assert torch.equal(out[0, fixed[0]], fixed_coords[0, fixed[0]]), "sabit atomlar fixed_coords'tan"
    assert torch.equal(out[0, lig], target0), "ligand kristal hedeften"
    assert torch.equal(out[0, 5], torch.zeros(3)), "sabit olmayan ve ligand olmayan atom sıfır"
    assert not torch.equal(fixed_coords, out), "girdi değiştirilmez, kopya döner"
    assert float(fixed_coords[0, 5].abs().sum()) > 0


def test_check_frame_accepts_contact_rejects_shifted_and_overlapping():
    torch.manual_seed(0)
    n_rec = 40
    rec = torch.randn(n_rec, 3) * 8.0
    fixed = torch.ones(1, n_rec + 3, dtype=torch.bool)
    fixed[0, n_rec:] = False
    coords = torch.zeros(1, n_rec + 3, 3)
    coords[0, :n_rec] = rec
    near = rec[0] + torch.tensor([3.4, 0.0, 0.0])  # temas uzaklığı
    good = torch.stack([near, near + 1.0, near + 2.0]).unsqueeze(0)
    assert 1.0 <= ft.check_frame(coords, fixed, good) <= 6.0
    with pytest.raises(ft.FrameError, match="E_FRAME"):  # duman koşusundaki hata: ligand onlarca Å uzakta
        ft.check_frame(coords, fixed, good + 40.0)
    with pytest.raises(ft.FrameError, match="E_FRAME"):  # reseptörün içine girmiş
        ft.check_frame(coords, fixed, (rec[0] + 0.2).expand(1, 3, 3).clone())
    # bütün simetri eşleşmeleri denetlenir: biri kopuksa hata
    both = torch.cat([good, good + 40.0])
    with pytest.raises(ft.FrameError):
        ft.check_frame(coords, fixed, both)


def test_grad_clip_and_frame_thresholds_are_documented_constants():
    assert ft.GRAD_CLIP == 10.0 and ft.FRAME_MIN < ft.FRAME_MAX


def _toy(seed):
    """Küçük eğitim düzeni: aynı nesne türleri (AdamW, AF3 zamanlayıcı, EMA, numpy RNG, torch üreteci)."""
    import numpy as np
    from boltz.model.optim.scheduler import AlphaFoldLRScheduler
    torch.manual_seed(seed)
    lin = torch.nn.Linear(4, 3)
    named = [(f"structure_module.{n}", p) for n, p in lin.named_parameters()]
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.003)
    sched = AlphaFoldLRScheduler(opt, base_lr=0.0, max_lr=1e-2, warmup_no_steps=3, start_decay_after_n_steps=4,
                                 decay_every_n_steps=2, decay_factor=0.5)
    return dict(lin=lin, named=named, params=params, opt=opt, sched=sched, ema=ft.EMA(params, decay=0.9),
                rng=np.random.default_rng(seed + 1), gen=torch.Generator().manual_seed(seed + 2))


def _run(t, k, order):
    for _ in range(k):
        if not order:
            order.extend(int(i) for i in t["rng"].permutation(5))
        x = torch.randn(2, 4, generator=t["gen"]) + order.pop()
        loss = t["lin"](x).pow(2).mean()
        t["opt"].zero_grad()
        loss.backward()
        t["opt"].step()
        t["sched"].step()
        t["ema"].update(t["params"])


def _ckpt_kw(t):
    return {k: t[k] for k in ("named", "opt", "sched", "ema", "rng", "gen")}


def test_checkpoint_resume_equals_uninterrupted_run(tmp_path):
    """A3: 5 adım, kontrol noktası, başka başlangıçla yeni nesneler, devam 3 adım == kesintisiz 8 adım."""
    sig = ft.run_signature(formulation="T1", seed=1, init=Path("x"))
    a, order_a = _toy(0), []
    _run(a, 8, order_a)
    b, order_b = _toy(0), []
    _run(b, 5, order_b)
    p = tmp_path / "ckpt" / "last.pt"
    ft.save_checkpoint(p, step=5, order=order_b, bad_ids={"3g3m"}, log=[{"step": 5}], signature=sig,
                       resumed_at=[], **_ckpt_kw(b))
    assert p.exists() and not p.with_suffix(".tmp").exists(), "atomik yazım"
    c = _toy(99)  # farklı ağırlık ve RNG: hepsini kontrol noktası belirlemeli
    st = ft.load_checkpoint(p, signature=sig, **_ckpt_kw(c))
    assert st["step"] == 5 and st["bad_ids"] == {"3g3m"} and st["order"] == order_b and st["log"] == [{"step": 5}]
    _run(c, 3, st["order"])
    for (_, pa), (_, pc) in zip(a["named"], c["named"]):
        assert torch.equal(pa, pc)
    for sa, sc in zip(a["ema"].shadow, c["ema"].shadow):
        assert torch.equal(sa, sc)
    assert a["ema"].step == c["ema"].step == 8
    assert a["opt"].param_groups[0]["lr"] == c["opt"].param_groups[0]["lr"]
    assert st["order"] == order_a


def test_checkpoint_rejects_changed_signature(tmp_path):
    t = _toy(0)
    p = tmp_path / "last.pt"
    ft.save_checkpoint(p, step=1, order=[], bad_ids=set(), log=[], resumed_at=[],
                       signature=ft.run_signature(formulation="T1", lr=1e-3), **_ckpt_kw(t))
    with pytest.raises(SystemExit, match="E_RESUME: imza"):
        ft.load_checkpoint(p, signature=ft.run_signature(formulation="T2", lr=1e-3), **_ckpt_kw(_toy(0)))
    u = _toy(0)
    u["ema"] = None
    with pytest.raises(SystemExit, match="E_RESUME: EMA"):
        ft.load_checkpoint(p, signature=ft.run_signature(formulation="T1", lr=1e-3), **_ckpt_kw(u))


def test_stop_request_signal_and_deadline():
    import signal as sg
    s = ft.StopRequest(None)
    assert s.reason() is None
    s(sg.SIGTERM, None)
    assert "SIGTERM" in s.reason()
    assert ft.StopRequest(1e-9).reason() == "süre sınırı"
    assert ft.EXIT_REQUEUE == 75


def test_ema_shadow_device_is_configurable():
    p = [torch.nn.Parameter(torch.ones(3))]
    e = ft.EMA(p, decay=0.5, device="cpu")
    assert e.shadow[0].device.type == "cpu" and e.shadow[0].dtype == torch.float32
    with torch.no_grad():
        p[0].fill_(3.0)
    e.update(p)
    d = min(0.5, 2 / 11)
    assert torch.allclose(e.shadow[0], torch.full((3,), d * 1.0 + (1 - d) * 3.0))


def test_skip_spike_is_in_run_signature_and_off_by_default():
    """Atlama eşiği devamda sessizce değişemez; imzada olmalı ve varsayılanı kapalı olmalı."""
    a = ft.main.__globals__["argparse"].ArgumentParser()
    assert ft.run_signature(skip_spike=0.0) != ft.run_signature(skip_spike=50.0)
    src = Path(ft.__file__).read_text(encoding="utf-8")
    assert '"--skip-spike", type=float, default=0.0' in src, "varsayılan kapalı olmalı"
    assert "skip_spike=a.skip_spike" in src, "imzaya girmeli"
    del a


def test_skip_spike_blocks_optimizer_and_ema_update():
    """Eşik aşılınca ne optimizasyon adımı atılır ne de EMA güncellenir; takvim yine ilerler."""
    import re
    src = Path(ft.__file__).read_text(encoding="utf-8")
    govde = src[src.index("gnorm = torch.nn.utils.clip_grad_norm_"):src.index("log.append(rec)")]
    assert re.search(r"atlandi = a\.skip_spike > 0 and float\(gnorm\) > a\.skip_spike", govde)
    assert "if atlandi:" in govde and "opt.zero_grad(set_to_none=True)" in govde
    # takvim her durumda ilerler (veri sırası ve lr pilot koşusuyla aynı kalsın)
    assert re.search(r"sched\.step\(\)", govde.split("if atlandi:")[1].split("rec = dict")[0])
    # EMA yalnız uygulanan adımlarda güncellenir
    assert "if ema is not None and not atlandi:" in govde
    assert "spike=atlandi" in govde


def _named_for_massive():
    P = "structure_module.score_model."
    shapes = {
        "token_transformer.layers.0.adaln.s_norm.weight": (768,),
        "token_transformer.layers.0.adaln.s_scale.weight": (768, 768),
        "token_transformer.layers.0.adaln.s_scale.bias": (768,),
        "token_transformer.layers.0.adaln.s_bias.weight": (768, 768),
        "token_transformer.layers.0.output_projection_linear.weight": (768, 768),
        "token_transformer.layers.0.output_projection_linear.bias": (768,),
        "token_transformer.layers.0.transition.adaln.s_norm.weight": (768,),
        "token_transformer.layers.0.transition.output_projection.0.weight": (768, 768),
        "token_transformer.layers.0.pair_bias_attn.proj_q.weight": (768, 768),
        "token_transformer.layers.0.transition.swish_gate.0.weight": (3072, 768),
        "s_to_a_linear.0.weight": (768,), "s_to_a_linear.0.bias": (768,), "s_to_a_linear.1.weight": (768, 768),
        "atom_attention_encoder.atom_encoder.layers.0.adaln.s_norm.weight": (128,),
        "single_conditioner.single_embed.weight": (768, 768),
    }
    return [(P + n, torch.nn.Parameter(torch.zeros(*sh))) for n, sh in shapes.items()]


def test_massive_masks_pick_only_the_two_channels_that_read_s():
    named = _named_for_massive()
    got = {n.replace("structure_module.score_model.", ""): int(m.sum()) for n, _, m in ft.massive_masks(named)}
    assert got == {
        "token_transformer.layers.0.adaln.s_norm.weight": 2,
        "token_transformer.layers.0.adaln.s_scale.weight": 2 * 768,
        "token_transformer.layers.0.adaln.s_bias.weight": 2 * 768,
        "token_transformer.layers.0.output_projection_linear.weight": 2 * 768,
        "token_transformer.layers.0.transition.adaln.s_norm.weight": 2,
        "token_transformer.layers.0.transition.output_projection.0.weight": 2 * 768,
        "s_to_a_linear.0.weight": 2, "s_to_a_linear.0.bias": 2, "s_to_a_linear.1.weight": 2 * 768,
    }, "atom düzeyi AdaLN (128), q/k/v/o, geçiş ağırlıkları ve single_conditioner donmamalı"
    for n, p, m in ft.massive_masks(named):  # 2B maskeler sütunları seçer (girdi kanalı), satırları değil
        if m.dim() == 2:
            assert bool(m[:, 259].all()) and bool(m[:, 601].all()) and not bool(m[:, 0].any())


def test_freeze_massive_survives_adamw_weight_decay_only_with_restore():
    """AdamW ağırlık sönümü sıfır gradyanlı öğeyi de küçültür; adım sonrası geri yükleme donukluğu kesinleştirir."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.ones(8))
    m = torch.zeros(8, dtype=torch.bool)
    m[[2, 5]] = True
    init = w.detach()[m].clone()
    opt = torch.optim.AdamW([w], lr=1e-2, weight_decay=0.1)
    for _ in range(5):
        opt.zero_grad()
        (w * torch.arange(8.0)).sum().backward()
        w.grad[m] = 0.0
        opt.step()
    assert not torch.equal(w.detach()[m], init), "geri yükleme olmadan sönüm donuk öğeyi oynatır"
    with torch.no_grad():
        w[m] = init
    assert torch.equal(w.detach()[m], init)
    assert not torch.equal(w.detach()[~m], torch.ones(6)), "donuk olmayanlar öğrenmeye devam eder"


def test_freeze_massive_is_off_by_default_and_signed_only_when_on():
    src = Path(ft.__file__).read_text(encoding="utf-8")
    assert '"--freeze-massive", action="store_true"' in src
    assert '**({"freeze_massive": True} if a.freeze_massive else {})' in src, "yalnız açıkken imzaya girer"
    kosu = src[src.index("gfull = None"):src.index("log.append(rec)")]
    assert "p.grad[m] = 0.0" in kosu and "p[m] = v" in kosu and 'rec["grad_norm_full"] = gfull' in kosu
