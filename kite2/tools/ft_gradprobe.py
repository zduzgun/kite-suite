"""Plan 5 B4 tanı 2, bölüm B: gradyan sondası (boltz_venv; GPU gerekir; eğitim yapmaz, ağırlık yazmaz).

Soru: patlayan koşulardaki 1e4-1e5 katlık gradyan büyümesi SAYISAL mı (bf16 autocast) yoksa EN İYİLEME kaynaklı mı
(aynı ağırlıkta fp32 de patlar)? `artifacts/20261120T150000Z_plan5_tani2/TANI2.md` bölüm 6 ve 7.

Aynı sabit örnekler (kimlik, sigma ve gürültü çekimi) üzerinde, her ağırlık durumu için üç hesap kipinde gradyan
normu ölçülür (eğitimle aynı kayıp, `ft_train.ligand_loss`; `opt.step` yok):
  bf16     eğitimdeki gibi: bf16 autocast (koşullama önbelleği dahil)
  fp32     autocast kapalı, TF32 kapalı, koşullama önbelleği de fp32
  s_fp32   bf16, ama `s` koşullama yolu fp32: `single_conditioner`, bütün `AdaLN`, `output_projection`'lar ve
           `s_to_a_linear` autocast dışında float32 çalışır
Ağırlık durumları (`--states ad=yol`): `base` (Boltz-2 taban) ve kontrol noktalarının ham parametreleri.

Ölçülenler (örnek, durum, kip başına): kayıp, toplam gradyan normu (kırpmasız), grup başına norm, ve büyük kanallara
(259 ve 601; `s_norm.weight`, `s_scale.weight` ve `s_bias.weight` sütunları) karşı geri kalanların gradyan payı;
ayrıca `s` ve token dönüştürücü kalıntı akışında kanal büyüklükleri (ilk geçişte).

Çıktı: `--out` altında `gradprobe.jsonl` (satır başına bir ölçüm) ve `gradprobe_ozet.json`.
  ft_gradprobe.py --cases CASES --cache CACHE --targets targets.npz --out DIR --ids-from-ckpt CKPT --n 24 \
      --states base task4=CKPT4 skip=CKPT_SKIP
"""
import argparse
import json
import math
import re
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import ft_train as ft  # noqa: E402

MODES = ("bf16", "s_fp32", "fp32")
MASSIVE_IN = (259, 601)        # `s` (768) içinde taban ağırlıkta aykırı kanallar
MASSIVE_RES = (168, 610, 224)  # kalıntı akışında en çok gradyan taşıyan kanallar
HOOK_LAYERS = (0, 11, 23)
STATE = {"mode": "bf16", "collect": False, "acts": {}}


def group_of(name: str) -> str:
    s = name.replace("structure_module.score_model.", "")
    for key, g in (("single_conditioner", "single_conditioner"), ("atom_attention_encoder", "atom_enc"),
                   ("atom_attention_decoder", "atom_dec"), ("s_to_a_linear", "s_to_a_linear"), ("a_norm", "a_norm")):
        if s.startswith(key):
            return g
    if s.startswith("token_transformer"):
        if ".adaln." in s:
            return "tt.adaln." + ("trans" if ".transition." in s else "attn")
        if "output_projection" in s:
            return "tt.gate." + ("trans" if ".transition." in s else "attn")
        if "pair_bias_attn" in s:
            return "tt.attn_qkvo"
        return "tt.transition_other"
    return "other"


def _to_float(x):
    return x.float() if torch.is_tensor(x) and x.is_floating_point() else x


def wrap_fp32(module: torch.nn.Module) -> None:
    """Kip `s_fp32` iken modülü autocast dışında, float32 girdilerle çalıştırır; öbür kiplerde dokunmaz."""
    orig = module.forward

    def forward(*a, **k):
        if STATE["mode"] != "s_fp32":
            return orig(*a, **k)
        with torch.autocast("cuda", enabled=False):
            a = tuple(_to_float(x) for x in a)
            k = {kk: _to_float(v) for kk, v in k.items()}
            return orig(*a, **k)

    module.forward = forward


def install(model) -> None:
    sm = model.structure_module.score_model
    wrap_fp32(sm.single_conditioner)
    wrap_fp32(sm.s_to_a_linear)
    n_ada = 0
    for m in sm.modules():
        if m.__class__.__name__ == "AdaLN":
            wrap_fp32(m)
            n_ada += 1
    for layer in sm.token_transformer.layers:
        wrap_fp32(layer.output_projection)
        wrap_fp32(layer.transition.output_projection)
    # kanal büyüklüğü kancaları (yalnız ilk, izlenen geçişte)

    def abs_by_channel(t):
        return t.detach().float().abs().mean(dim=tuple(range(t.dim() - 1)))

    def hook_s(_m, _i, out):
        if STATE["collect"]:
            s = out[0] if isinstance(out, tuple) else out
            STATE["acts"]["s"] = abs_by_channel(s)

    sm.single_conditioner.register_forward_hook(hook_s)
    for k in HOOK_LAYERS:
        def hook_a(_m, _i, out, k=k):
            if STATE["collect"] and f"a{k}" not in STATE["acts"]:
                STATE["acts"][f"a{k}"] = abs_by_channel(out[0] if isinstance(out, tuple) else out)
        sm.token_transformer.layers[k].register_forward_hook(hook_a)
    print(f"sonda kuruldu: {n_ada} AdaLN, {len(sm.token_transformer.layers)} katman", flush=True)


class Probe(ft.Batcher):
    """`ft_train.Batcher`: aynı girdi ve kayıp; yalnız hesap kipi ve parçalı geri yayılım eklenir."""

    def inputs_amp(self, pid: str, cases: Path, amp: bool) -> dict:
        from kite2.engine import driver
        _, feats = self.fc.build_feats(Path(cases) / pid, self.cfg, self.canon, self.mol_dir)
        batch = driver.to_device(feats.batch)
        stored = torch.load(self.fc.cache_path(self.cache, pid), map_location="cuda", weights_only=True)
        fixed = feats.fixed_mask.cuda()
        fixed_coords = feats.fixed_coords.cuda()
        lig_idx = torch.as_tensor(np.asarray(feats.query_atoms), device="cuda", dtype=torch.long)
        tgt = torch.as_tensor(self.targets[pid], device="cuda", dtype=torch.float32)
        dist = ft.check_frame(fixed_coords, fixed, tgt)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            rel = self.model.rel_pos(batch)
            q, c, to_keys, aeb, adb, ttb = self.model.diffusion_conditioning(
                s_trunk=stored["s_trunk"], z_trunk=stored["z_trunk"],
                relative_position_encoding=rel, feats=batch)
        cond = {"q": q, "c": c, "to_keys": to_keys, "atom_enc_bias": aeb, "atom_dec_bias": adb, "token_trans_bias": ttb}
        coords = ft.training_coords(fixed_coords, fixed, lig_idx, tgt[0])
        coords, mean = ft.center_on_fixed(coords, fixed)
        return dict(batch=batch, stored=stored, cond=cond, fixed=fixed, lig_idx=lig_idx, coords=coords,
                    tgt=tgt - mean[0], frame_dist=dist)

    def measure(self, inp: dict, sigma, noise, mode: str, chunk: int, params, named) -> dict:
        """Aynı (sigma, gürültü) için tek kipte gradyan: parçalı toplama, kayıp ortalaması korunur."""
        m = sigma.shape[0]
        amp = mode != "fp32"
        STATE["mode"] = mode
        for p in params:
            p.grad = None
        total_loss = 0.0
        for lo in range(0, m, chunk):
            hi = min(m, lo + chunk)
            sg, nz = sigma[lo:hi], noise[lo:hi]
            STATE["collect"] = lo == 0
            STATE["acts"] = {} if lo == 0 else STATE["acts"]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                noised = self.noise(inp, sg, nz)
                denoised = self.module.preconditioned_network_forward(
                    noised, sg,
                    network_condition_kwargs=dict(
                        s_inputs=inp["stored"]["s_inputs"], s_trunk=inp["stored"]["s_trunk"], feats=inp["batch"],
                        multiplicity=sg.shape[0], diffusion_conditioning=inp["cond"]))
            STATE["collect"] = False
            loss = ft.ligand_loss(denoised.float(), inp["coords"].repeat_interleave(hi - lo, 0), inp["tgt"],
                                  inp["lig_idx"], inp["fixed"].repeat_interleave(hi - lo, 0), sg, self.sigma_data)
            (loss * (hi - lo) / m).backward()
            total_loss += float(loss.detach()) * (hi - lo) / m
        gn = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))
        groups, mass, other = {}, 0.0, 0.0
        for n, p in named:
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            groups[group_of(n)] = groups.get(group_of(n), 0.0) + float(g.pow(2).sum())
            if "token_transformer" not in n:  # atom düzeyi AdaLN'lerin `s` boyutu 128: 259 ve 601 dışarıda kalır
                continue
            if n.endswith("adaln.s_norm.weight"):
                gm = g[list(MASSIVE_IN)].pow(2).sum(); other += float(g.pow(2).sum() - gm); mass += float(gm)
            elif n.endswith("adaln.s_scale.weight") or n.endswith("adaln.s_bias.weight"):
                gm = g[:, list(MASSIVE_IN)].pow(2).sum(); other += float(g.pow(2).sum() - gm); mass += float(gm)
        acts = {}
        for k, v in STATE["acts"].items():
            idx = MASSIVE_IN if k == "s" else MASSIVE_RES
            med = float(v.median())
            acts[k] = dict(median=round(med, 4), max=round(float(v.max()), 3), argmax=int(v.argmax()),
                           ch={str(i): round(float(v[i]), 3) for i in idx})
        has_bad = not math.isfinite(gn) or not math.isfinite(total_loss)
        return dict(loss=total_loss, grad_norm=gn, bad=has_bad,
                    group_norm={g: math.sqrt(v) for g, v in sorted(groups.items())},
                    massive_in_norm=math.sqrt(mass), other_in_norm=math.sqrt(other), acts=acts)


def load_state(named, spec: str, base_snapshot: dict):
    """`base`: taban kopyası; aksi halde kontrol noktasının ham parametreleri."""
    with torch.no_grad():
        if spec == "base":
            for n, p in named:
                p.copy_(base_snapshot[n])
            return
        ck = torch.load(spec, map_location="cpu", weights_only=False, mmap=True)
        for n, p in named:
            p.copy_(ck["params"][n].to(p))
        del ck


def main(argv=None) -> int:
    import ft_cache as fc
    import ft_data as fd
    from boltz.data.mol import load_canonicals
    from kite2.engine.config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids-from-ckpt", required=True, help="kimlikler bu kontrol noktasının günlüğünün son --n adımından")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--states", nargs="+", required=True, help="base | ad=kontrol_noktası_yolu")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    ap.add_argument("--formulation", choices=ft.FORMULATIONS, default="T2")
    ap.add_argument("--multiplicity", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_config(ft.CONFIG)
    canon = load_canonicals(Path(a.mol_dir))
    model = fc.load_model(cfg)
    named = ft.trainable_parameters(model)
    params = [p for _, p in named]
    base_snapshot = {n: p.detach().clone() for n, p in named}
    install(model)
    model.train()  # eğitimle aynı: etkinleştirme kontrol noktası yolu açık
    targets = fd.load_targets(a.targets)
    batcher = Probe(model, cfg, canon, Path(a.mol_dir), Path(a.cache), targets, a.formulation)

    ck = torch.load(a.ids_from_ckpt, map_location="cpu", weights_only=False, mmap=True)
    ids = [r["id"] for r in ck["log"] if "loss" in r][-a.n:]
    del ck
    print(f"kimlik {len(ids)}, durum {a.states}, kip {a.modes}, çokluk {a.multiplicity}, parça {a.chunk}", flush=True)

    rows = []
    jl = (out / "gradprobe.jsonl").open("a", encoding="utf-8", newline="\n")
    t0 = time.perf_counter()
    for spec in a.states:
        name, _, path = spec.partition("=")
        name = name if path else "base"
        load_state(named, path if path else "base", base_snapshot)
        print(f"== durum {name} ==", flush=True)
        for i, pid in enumerate(ids):
            gen = torch.Generator(device="cuda")
            gen.manual_seed(a.seed * 1000 + i)
            m = a.multiplicity
            sigma = batcher.sigma_data * (batcher.module.P_mean + batcher.module.P_std
                                          * torch.randn((m,), device="cuda", generator=gen)).exp()
            try:
                noise_shape = None
                inps = {}
                for mode in a.modes:
                    amp = mode != "fp32"
                    if amp not in inps:
                        inps.clear()
                        torch.cuda.empty_cache()
                        inps[amp] = batcher.inputs_amp(pid, Path(a.cases), amp=amp)
                    inp = inps[amp]
                    if noise_shape is None:
                        gen2 = torch.Generator(device="cuda")
                        gen2.manual_seed(a.seed * 1000 + i)
                        _ = torch.randn((m,), device="cuda", generator=gen2)  # sigma ile aynı akış konumu
                        noise_all = torch.randn((m,) + tuple(inp["coords"].shape[1:]), device="cuda", generator=gen2)
                        noise_shape = True
                    rec = batcher.measure(inp, sigma, noise_all, mode, a.chunk, params, named)
                    rec.update(state=name, i=i, id=pid, mode=mode, sigma_median=float(sigma.median()),
                               sigma_min=float(sigma.min()), n_atom=int(inp["coords"].shape[1]),
                               n_lig=int(inp["lig_idx"].numel()))
                    rows.append(rec)
                    jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    jl.flush()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                jl.write(json.dumps(dict(state=name, i=i, id=pid, oom=True)) + "\n")
                jl.flush()
                print(f"  OOM {pid}", flush=True)
            except ft.FrameError as e:
                jl.write(json.dumps(dict(state=name, i=i, id=pid, frame_error=str(e))) + "\n")
                jl.flush()
        for mode in a.modes:
            g = [r["grad_norm"] for r in rows if r["state"] == name and r["mode"] == mode]
            if g:
                print(f"  {name:8s} {mode:7s} n {len(g):3d} ortanca {st.median(g):10.2f} p90 {sorted(g)[int(0.9 * (len(g) - 1))]:10.2f} "
                      f"en büyük {max(g):12.2f}  >50: {sum(1 for x in g if x > 50)}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    jl.close()

    summary = {}
    for r in rows:
        k = f"{r['state']}|{r['mode']}"
        summary.setdefault(k, []).append(r)
    ozet = {}
    for k, rs in summary.items():
        g = [r["grad_norm"] for r in rs]
        ozet[k] = dict(n=len(g), median=st.median(g), p90=sorted(g)[int(0.9 * (len(g) - 1))], max=max(g),
                       n_gt50=sum(1 for x in g if x > 50), n_gt1000=sum(1 for x in g if x > 1000),
                       loss_median=st.median(r["loss"] for r in rs),
                       massive_share=st.median(r["massive_in_norm"] / (r["other_in_norm"] + r["massive_in_norm"] + 1e-30) for r in rs),
                       group_median={gname: st.median(r["group_norm"].get(gname, 0.0) for r in rs)
                                     for gname in sorted({x for r in rs for x in r["group_norm"]})})
    # eşleşik: aynı örnek ve durumda bf16 / fp32 oranı
    pair = {}
    for state in {r["state"] for r in rows}:
        b = {r["i"]: r["grad_norm"] for r in rows if r["state"] == state and r["mode"] == "bf16"}
        for mode in ("fp32", "s_fp32"):
            f = {r["i"]: r["grad_norm"] for r in rows if r["state"] == state and r["mode"] == mode}
            ratios = [b[i] / f[i] for i in b if i in f and f[i] > 0]
            if ratios:
                pair[f"{state}|bf16/{mode}"] = dict(n=len(ratios), median=st.median(ratios), max=max(ratios), min=min(ratios))
    (out / "gradprobe_ozet.json").write_text(json.dumps(dict(summary=ozet, paired_ratio=pair, args=vars(a)),
                                                        indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(pair, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
