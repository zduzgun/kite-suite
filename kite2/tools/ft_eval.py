"""Plan 5: sabit tohumlu gürültü giderme değerlendirmesi (boltz_venv; GPU gerekir).

Eğitim kaybı her adımda rastgele seçilen gürültü düzeyine (sigma) bağlıdır ve çok gürültülüdür (duman koşusunda
0,30 ile 12,68 arası); eğitimin öğrenip öğrenmediğini göstermez. Bu araç aynı kompleksler, aynı sigma ızgarası ve
AYNI gürültüyle her ağırlığı ölçer, böylece ağırlıklar doğrudan karşılaştırılır.

Ölçü: ligandın simetri eşleşmeleri arasından en iyisine göre, sabit atomlara hizalanmış, atom başına RMS hata (Å).
Karşılaştırma tabanı `girdi`: gürültülü girdinin kendisi tahmin sayılsaydı hata (beklenen yaklaşık sigma * 1,73).
`oran` = çıktı hatası / girdi hatası; 1'in altı ağın gürültüyü azalttığı anlamına gelir.

  ft_eval.py --ids IDS --cases CASES --cache CACHE --targets targets.npz --weights base WEIGHTS_DIR [WEIGHTS_DIR ...]

Bu bir doğrulama kümesi sonucu DEĞİLDİR: kompleksler verilen listeden gelir; eğitim kompleksleriyle çalıştırılırsa
yalnız eğitimin mekaniğini sınar. Plan 5 kararları yalnız dev'de alınır.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

SIGMAS = (0.5, 2.0, 8.0, 32.0)


def evaluate(weights, ids, cases, cache, targets, formulation, sigmas, n_noise, seed, mol_dir):
    """Bir ağırlık için sigma başına (girdi hatası, çıktı hatası, ağırlıklı kayıp); atlanan kompleks sayısı."""
    import ft_cache as fc
    import ft_train as ft
    from boltz.data.mol import load_canonicals
    from kite2.engine import fastload
    from kite2.engine.config import load_config

    cfg = load_config(fc.CONFIG)
    canon = load_canonicals(mol_dir)
    model = fc.load_model(cfg, None if weights == "base" else weights)
    model.eval()
    b = ft.Batcher(model, cfg, canon, mol_dir, cache, targets, formulation)
    acc = {s: dict(inp=[], out=[], w=[]) for s in sigmas}
    skipped = 0
    for ci, pid in enumerate(ids):
        try:
            inp = b.inputs(pid, cases)
        except ft.FrameError:
            skipped += 1
            continue
        m = n_noise
        fixed_m = inp["fixed"].repeat_interleave(m, 0)
        coords_m = inp["coords"].repeat_interleave(m, 0)
        for si, s in enumerate(sigmas):
            gen = torch.Generator(device="cuda")
            gen.manual_seed(seed + 1000 * ci + si)  # ağırlıktan bağımsız: aynı gürültü
            sigma = torch.full((m,), float(s), device="cuda")
            noise = torch.randn((m,) + tuple(inp["coords"].shape[1:]), device="cuda", generator=gen)
            noised = b.noise(inp, sigma, noise)
            with torch.no_grad():
                den = b.denoise(inp, noised, sigma).float()
                out_mse, w_loss = ft.ligand_loss(den, coords_m, inp["tgt"], inp["lig_idx"], fixed_m, sigma,
                                                 b.sigma_data, reduce=False)
                in_mse, _ = ft.ligand_loss(noised.float(), coords_m, inp["tgt"], inp["lig_idx"], fixed_m, sigma,
                                           b.sigma_data, reduce=False)
            acc[s]["out"].append(out_mse.cpu().numpy())
            acc[s]["inp"].append(in_mse.cpu().numpy())
            acc[s]["w"].append(w_loss.cpu().numpy())
    del model, b
    torch.cuda.empty_cache()
    res = {}
    for s in sigmas:
        o, i, w = (np.concatenate(acc[s][k]) for k in ("out", "inp", "w"))
        res[s] = dict(rmsd_in=float(np.sqrt(i.mean())), rmsd_out=float(np.sqrt(o.mean())),
                      ratio=float(np.sqrt(o.mean() / i.mean())), weighted_loss=float(w.mean()), n=int(len(o)))
    return res, skipped


def main(argv=None) -> int:
    import ft_data as fd
    import ft_cache as fc

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--weights", nargs="+", default=["base"], help='"base" ya da ağırlık önbelleği klasörleri')
    ap.add_argument("--formulation", choices=("T1", "T2"), default="T1")
    ap.add_argument("--sigmas", default=",".join(str(s) for s in SIGMAS))
    ap.add_argument("--n-noise", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    cache = Path(a.cache)
    targets = fd.load_targets(a.targets)
    ids = [i for i in Path(a.ids).read_text(encoding="utf-8").split()
           if fc.cache_path(cache, i).exists() and i in targets]
    if a.limit:
        ids = ids[:a.limit]
    if not ids:
        raise SystemExit("E_NO_IDS: önbelleği ve hedefi olan kimlik yok")
    sigmas = tuple(float(x) for x in a.sigmas.split(","))
    results = {}
    for w in a.weights:
        res, skipped = evaluate(w, ids, Path(a.cases), cache, targets, a.formulation, sigmas, a.n_noise, a.seed,
                                Path(a.mol_dir))
        results[w] = dict(by_sigma={str(s): r for s, r in res.items()}, skipped=skipped)
    print(f"kompleks {len(ids)}, gürültü örneği {a.n_noise}, formülasyon {a.formulation}, tohum {a.seed}")
    print(f"{'sigma':>7} {'girdi':>8} " + " ".join(f"{Path(w).parent.name[:14] if w != 'base' else 'base':>14}" for w in a.weights))
    for s in sigmas:
        row = f"{s:7.1f} {results[a.weights[0]]['by_sigma'][str(s)]['rmsd_in']:8.3f} "
        row += " ".join(f"{results[w]['by_sigma'][str(s)]['rmsd_out']:8.3f} ({results[w]['by_sigma'][str(s)]['ratio']:4.2f})"
                        for w in a.weights)
        print(row)
    print("(sütunlar: atom başına RMS hata Å, parantez içinde çıktı/girdi oranı; <1 gürültüyü azaltır)")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(args=vars(a), n=len(ids), results=results), indent=1,
                                          ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
