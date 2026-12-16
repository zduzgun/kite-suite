"""Plan 5 Görev 1: gövde önbelleği (boltz_venv; GPU gerekir).

Strateji B1 (ölçüm `artifacts/20261028T122746Z_ft_govde_olcum/OLCUM.md`, kullanıcı kararı 28.10.2026):
komplekste bir kez gövde koşulur ve difüzyon modülünün ihtiyaç duyduğu üç tensör saklanır:

  s_inputs  (1, N, 384) fp32    difüzyona doğrudan gider
  s_trunk   (1, N, 384) fp32    difüzyona ve koşullamaya gider
  z_trunk   (1, N, N, 128) fp32 yalnız koşullamanın girdisi

`relative_position_encoding` saklanmaz: `boltz2.py:424` uyarınca yalnız özniteliklerden gelir, yeniden hesabı
1,3 ms ve çıktısı birebir aynıdır. `diffusion_conditioning` çıktısı (52 MB/vaka) da saklanmaz, eğitimde yeniden
hesaplanır (kompleks başına yaklaşık 30 ms; `diffusion_multiplicity` 32 ile örnek başına yaklaşık 1 ms).
Böylece vaka başına 27,5 MB (çıktıyı saklamak 52 MB olurdu) ve sayısal fark yoktur.

Öznitelikler (`feats`) saklanmaz: CPU'da aynı tohumla yeniden üretilir (`structure.build_target`, `crop`,
`featurize`), çıktısı belirlenimcidir. Önbellek yalnız GPU'da üretilebilen parçayı taşır.

  ft_cache.py build  --ids IDS --cases CASES --out WORK/<damga>_ft_cache [--limit N]
  ft_cache.py verify --ids IDS --cases CASES --cache WORK/<damga>_ft_cache [--limit N]

  ft_cache.py frame-scan --targets targets.npz --cases CASES --out artifacts/<damga>_ft_frame_scan \
      --train train_ids_ok.txt --val val_ids_ok.txt [--workers N]

`frame-scan`: bütün hedeflerde ligand ile sabit reseptör arasındaki en küçük uzaklık (`ft_train.check_frame`
ölçütü); dışında kalanlar listeden çıkarılır (`*_ids_ok2.txt`).

`verify`: önbellekten okunan tensörlerle yeniden kurulan koşullama, motorun `dock` yolundaki koşullamayla
karşılaştırılır (Plan 5 Görev 1 eşdeğerlik denetimi). Fark varsa çıkış kodu 3.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

BUILD_SEED = 20261101  # ft_data.py ile aynı; öznitelikler bu tohumla yeniden üretilir
CONFIG = ROOT / "configs/kite2_v1.json"
KEYS = ("s_inputs", "s_trunk", "z_trunk")


class _Stop(Exception):
    """Gövde bittiğinde örneklemeyi durdurur (örnekleme yapılmaz)."""


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def case_inputs(case: Path):
    from kite2.engine import inputs as inp
    return inp.with_prep(inp.CaseInputs(receptor_pdb=case / "reseptor_hazirlanmis.pdb",
                                        box_json=case / "docking_girdileri/box.json",
                                        query_sdf=case / "docking_girdileri/query.sdf"))


def build_feats(case: Path, cfg, canon, mol_dir: Path, seed: int = BUILD_SEED):
    """CPU: öznitelikler ve kutu. Eğitimde de aynı yoldan üretilir (önbellekte saklanmaz)."""
    from kite2.engine import crop, featurize, inputs as inp, structure
    ci = case_inputs(case)
    box = inp.load_box(ci.box_json)
    kt = structure.build_target(ci, seed, mol_dir, canonicals=canon)
    cropped, _ = crop.pocket_crop(kt, box, cfg)
    feats = featurize.featurize(cropped, seed, featurize.molecules_for(cropped, canon, mol_dir))
    return kt, feats


class _Capture:
    """Gövde çıktısını yakalar: `diffusion_conditioning` girdisinden z_trunk, örnekleyiciden s_inputs/s_trunk."""

    def __init__(self, model):
        from kite2.engine import sampler
        self.model = model
        self.data = {}
        self._real_dc = model.diffusion_conditioning
        outer = self

        class Wrap(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, s_trunk=None, z_trunk=None, relative_position_encoding=None, feats=None, *a, **k):
                if s_trunk is None and a:  # checkpoint konumsal çağırır
                    s_trunk, z_trunk, relative_position_encoding, feats = (list(a) + [None] * 4)[:4]
                outer.data["z_trunk"] = z_trunk
                outer.data["rel_pos"] = relative_position_encoding
                out = self.inner(s_trunk=s_trunk, z_trunk=z_trunk,
                                 relative_position_encoding=relative_position_encoding, feats=feats)
                outer.data["conditioning"] = out
                return out

        model.diffusion_conditioning = Wrap(self._real_dc)
        self._real_sample = sampler.kite_sample

        def stop(module, **kw):
            outer.data["s_inputs"] = kw.get("s_inputs")
            outer.data["s_trunk"] = kw.get("s_trunk")
            raise _Stop()

        sampler.kite_sample = stop

    def close(self):
        from kite2.engine import sampler
        self.model.diffusion_conditioning = self._real_dc
        sampler.kite_sample = self._real_sample

    def run(self, feats, cfg, seed: int = BUILD_SEED) -> dict:
        from kite2.engine import driver
        self.data.clear()
        batch = driver.to_device(feats.batch)
        self.data["batch"] = batch  # rel_pos ve koşullama aygıttaki öznitelikleri ister
        try:
            driver.predict(self.model, batch, cfg.inference_settings(), seed,
                           feats.fixed_coords.cuda(), feats.fixed_mask.cuda())
        except _Stop:
            pass
        missing = [k for k in KEYS if not torch.is_tensor(self.data.get(k))]
        if missing:
            raise RuntimeError(f"gövde çıktısı yakalanamadı: {missing}")
        return self.data


def cache_path(root: Path, pid: str) -> Path:
    return root / pid[:2] / f"{pid}.pt"


def use_kernels(cfg) -> bool:
    """`KITE2_NO_KERNELS=1`: cuEquivariance çekirdekleri kapalı (TRUBA ve CUDA 12 derlemesi; Plan 4'teki
    `kite2_v1_nokernels.json` ile aynı sapma). Öznitelik ve kırpma ayarları değişmez."""
    return bool(cfg.use_kernels) and os.environ.get("KITE2_NO_KERNELS") != "1"


def load_model(cfg, cache_dir=None):
    """Boltz-2 modeli; `cache_dir` verilirse o ağırlık önbelleği (ince ayarlı ağırlık)."""
    from kite2.engine import driver, fastload
    driver.require_cuda()
    return fastload.load_fast(cache_dir=Path(cache_dir) if cache_dir else fastload.CACHE_DIR,
                              settings=cfg.inference_settings(), use_kernels=use_kernels(cfg))


def cmd_build(a) -> int:
    from boltz.data.mol import load_canonicals
    from kite2.engine.config import load_config

    cfg = load_config(CONFIG)
    out, cases, mol_dir = Path(a.out), Path(a.cases), Path(a.mol_dir)
    out.mkdir(parents=True, exist_ok=True)
    ids = Path(a.ids).read_text(encoding="utf-8").split()
    if a.limit:
        ids = ids[:a.limit]
    canon = load_canonicals(mol_dir)
    model = load_model(cfg)
    cap = _Capture(model)
    t0 = time.perf_counter()
    done, skipped, fails, sizes, secs = 0, 0, [], [], []
    try:
        for k, pid in enumerate(ids):
            p = cache_path(out, pid)
            if p.exists() and not a.force:
                skipped += 1
                continue
            t1 = time.perf_counter()
            try:
                _, feats = build_feats(cases / pid, cfg, canon, mol_dir)
                d = cap.run(feats, cfg)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                torch.save({k2: d[k2].detach().to("cpu") for k2 in KEYS}, tmp)
                tmp.replace(p)
                sizes.append(p.stat().st_size)
                secs.append(time.perf_counter() - t1)
                done += 1
            except Exception as e:  # noqa: BLE001
                fails.append(dict(id=pid, err=f"{type(e).__name__}: {e}"[:200]))
            if a.progress and (k + 1) % a.progress == 0:
                el = time.perf_counter() - t0
                print(f"{k + 1}/{len(ids)} yazilan {done} atlanan {skipped} hata {len(fails)} ({el:.0f} s)",
                      flush=True)
    finally:
        cap.close()
    rep = dict(n_requested=len(ids), n_written=done, n_skipped=skipped, n_fail=len(fails),
               bytes_per_case=dict(mean=int(np.mean(sizes)) if sizes else 0,
                                   max=int(np.max(sizes)) if sizes else 0,
                                   total=int(np.sum(sizes)) if sizes else 0),
               seconds_per_case=dict(mean=round(float(np.mean(secs)), 3) if secs else 0,
                                     median=round(float(np.median(secs)), 3) if secs else 0),
               keys=list(KEYS), build_seed=BUILD_SEED, config=str(CONFIG), config_sha256=sha256_file(CONFIG),
               use_kernels=use_kernels(cfg),
               failures=fails[:50],
               env=dict(script_sha256=sha256_file(__file__), python=platform.python_version(),
                        torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                        seconds=round(time.perf_counter() - t0, 1)))
    (out / "cache_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("n_requested", "n_written", "n_skipped", "n_fail", "bytes_per_case",
                                          "seconds_per_case")}, ensure_ascii=False))
    return 0


def cmd_verify(a) -> int:
    """Eşdeğerlik: önbellekten kurulan koşullama, motorun dock yolundaki koşullamayla aynı olmalı."""
    from boltz.data.mol import load_canonicals
    from kite2.engine.config import load_config

    cfg = load_config(CONFIG)
    cache, cases, mol_dir = Path(a.cache), Path(a.cases), Path(a.mol_dir)
    ids = [i for i in Path(a.ids).read_text(encoding="utf-8").split() if cache_path(cache, i).exists()]
    if a.limit:
        ids = ids[:a.limit]
    if not ids:
        raise SystemExit("E_NO_CACHE: denetlenecek önbellek yok")
    canon = load_canonicals(mol_dir)
    model = load_model(cfg)
    cap = _Capture(model)
    rows, bad = [], []
    try:
        for pid in ids:
            _, feats = build_feats(cases / pid, cfg, canon, mol_dir)
            ref = cap.run(feats, cfg)  # motorun kendi yolu
            ref_cond = ref["conditioning"]  # (q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias)
            batch = ref["batch"]
            stored = torch.load(cache_path(cache, pid), map_location="cuda", weights_only=True)
            # 1. saklanan tensörler motorun ürettiğiyle birebir aynı mı
            same_store = {k: bool(torch.equal(stored[k], ref[k].detach())) for k in KEYS}
            # 2. önbellekten koşullama yeniden kurulur: rel_pos özniteliklerden, sonra aynı modül
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                rel = model.rel_pos(batch)
                same_rel = bool(torch.equal(rel, ref["rel_pos"]))
                rebuilt = model.diffusion_conditioning.inner(
                    s_trunk=stored["s_trunk"], z_trunk=stored["z_trunk"],
                    relative_position_encoding=rel, feats=batch)
            names = ("q", "c", "to_keys", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")
            diffs = {n: float((v.float() - w.float()).abs().max())
                     for n, v, w in zip(names, ref_cond, rebuilt) if torch.is_tensor(v) and torch.is_tensor(w)}
            worst = max(diffs.values()) if diffs else float("nan")
            ok = all(same_store.values()) and same_rel and diffs and worst == 0.0
            rows.append(dict(id=pid, same_store=same_store, same_rel=same_rel, max_diff=diffs))
            if not ok:
                bad.append(pid)
            print(f"{pid}: saklanan birebir {all(same_store.values())}, rel_pos birebir {same_rel}, "
                  f"koşullama azami fark {worst:.3e}, karşılaştırılan tensör {len(diffs)}")
    finally:
        cap.close()
    print(json.dumps(dict(n=len(rows), n_bad=len(bad), bad=bad[:10]), ensure_ascii=False))
    return 0 if not bad else 3


def neighbor_consistency(ref_pos: np.ndarray, target: np.ndarray, near: float = 2.7, lo: float = 0.9,
                         hi: float = 3.1) -> float:
    """Boltz referans konformerinde birbirine yakın atom çiftleri (1-2 ve 1-3, `near` Å altı) kristal hedefte de
    yakın mı? `target`: (n_sym, n_lig, 3) Boltz atom sırasında. Atom sırası yanlışsa oran düşer. Simetri
    eşleşmelerinin her biri sağlamalıdır; en kötüsü döner. Çift yoksa 1,0."""
    iu = np.triu_indices(len(ref_pos), k=1)
    d_ref = np.linalg.norm(ref_pos[iu[0]] - ref_pos[iu[1]], axis=1)
    sel = (d_ref > 0.5) & (d_ref < near)
    if not sel.any():
        return 1.0
    worst = 1.0
    for t in target:
        d_t = np.linalg.norm(t[iu[0][sel]] - t[iu[1][sel]], axis=1)
        worst = min(worst, float(((d_t > lo) & (d_t < hi)).mean()))
    return worst


def cmd_check_targets(a) -> int:
    """Hedeflerin Boltz atom sırasında doğruluğunu bağımsız denetler (GPU gerekmez).
    1. Boltz `ref_element` ile sorgu molekülünün `ligand_atom_order` ile sıralanmış elementleri aynı mı?
    2. Boltz referans konformerindeki yakın çiftler kristal hedefte de yakın mı (`neighbor_consistency`)?
    Referans konformeri kullanılabilir değilse (bağ uzunlukları makul değil: RDKit ETKDG başarısız, rastgele
    koordinat) 2. denetim o vaka için atlanır ve ayrıca sayılır."""
    import ft_data as fd
    from boltz.data.mol import load_canonicals
    from kite2.engine.config import load_config

    cfg = load_config(CONFIG)
    cases, mol_dir = Path(a.cases), Path(a.mol_dir)
    targets = fd.load_targets(a.targets)
    ids = sorted(targets)
    rng = np.random.default_rng(a.seed)
    ids = [ids[i] for i in rng.choice(len(ids), size=min(a.n, len(ids)), replace=False)]
    canon = load_canonicals(mol_dir)
    rows, bad = [], []
    for pid in ids:
        try:
            kt, feats = build_feats(cases / pid, cfg, canon, mol_dir)
        except Exception as e:  # noqa: BLE001
            rows.append(dict(id=pid, error=f"{type(e).__name__}: {e}"[:100]))
            continue
        q = feats.query_atoms.numpy()
        order = np.asarray(kt.ligand_atom_order, dtype=np.int64)
        ref_pos = feats.batch["ref_pos"][0, q].float().numpy()
        ref_el = feats.batch["ref_element"][0, q].argmax(-1).numpy()
        el_q = np.array([kt.query_mol.GetAtomWithIdx(int(o)).GetAtomicNum() for o in order])
        inv = np.argsort(order)
        bond_d = np.array([np.linalg.norm(ref_pos[inv[b.GetBeginAtomIdx()]] - ref_pos[inv[b.GetEndAtomIdx()]])
                           for b in kt.query_mol.GetBonds()])
        ref_ok = bool(len(bond_d) and bond_d.min() > 0.9 and bond_d.max() < 2.1)
        cons = neighbor_consistency(ref_pos, targets[pid]) if ref_ok else None
        el_ok = bool(np.array_equal(ref_el, el_q))
        identity = bool(np.array_equal(order, np.arange(len(order))))
        # 3. Çerçeve: hedef ligand `fixed_coords` (reseptör çerçevesi) içinde reseptörle temas ediyor mu?
        fixed = feats.fixed_mask[0].numpy()
        rec = feats.fixed_coords[0].numpy()[fixed]
        tg = targets[pid].reshape(-1, 3)
        fd_min = float(np.linalg.norm(tg[:, None, :] - rec[None, :, :], axis=-1).min())
        frame_ok = 1.0 <= fd_min <= 6.0
        ok = el_ok and frame_ok and (cons is None or cons >= 0.95)
        rows.append(dict(id=pid, identity=identity, element_ok=el_ok, ref_ok=ref_ok, consistency=cons,
                         frame_dist=round(fd_min, 3), frame_ok=frame_ok))
        if not ok:
            bad.append(pid)
    done = [r for r in rows if "error" not in r]
    checked = [r for r in done if r["consistency"] is not None]
    rep = dict(n_sampled=len(ids), n_done=len(done), n_error=len(rows) - len(done),
               n_non_identity=sum(1 for r in done if not r["identity"]),
               element_mismatch=sum(1 for r in done if not r["element_ok"]),
               ref_conformer_unusable=sum(1 for r in done if not r["ref_ok"]),
               n_geometry_checked=len(checked),
               consistency=dict(min=min((r["consistency"] for r in checked), default=None),
                                mean=round(float(np.mean([r["consistency"] for r in checked])), 4) if checked else None,
                                below_0_95=sum(1 for r in checked if r["consistency"] < 0.95)),
               non_identity_consistency=[round(r["consistency"], 3) for r in checked if not r["identity"]],
               frame=dict(bad=sum(1 for r in done if not r["frame_ok"]),
                          min=min((r["frame_dist"] for r in done), default=None),
                          max=max((r["frame_dist"] for r in done), default=None)),
               bad=bad[:20], seed=a.seed, targets=str(a.targets), script_sha256=sha256_file(__file__))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(report=rep, rows=rows), indent=1, ensure_ascii=False),
                               encoding="utf-8")
    return 0 if not bad else 3


# Plan 5 B3 çapraz denetim ölçütü (28.10.2026, TRUBA provasından ve MN5 önbelleğinden ÖNCE yazıldı; sonuca bakılarak
# değiştirilmez). Farklı donanım ve çekirdekte bayt eşitliği beklenmez; ölçü aşağı akış etkisidir: dizüstünde aynı
# ağırlık, aynı kompleksler ve aynı gürültüyle `ft_eval.py` atom başına RMS hatası, iki önbellekle. Her sigmada bağıl
# fark en çok CROSS_SIGMA_REL_TOL. Asıl karşılaştırma aynı çekirdek ayarındadır (TRUBA ve CUDA 12: dizüstü çekirdeksiz
# önbellekle; MN5 CUDA 13 çekirdekli: dizüstü çekirdekli önbellekle). Tensör farkları yalnız betimleyicidir.
CROSS_SIGMA_REL_TOL = 0.05


def tensor_diff(a: dict, b: dict) -> dict:
    """İki önbellek kaydı arasında tensör başına bağıl L2 fark ve azami mutlak fark (betimleyici)."""
    out = {}
    for k in KEYS:
        x, y = a[k].float(), b[k].float()
        if x.shape != y.shape:
            out[k] = dict(shape_mismatch=[list(x.shape), list(y.shape)])
            continue
        d = x - y
        out[k] = dict(rel_l2=float(d.norm() / x.norm().clamp(min=1e-12)), max_abs=float(d.abs().max()))
    return out


def eval_agreement(ea: dict, eb: dict, tol: float = CROSS_SIGMA_REL_TOL) -> dict:
    """İki `ft_eval.py` çıktısı (aynı ağırlık, aynı gürültü, farklı önbellek): sigma başına bağıl hata farkı ve karar.
    Bağımsız değişkenler (kimlikler hariç önbellek), kompleks sayısı ve atlanan kompleks de denetlenir."""
    keys = ("ids", "targets", "formulation", "sigmas", "n_noise", "seed", "limit", "weights")
    same_args = {k: ea["args"].get(k) == eb["args"].get(k) for k in keys}
    w = ea["args"]["weights"][0]
    ra, rb = ea["results"][w]["by_sigma"], eb["results"][w]["by_sigma"]
    rel = {s: abs(rb[s]["rmsd_out"] - ra[s]["rmsd_out"]) / ra[s]["rmsd_out"] for s in ra}
    skipped = (ea["results"][w]["skipped"], eb["results"][w]["skipped"])
    ok = all(same_args.values()) and ea["n"] == eb["n"] and skipped == (0, 0) and set(ra) == set(rb)
    return dict(rel_diff=rel, tol=tol, same_args=same_args, n=(ea["n"], eb["n"]), skipped=skipped,
                passes=bool(ok and all(v <= tol for v in rel.values())))


def cmd_compare(a) -> int:
    """B3 çapraz denetimi: iki önbellek klasörü (tensörler, betimleyici) ve isteğe bağlı iki `ft_eval.py` çıktısı
    (karar, `CROSS_SIGMA_REL_TOL`)."""
    ids = [i for i in Path(a.ids).read_text(encoding="utf-8").split()
           if cache_path(Path(a.a), i).exists() and cache_path(Path(a.b), i).exists()]
    rows = {}
    for pid in ids:
        ta = torch.load(cache_path(Path(a.a), pid), map_location="cpu", weights_only=True)
        tb = torch.load(cache_path(Path(a.b), pid), map_location="cpu", weights_only=True)
        rows[pid] = tensor_diff(ta, tb)
    summary = {k: dict(rel_l2_median=float(np.median([r[k]["rel_l2"] for r in rows.values() if "rel_l2" in r[k]])),
                       rel_l2_max=float(np.max([r[k]["rel_l2"] for r in rows.values() if "rel_l2" in r[k]])))
               for k in KEYS} if rows else {}
    rep = dict(a=str(a.a), b=str(a.b), n_common=len(ids), tensors=summary, rows=rows)
    if a.eval_a and a.eval_b:
        ea = json.loads(Path(a.eval_a).read_text(encoding="utf-8"))
        eb = json.loads(Path(a.eval_b).read_text(encoding="utf-8"))
        rep["eval"] = eval_agreement(ea, eb)
        rep["eval"]["files"] = [str(a.eval_a), str(a.eval_b)]
    rep["script_sha256"] = sha256_file(__file__)
    print(json.dumps({k: rep[k] for k in rep if k != "rows"}, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if rep.get("eval", {}).get("passes", True) else 3


def receptor_contact(rec: np.ndarray, target: np.ndarray) -> dict:
    """Hedef ligand ile sabit reseptör atomları arasındaki en küçük uzaklık. `rec`: (n_rec, 3), `target`:
    (n_sym, n_lig, 3). Simetri eşleşmeleri aynı kristal koordinatların permütasyonudur; tekil satırlar alınır.
    `n_overlap`: en yakın reseptör atomu `FRAME_MIN` altında kalan ligand atomu sayısı (cevabın girdide olması)."""
    from ft_train import FRAME_MAX, FRAME_MIN
    tg = np.unique(target.reshape(-1, 3), axis=0)
    d = np.linalg.norm(tg[:, None, :] - rec[None, :, :], axis=-1)  # (n_lig, n_rec)
    near = d.min(axis=1)
    j = int(d.min(axis=0).argmin())
    dmin = float(near.min())
    return dict(frame_dist=dmin, n_overlap=int((near < FRAME_MIN).sum()), closest_rec=j,
                ok=bool(FRAME_MIN <= dmin <= FRAME_MAX))


_SCAN = {}  # fork ile işçilere geçen salt okunur durum (cfg, canon, hedefler)


def _scan_one(pid: str) -> dict:
    from kite2.engine import crop, inputs as inp, structure
    s = _SCAN
    try:
        ci = case_inputs(s["cases"] / pid)
        kt = structure.build_target(ci, BUILD_SEED, s["mol_dir"], canonicals=s["canon"])
        cropped, _ = crop.pocket_crop(kt, inp.load_box(ci.box_json), s["cfg"])
    except Exception as e:  # noqa: BLE001
        return dict(id=pid, error=f"{type(e).__name__}: {e}"[:150])
    # featurize ile aynı sabit atomlar: kırpılmış hedefin known_mask ve known_coords'u (featurize.py:109-112)
    known = np.nonzero(cropped.known_mask)[0]
    r = receptor_contact(cropped.known_coords[known], s["targets"][pid])
    st = cropped.target.structure
    i = int(known[r.pop("closest_rec")])
    res = int(np.searchsorted(st.residues["atom_idx"], i, side="right") - 1)
    ch = int(np.searchsorted(st.chains["atom_idx"], i, side="right") - 1)
    return dict(id=pid, frame_dist=round(r["frame_dist"], 3), n_overlap=r["n_overlap"], ok=r["ok"],
                closest_res=str(st.residues["name"][res]), closest_mol_type=int(st.chains["mol_type"][ch]),
                n_fixed=int(len(known)))


def cmd_frame_scan(a) -> int:
    """Bütün hedeflerde çerçeve taraması (GPU gerekmez; öznitelik üretilmez). Sabit atomlar eğitimdeki gibi
    `structure.build_target` ve `crop.pocket_crop` ile kurulur; `ft_train.check_frame` ile aynı ölçüt
    ([FRAME_MIN, FRAME_MAX] Å). Dışında kalanlar ve kurulamayanlar `--train`/`--val` listelerinden çıkarılır."""
    import multiprocessing as mp

    import ft_data as fd
    from boltz.data.mol import load_canonicals
    from ft_train import FRAME_MAX, FRAME_MIN
    from kite2.engine.config import load_config

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    targets = fd.load_targets(a.targets)
    ids = sorted(targets)
    if a.limit:
        ids = ids[:a.limit]
    _SCAN.update(cfg=load_config(CONFIG), canon=load_canonicals(a.mol_dir), targets=targets,
                 cases=Path(a.cases), mol_dir=Path(a.mol_dir))
    t0 = time.perf_counter()
    rows = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap(_scan_one, ids, chunksize=8)):
            rows.append(r)
            if a.progress and (k + 1) % a.progress == 0:
                print(f"{k + 1}/{len(ids)} ({time.perf_counter() - t0:.0f} s)", flush=True)
    good = {r["id"] for r in rows if r.get("ok")}
    done = [r for r in rows if "error" not in r]
    bad = [r for r in done if not r["ok"]]
    with (out / "frame_scan.tsv").open("w", encoding="utf-8", newline="\n") as f:
        f.write("id\tframe_dist\tn_overlap\tclosest_res\tclosest_mol_type\tn_fixed\tok\terror\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in ("id", "frame_dist", "n_overlap", "closest_res",
                                                           "closest_mol_type", "n_fixed", "ok", "error")) + "\n")
    lists = {}
    for name, path in (("train", a.train), ("val", a.val)):
        if not path:
            continue
        src = Path(path).read_text(encoding="utf-8").split()
        kept = [i for i in src if i in good]
        text = "".join(i + "\n" for i in kept)
        (out / f"{name}_ids_ok2.txt").write_text(text, encoding="utf-8", newline="\n")
        lists[name] = dict(source=str(path), source_sha256=sha256_file(path), n_source=len(src), n_kept=len(kept),
                           removed=sorted(set(src) - good), sha256=fd.sha256_text(text))
    dists = np.array([r["frame_dist"] for r in done])
    rep = dict(n_scanned=len(ids), n_done=len(done), n_error=len(rows) - len(done), n_bad=len(bad),
               rule=dict(lo=FRAME_MIN, hi=FRAME_MAX, atoms="kırpılmış hedefin sabit atomları (featurize ile aynı)",
                         build_seed=BUILD_SEED, config=str(CONFIG), config_sha256=sha256_file(CONFIG)),
               frame_dist=dict(min=float(dists.min()), p01=float(np.percentile(dists, 1)),
                               median=float(np.median(dists)), p99=float(np.percentile(dists, 99)),
                               max=float(dists.max())) if len(dists) else None,
               bad=sorted(bad, key=lambda r: r["frame_dist"]),
               errors=[r for r in rows if "error" in r][:50], lists=lists,
               inputs=dict(targets=str(a.targets), targets_sha256=sha256_file(a.targets), cases=str(a.cases)),
               env=dict(script_sha256=sha256_file(__file__), python=platform.python_version(),
                        workers=a.workers, seconds=round(time.perf_counter() - t0, 1)))
    (out / "frame_scan_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("n_scanned", "n_done", "n_error", "n_bad", "frame_dist")},
                     ensure_ascii=False))
    for name, v in lists.items():
        print(f"{name}: {v['n_source']} -> {v['n_kept']} (çıkarılan {len(v['removed'])})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("--a", required=True, help="başvuru önbelleği (dizüstü)")
    cp.add_argument("--b", required=True, help="denetlenen önbellek (TRUBA ya da MN5)")
    cp.add_argument("--ids", required=True)
    cp.add_argument("--eval-a", default=None, help="ft_eval.py --cache A çıktısı")
    cp.add_argument("--eval-b", default=None, help="ft_eval.py --cache B çıktısı (aynı ağırlık ve gürültü)")
    cp.add_argument("--out", default=None)
    fs = sub.add_parser("frame-scan")
    fs.add_argument("--targets", required=True)
    fs.add_argument("--cases", required=True)
    fs.add_argument("--out", required=True)
    fs.add_argument("--train", default=None, help="süzülecek eğitim listesi (train_ids_ok.txt)")
    fs.add_argument("--val", default=None, help="süzülecek doğrulama listesi (val_ids_ok.txt)")
    fs.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
    fs.add_argument("--workers", type=int, default=8)
    fs.add_argument("--limit", type=int, default=None, help="yalnız duman denemesi")
    fs.add_argument("--progress", type=int, default=0)
    ck = sub.add_parser("check-targets")
    ck.add_argument("--targets", required=True)
    ck.add_argument("--cases", required=True)
    ck.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
    ck.add_argument("--n", type=int, default=300)
    ck.add_argument("--seed", type=int, default=20261128)
    ck.add_argument("--out", default=None)
    for name in ("build", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--ids", required=True)
        p.add_argument("--cases", required=True)
        p.add_argument("--mol-dir", default=str(Path.home() / "kite2_wsl/cache/boltz/mols"))
        p.add_argument("--limit", type=int, default=None)
        if name == "build":
            p.add_argument("--out", required=True)
            p.add_argument("--force", action="store_true")
            p.add_argument("--progress", type=int, default=0)
        else:
            p.add_argument("--cache", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        return cmd_compare(a)
    if a.cmd == "frame-scan":
        return cmd_frame_scan(a)
    if a.cmd == "check-targets":
        return cmd_check_targets(a)
    return cmd_build(a) if a.cmd == "build" else cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
