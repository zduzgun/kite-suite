"""Tek görev akışı: girdi -> yapı -> kırpma -> öznitelik -> örnekleme -> süzgeç -> sıralama -> çıktı.

Her başarısızlık `result.json`'da bir hata koduyla kaydedilir ve sıfırdan farklı çıkış kodu döner; sessiz geri
dönüş yoktur (DESIGN bölüm 5). Çıkış kodları: 0 başarılı, 2 girdi hatası, 3 geçerli örnek yok, 4 bellek taşması,
5 diğer.
"""
import hashlib
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from kite2 import __version__
from kite2.engine.driver import EngineError

ENVROOT = Path.home() / "kite2_wsl"
MOL_DIR = ENVROOT / "cache/boltz/mols"
E_NO_VALID_SAMPLE = "E_NO_VALID_SAMPLE"
E_INTERNAL = "E_INTERNAL"
INPUT_CODES = {"E_INPUT_MISSING", "E_BOX", "E_LIGAND_PARSE", "E_RECEPTOR_MAP", "E_RES_NUMBERING",
               "E_LIGAND_BUILD", "E_CONFORMER", "E_LIGAND_TOO_LARGE", "E_CONFIG", "E_CROP", "E_RESCORE_INPUT"}
EXIT = {"ok": 0, E_NO_VALID_SAMPLE: 3, "E_OOM": 4}


def exit_code(status: str) -> int:
    if status in INPUT_CODES:
        return 2
    return EXIT.get(status, 5)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protein_ca_indices(cropped) -> np.ndarray:
    """Kırpılmış yapıda koordinatı bilinen protein C-alfa atomları."""
    st = cropped.target.structure
    idx = []
    for ch in st.chains:
        if int(ch["mol_type"]) != 0:
            continue
        a0, n = int(ch["atom_idx"]), int(ch["atom_num"])
        idx.extend(i for i in range(a0, a0 + n) if str(st.atoms["name"][i]) == "CA" and cropped.known_mask[i])
    return np.asarray(idx, dtype=np.int64)


def run_dock(inputs, cfg, seed: int, out_dir: Path, model=None, canonicals=None, t0: float | None = None,
             mol_dir: Path = MOL_DIR, receptor=None, features: bool = False) -> int:
    """Görevi koşar, çıktıları `out_dir`'e yazar, çıkış kodunu döndürür. `model`, `canonicals` ve `receptor`
    (`structure.read_receptor` çıktısı) verilirse yeniden yüklenmez (tarama kipi). `features`: aday öznitelik
    kaydı (`kite2.engine.features`; yalnız `rescore="chemplp_flip"` ya da `"learned"`; seçim ve `poses.sdf`
    değişmez)."""
    from kite2.engine import base, crop, driver, fastload, featurize, filters, inputs as inp, kabsch, rank
    from kite2.engine import refine, rerank, sampler, structure, writer
    from kite2.engine.config import config_sha

    t0 = time.time() if t0 is None else t0
    inputs = inp.with_prep(inputs)  # Plan 3B: hazırlık dosyaları adla bulunur (yalnız rescore kullanır)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    mark = time.time()

    def lap(name):
        nonlocal mark
        now = time.time()
        timings[name] = round(now - mark, 4)
        mark = now

    result = {"status": None, "seed": int(seed), "kite2_version": __version__, "config": asdict(cfg),
              "config_sha": config_sha(cfg), "boltz_source_sha256": _sha256(base.SOURCE_JSON),
              "inputs": {k: str(v) for k, v in asdict(inputs).items()}}
    try:
        if features and cfg.rescore not in ("chemplp_flip", "learned"):
            raise EngineError("E_CONFIG: öznitelik kaydı yalnız rescore=chemplp_flip ya da learned ile")
        if features and cfg.skip_confidence:
            raise EngineError("E_CONFIG: öznitelik kaydı güven alanlarını ister; skip_confidence ile birlikte olmaz")
        base.verify_boltz_base()
        lap("verify_base")
        if cfg.rescore == "learned":  # model tahminden önce doğrulanır (SHA256, sütunlar; önbellekli)
            from kite2.engine import ranker
            bundle = ranker.load_bundle(cfg.ranker_model, cfg.ranker_sha256)
            lap("load_ranker")
        if model is None:
            driver.require_cuda()
            # Plan 5: ince ayarlı ağırlık yapılandırmadaysa oradan yüklenir (SHA256 denetimli); boşsa Boltz-2.
            weights = fastload.resolve_cache(cfg.weights_cache, cfg.weights_sha256)
            model = fastload.load_fast(cache_dir=weights, settings=cfg.inference_settings(),
                                       use_kernels=cfg.use_kernels)
            lap("load_model")
        if canonicals is None:
            from boltz.data.mol import load_canonicals
            canonicals = load_canonicals(mol_dir)
            lap("load_canonicals")
        box = inp.load_box(inputs.box_json)
        kt = structure.build_target(inputs, seed, mol_dir, canonicals=canonicals, receptor=receptor)
        lap("build")
        cropped, crop_report = crop.pocket_crop(kt, box, cfg)
        lap("crop")
        feats = featurize.featurize(cropped, seed, featurize.molecules_for(cropped, canonicals, mol_dir))
        lap("featurize")
        result["build"] = {k: kt.report[k] for k in ("protein_residues", "components_kept", "components_dropped",
                                                      "free_template_atoms", "query_heavy_atoms", "query_smiles")}
        result["crop"] = crop_report

        batch = driver.to_device(feats.batch)
        settings = cfg.inference_settings()
        extra = [sampler.chiral_potential()] if cfg.guidance == "chiral" else None
        steering = sampler.physical_steering() if cfg.guidance == "physical" else None
        if cfg.mode == "inpaint":
            out = driver.predict(model, batch, settings, seed, feats.fixed_coords.cuda(), feats.fixed_mask.cuda(),
                                 extra_potentials=extra, steering_override=steering,
                                 confidence=not cfg.skip_confidence, matmul=cfg.matmul_precision)
        else:
            out = driver.predict(model, batch, settings, seed, extra_potentials=extra, steering_override=steering,
                                 confidence=not cfg.skip_confidence, matmul=cfg.matmul_precision)
        import torch
        torch.cuda.synchronize()
        lap("predict")

        coords = out["coords"].float().cpu().numpy()
        scores = rank.sample_scores(out, feats.query_tokens)
        qa = feats.query_atoms.numpy()
        ca = protein_ca_indices(cropped) if cfg.mode == "free_kabsch" else None
        fixed_rmsd = out["diagnostics"].get("fixed_x0_rmsd")
        rec_atoms = refine.receptor_atoms(inputs.receptor_pdb) if cfg.refine == "clash" else None
        samples, poses = [], {}
        for s in range(coords.shape[0]):
            lig = coords[s][qa]
            info = {"sample": s, **scores[s]}
            if cfg.mode == "free_kabsch":
                lig, info["pocket_ca_rmsd"] = kabsch.align_ligand_by_pocket(coords[s][ca], cropped.known_coords[ca],
                                                                           lig)
            elif fixed_rmsd is not None:
                info["fixed_x0_rmsd"] = float(fixed_rmsd[s])
            if not np.all(np.isfinite(lig)):
                ok, reason = False, "nonfinite"
            else:
                mol = filters.repair_pseudo_stereo(kt.query_mol,
                                                   filters.pose_mol(kt.query_mol, lig, kt.ligand_atom_order))
                ok, reason = filters.check(kt.query_mol, mol)
                if ok and rec_atoms is not None:
                    rmol, rinfo = refine.refine_clash(mol, rec_atoms)
                    rmol = filters.repair_pseudo_stereo(kt.query_mol, rmol)
                    r_ok, r_reason = filters.check(kt.query_mol, rmol)
                    if r_ok:
                        mol = rmol
                    else:  # iyileştirme süzgeci bozduysa iyileştirilmemiş poz kalır
                        rinfo["reverted"] = r_reason
                    info["refine"] = rinfo
                    lig = mol.GetConformer().GetPositions()[np.asarray(kt.ligand_atom_order)]
                poses[s] = mol
            info["filter"] = reason
            info["ligand_centroid_box_dist"] = float(box.distance(lig.mean(0)[None])[0]) if ok else None
            samples.append(info)
        valid = [x["sample"] for x in samples if x["filter"] == "ok"]
        if cfg.skip_confidence:  # güven sırası yok: adaylar örnek sırasıyla cilalanır, seçimi ChemPLP yapar
            ranked = list(valid)
        else:
            ranked = rank.order(scores, valid, cfg.rank_by) if valid else []
        for r, s in enumerate(ranked, start=1):
            samples[s]["rank"] = r
        result["samples"] = samples
        result["n_valid"] = len(valid)
        lap("filter_rank")
        if not valid:
            raise EngineError(f"{E_NO_VALID_SAMPLE}: {len(samples)} örneğin hiçbiri süzgeçten geçmedi")
        keys = ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt", "fixed_x0_rmsd",
                "pocket_ca_rmsd")
        meta = lambda s: {k: samples[s][k] for k in keys if k in samples[s]}  # noqa: E731
        if cfg.rescore in ("chemplp_flip", "learned"):
            rec_atoms = rec_atoms if rec_atoms is not None else refine.receptor_atoms(inputs.receptor_pdb)
            keep_pool = [] if features else None
            choose = None
            if cfg.rescore == "learned":  # Plan 4: aynı havuz, seçimi öğrenilmiş sıralayıcı yapar
                from kite2.engine import features as fz
                metrics, trunk = fz.sample_metrics(out, feats.query_tokens), fz.trunk_summary(out, feats.query_tokens)

                def choose(pool):
                    t = time.perf_counter()
                    rows = fz.candidate_rows(pool, samples, metrics, {s: poses[s] for s in valid}, rec_atoms, box)
                    i, p = ranker.choose(bundle, rows, trunk)
                    return i, {"kind": bundle["kind"], "sha256": cfg.ranker_sha256, "p": p,
                               "s": round(time.perf_counter() - t, 4)}
            reranked, result["rescore"] = rerank.chemplp_flip(kt.query_mol, inputs, [(s, poses[s]) for s in ranked],
                                                              rec_atoms, keep_pool=keep_pool, choose=choose)
            lap("rescore")
            out_poses = [(m, {"KITE2_SAMPLE": s, "KITE2_SCORE": p["KITE2_CHEMPLP"], **p, **meta(s)})
                         for s, m, p in reranked]
            top1 = reranked[0][0]
        else:
            out_poses = [(poses[s], {"KITE2_SAMPLE": s, "KITE2_SCORE": scores[s][cfg.rank_by], **meta(s)})
                         for s in ranked]
            top1 = ranked[0]
        common = {"KITE2_RANK_BY": cfg.rank_by if cfg.rescore == "none" else cfg.rescore, "KITE2_MODE": cfg.mode,
                  "KITE2_CONFIG_SHA": result["config_sha"], "KITE2_SEED": int(seed), "KITE2_VERSION": __version__}
        writer.write_poses(out_dir, out_poses, common)
        lap("write")
        if features:
            from kite2.engine import features as fz
            rows = fz.candidate_rows(keep_pool, samples, fz.sample_metrics(out, feats.query_tokens),
                                     {s: poses[s] for s in valid}, rec_atoms, box)
            fz.write(out_dir, rows, keep_pool, fz.trunk_summary(out, feats.query_tokens), common)
            result["features"] = {"n_candidates": len(rows)}
            lap("features")
        result["top1_sample"] = top1
        result["status"] = "ok"
    except EngineError as e:
        result["status"], result["error"] = e.code, str(e)
    except Exception as e:  # noqa: BLE001
        import torch
        if isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e):
            result["status"], result["error"] = "E_OOM", str(e)[:500]
        else:
            result["status"], result["error"] = E_INTERNAL, f"{type(e).__name__}: {e}"
            result["traceback"] = traceback.format_exc()[-4000:]
    result["timings_s"] = timings
    result["wall_s_in_process"] = round(time.time() - t0, 4)
    result["exit_code"] = exit_code(result["status"])
    if result["status"] != "ok":
        for name in (writer.POSES, "features.jsonl", "candidates.sdf", "trunk.npy"):
            (out_dir / name).unlink(missing_ok=True)
    writer.write_result(out_dir, result)
    return result["exit_code"]
