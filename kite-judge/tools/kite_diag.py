"""K3 hata tanısı (dev, kapı değil): KITE'in top-1'de kaçırdığı vaka-tohumlar arama mı skor mu?

Kullanıcı kararı 05.10.2026: referans "doğru poz" yalnız Vina pozlarıdır; kristal koordinatı hiçbir pozun başlangıcı
olmaz (AGENTS: kristal yalnız RMSD ölçümünde, evalkit üzerinden). Her vakada R05 havuzunun üç tohum dosyasındaki tüm
Vina pozlarından RMSD <= 2 Å olanlar ligand modeline uydurulur (lig.fit), ChemPLP ızgarasında dock ile aynı cilayla
(Numba Nelder-Mead, bütçe 5000) cilalanır ve kesin skorlanır; cila sonrası RMSD <= 2 Å kalanların en iyi kesin skoru
E_ref'tir. Sınıflar (KITE top-1 RMSD > 2 Å olan her vaka-tohum için):
  siralama : KITE'in en çok 9 pozundan biri <= 2 Å (bulundu, ilk sıraya çıkmadı)
  arama    : 9 pozda yok; E_ref < KITE top-1 kesin skoru (skor doğruyu tercih ediyor, arama bulamadı)
  skor     : 9 pozda yok; E_ref >= KITE top-1 kesin skoru (skor yanlış pozu tercih ediyor)
  kayma    : yakın Vina pozu var ama cilada hepsi 2 Å dışına kayıyor (yakın poz ChemPLP minimumu değil)
  belirsiz : Vina'nın da <= 2 Å pozu yok (referans yok)
  hata     : KITE poz üretmedi
Sonuçlar hiçbir aramaya, ayara ya da kapıya girmez; test kümesi kullanılmaz.
Kullanım: PYTHONPATH=src:tools ~/kite_wsl/venv/bin/python tools/kite_diag.py --k3 artifacts/<UTC>_k3 --out artifacts
"""
import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from kitedock import SOURCE_DIGEST, evalkit  # noqa: E402

SUCCESS_A = 2.0
POLISH = 5000
CLASSES = ("basari", "siralama", "arama", "skor", "kayma", "belirsiz", "hata")


def classify(kite_rmsds, e_top1, vina_near, e_ref):
    """kite_rmsds: KITE pozlarının RMSD'leri (sıra ile); e_top1: KITE top-1 kesin skor; vina_near: <= 2 Å Vina pozu
    sayısı; e_ref: cila sonrası <= 2 Å kalan en iyi kesin skor (yoksa None)."""
    if not kite_rmsds or e_top1 is None:
        return "hata"
    if kite_rmsds[0] <= SUCCESS_A:
        return "basari"
    if any(r <= SUCCESS_A for r in kite_rmsds[:9]):
        return "siralama"
    if vina_near == 0:
        return "belirsiz"
    if e_ref is None:
        return "kayma"
    return "arama" if e_ref < e_top1 else "skor"


def vina_heavy_poses(text, ctx):
    """Bir Vina dosyasındaki modellerin ağır atom koordinatları (sorgu ağır atom sırasında)."""
    out = []
    for block in evalkit.pdbqt_models(text):
        atoms = evalkit.pdbqt_atoms(block)
        out.append(np.array([evalkit.xyz_of(atoms[i]) for i in ctx.heavy_pos]))
    return out


def diag_case(ident, k3_study, vina_texts, seeds):
    from kitedock.dock import DockProblem
    from kitedock.fastlocal import refine_pose_fast
    case = evalkit.load_case(ident)
    ctx = evalkit.Context(case)
    pr = DockProblem.from_case(case)
    lig = pr.lig
    refs = []
    for s in seeds:
        for rank, h in enumerate(vina_heavy_poses(vina_texts[s], ctx), 1):
            r0 = ctx.rmsd(h)
            if r0 > SUCCESS_A:
                continue
            rv, tr, to, fit = lig.fit(h)
            p = refine_pose_fast(pr.ga.builder, pr.ga.scorer, rv, tr, to, max_evals=POLISH)
            refs.append(dict(seed=s, rank=rank, rmsd_vina=r0, fit_rmsd=fit, rmsd_polished=ctx.rmsd(p["xyz"][lig.heavy]),
                             exact=float(pr.exact.score(p["xyz"])), hit_budget=p["hit_budget"]))
    kept = [r for r in refs if r["rmsd_polished"] <= SUCCESS_A]
    e_ref = min((r["exact"] for r in kept), default=None)
    rows = []
    for s in seeds:
        d = Path(k3_study) / "runs" / ident / f"s{s}"
        rj = json.loads((d / "run.json").read_text(encoding="utf-8"))
        kr = [p["rmsd_A"] for p in evalkit.poses_rmsd((d / "poses.pdbqt").read_text(encoding="utf-8"), ctx)]
        e1 = rj["poses"][0]["exact"] if rj["poses"] else None
        rows.append(dict(id=ident, seed=s, cls=classify(kr, e1, len(refs), e_ref), kite_rmsd=kr[:9], e_top1=e1,
                         e_ref=e_ref, n_vina_near=len(refs), n_ref_kept=len(kept), n_tors=pr.ga.spec.n_tors,
                         n_heavy=len(lig.heavy), formal_charged=pr.formal_charged))
    return dict(id=ident, refs=refs, rows=rows)


def _task(args):
    return diag_case(*args)


def summarize(rows):
    def counts(rs):
        return {c: sum(r["cls"] == c for r in rs) for c in CLASSES}
    bins = (("0-3", 0, 3), ("4-7", 4, 7), ("8-11", 8, 11), ("12+", 12, 10 ** 6))
    gap = [r["e_top1"] - r["e_ref"] for r in rows if r["cls"] in ("arama", "skor")]
    return dict(n=len(rows), overall=counts(rows),
                by_tors={b: counts([r for r in rows if lo <= r["n_tors"] <= hi]) for b, lo, hi in bins},
                formal_charged=counts([r for r in rows if r["formal_charged"]]),
                e_gap_top1_minus_ref=dict(n=len(gap), median=float(np.median(gap)) if gap else None))


def main(argv=None):
    from kite_dev import _identity, _read, _vina_texts, _write, new_study
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k3", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    k3 = Path(a.k3).resolve()
    fz = _read(k3 / "protocol_freeze.json")
    if fz.get("selftest") or fz["identity"]["source_digest"] != SOURCE_DIGEST:
        raise RuntimeError("Tanı yalnız gerçek K3 çalışması ve aynı kaynak özetiyle yapılır")
    ids, seeds = fz["ids"], fz["seeds"]
    study = new_study(a.out, "diag")
    _write(study / "protocol.json", dict(k3_study=str(k3.relative_to(ROOT)), polish=POLISH, success_A=SUCCESS_A,
                                         classes=list(CLASSES), doc=__doc__, identity=_identity()))
    texts = _vina_texts(ids, seeds)
    jobs = [(i, str(k3), {s: texts[(i, s)] for s in seeds}, seeds) for i in ids]
    from kitedock.dock import _single_thread_env
    rows = []
    with _single_thread_env(), ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex, \
            open(study / "cases.jsonl", "w", encoding="utf-8") as f:
        for k, out in enumerate(ex.map(_task, jobs), 1):
            f.write(json.dumps(out, sort_keys=True) + "\n")
            rows += out["rows"]
            print(f"[{k}/{len(ids)}] {out['id']}: {[r['cls'] for r in out['rows']]}", flush=True)
    summ = summarize(rows)
    _write(study / "summary.json", summ)
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
