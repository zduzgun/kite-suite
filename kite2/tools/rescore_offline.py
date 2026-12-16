"""Plan 3B Görev 2 ve 3: mevcut KITE2 pozlarının ChemPLP ile çevrimdışı yeniden sıralanması (boltz_venv, GPU yok).

Girdi: bir `kite2_run.py` koşusunun `rows.jsonl`'u; her görevin `poses.sdf`'i süzgeçten geçen bütün örnekleri güven
sırasıyla taşır. Önceden sabitlenmiş seçenekler (Plan 3B):
  R0  Boltz güven puanı, özgün poz (bugünkü motor)
  R1  ChemPLP kesin puanı (uydurulmuş pozda), özgün poz yazılır
  R2  ChemPLP, Nelder-Mead cilasından sonra; cilalı poz yazılır
  R3  R2 sırası ile güven sırasının ortalaması; cilalı poz
  F2  havuz: cilalı örnekler + her örneğin üç ana eksen etrafında 180 derece çevrilip cilalanmış hali; en iyi ChemPLP
  F3  F2 havuzu; ChemPLP sırası ile adayın kaynak örneğinin güven sırası ortalaması
  R2c, F2c  R2 ve F2 seçimine motorun çakışma gidericisi (`refine.refine_clash`) son adım olarak (Plan 3B sapma 1:
      ilk koşuda cilalı seçimlerin bütün PB hataları `minimum_distance_to_protein` idi)
Cilalı ve çevrilmiş adaylar motorun süzgecinden (`filters.check`) geçmezse havuza girmez.

Her seçenek için `<out>/runs/<seçenek>/` altına `kite2_run.py` biçiminde koşu klasörü yazılır (`rows.jsonl`, görev
başına `result.json` ve top-1'i ilk kayıt olan `poses.sdf`); değerlendirme `tools/pilot_report.py` ile docking
kollarıyla aynı yoldan yapılır. Seçim kristal ligandı görmez; kristal yalnız sonradan, `candidates.jsonl`'daki tavan
(oracle) RMSD'leri için okunur. `wall_s` özgün görevin süresidir; yeniden sıralama süresi ayrıca `rescore_s` olarak
yazılır.

  rescore_offline.py --rows RUN/rows.jsonl --out artifacts/<damga>_rescore_offline
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
INPUTS = ROOT / "data/bench_f/inputs"
VARIANTS = ("R0", "R1", "R2", "R3", "F2", "F3", "R2c", "F2c")


def _ranks(values):
    """Küçük değer 1. sıra; eşitlikte giriş sırası."""
    order = np.argsort(np.asarray(values, dtype=np.float64), kind="mergesort")
    r = np.empty(len(order), dtype=np.int64)
    r[order] = np.arange(1, len(order) + 1)
    return r


def _with_xyz(mol, heavy_xyz):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, p in enumerate(np.asarray(heavy_xyz, dtype=np.float64)):
        conf.SetAtomPosition(i, Point3D(*p))
    return m


def rescore_case(run_dir: Path, case_dir: Path):
    """Bir görevin aday havuzu ve seçenek seçimleri. Dönüş: (adaylar, seçimler, süreler)."""
    from rdkit import Chem
    from kite2.engine import filters
    from kite2.engine.inputs import read_query
    from kite2.score.rescore import CasePaths, CaseScorer, flip_candidates

    t0 = time.perf_counter()
    query = read_query(case_dir / "docking_girdileri" / "query.sdf")
    mols = [m for m in Chem.SDMolSupplier(str(run_dir / "poses.sdf"), removeHs=False) if m is not None]
    scorer = CaseScorer(CasePaths.from_case_dir(case_dir))
    lig_elem = [scorer.lig.mol.GetAtomWithIdx(int(i)).GetSymbol() for i in scorer.lig.heavy]
    for m in mols:  # poz atomu k = Ligand.heavy[k] (rescore.py başlığı)
        if [a.GetSymbol() for a in m.GetAtoms()] != lig_elem:
            raise ValueError(f"{case_dir.name}: poz atom sırası sorguyla uyuşmuyor")
    t_setup = time.perf_counter() - t0
    cands = []  # dict: kind, sample, conf_rank, score, xyz, filter
    for conf_rank, m in enumerate(mols, start=1):
        xyz = m.GetConformer().GetPositions()
        s = int(m.GetProp("KITE2_SAMPLE"))
        fit = scorer.score(xyz)
        cands.append(dict(kind="orig", sample=s, conf_rank=conf_rank, score=fit["score"], fit_rmsd=fit["fit_rmsd"],
                          xyz=xyz, mol=m, filter="ok"))
        for kind, start in [("polish", xyz)] + [(f"flip{i}", f) for i, f in enumerate(flip_candidates(xyz))]:
            p = scorer.polish(start)
            pm = filters.repair_pseudo_stereo(query, _with_xyz(m, p["heavy_xyz"]))
            ok, reason = filters.check(query, pm)
            cands.append(dict(kind=kind, sample=s, conf_rank=conf_rank, score=p["score"], fit_rmsd=p["fit_rmsd"],
                              xyz=pm.GetConformer().GetPositions(), mol=pm, filter=reason if not ok else "ok",
                              hit_budget=p["hit_budget"]))
    t_all = time.perf_counter() - t0

    orig = [c for c in cands if c["kind"] == "orig"]
    pol = [c for c in cands if c["kind"] == "polish" and c["filter"] == "ok"]
    pool = [c for c in cands if c["kind"] != "orig" and c["filter"] == "ok"]
    picks = {"R0": orig[0], "R1": min(orig, key=lambda c: c["score"])}
    if pol:
        picks["R2"] = min(pol, key=lambda c: c["score"])
        r_s, r_c = _ranks([c["score"] for c in pol]), _ranks([c["conf_rank"] for c in pol])
        picks["R3"] = pol[int(np.lexsort(([c["score"] for c in pol], r_s + r_c))[0])]
    if pool:
        picks["F2"] = min(pool, key=lambda c: c["score"])
        r_s, r_c = _ranks([c["score"] for c in pool]), _ranks([c["conf_rank"] for c in pool])
        picks["F3"] = pool[int(np.lexsort(([c["score"] for c in pool], r_s + r_c))[0])]
    for v in ("R2", "R3", "F2", "F3"):  # cilalı aday kalmadıysa özgün güven seçimi (motorun bugünkü pozu)
        picks.setdefault(v, orig[0])
    # Plan 3B sapma 1: R2 ve F2 seçimine motorun mevcut çakışma gidericisi (Plan 3 Görev 2) son adım olarak uygulanır;
    # süzgeci bozarsa seçilen poz olduğu gibi kalır (dock.py ile aynı kural).
    from kite2.engine import refine
    rec_atoms = refine.receptor_atoms(case_dir / "reseptor_hazirlanmis.pdb")
    for v in ("R2", "F2"):
        c = picks[v]
        rmol, info = refine.refine_clash(c["mol"], rec_atoms)
        rmol = filters.repair_pseudo_stereo(query, rmol)
        ok, reason = filters.check(query, rmol)
        picks[v + "c"] = dict(c, kind=c["kind"] + "+clash", mol=rmol if ok else c["mol"],
                              refine=dict(info, reverted=None if ok else reason))
    t_all = time.perf_counter() - t0
    return cands, picks, dict(setup_s=round(t_setup, 3), total_s=round(t_all, 3), n_candidates=len(cands))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from kite2.engine import writer
    from kite2.eval.rmsd import mapped_rmsd

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(l) for l in Path(a.rows).read_text(encoding="utf-8").splitlines() if l.strip()]
    run_rows = {v: [] for v in VARIANTS}
    cand_f = (out / "candidates.jsonl").open("w", encoding="utf-8")
    for r in rows:
        src = Path(r["run_dir"])
        res = json.loads((src / "result.json").read_text(encoding="utf-8")) if (src / "result.json").is_file() else None
        ok = res is not None and res.get("status") == "ok"
        if ok:
            cands, picks, timing = rescore_case(src, INPUTS / r["pdb_id"])
            xtal = INPUTS / r["pdb_id"] / "kristal_ligand.sdf"
            for c in cands + list(picks.values()):  # tavan ve günlük için; seçimden sonra
                try:
                    c["rmsd_A"] = round(float(mapped_rmsd(c["mol"], xtal)), 4)
                except ValueError:
                    c["rmsd_A"] = None
            cand_f.write(json.dumps(dict(pdb_id=r["pdb_id"], timing=timing,
                                         picks={v: [c["kind"], c["sample"]] for v, c in picks.items()},
                                         candidates=[{k: c[k] for k in ("kind", "sample", "conf_rank", "score",
                                                                        "fit_rmsd", "filter", "rmsd_A")}
                                                     for c in cands])) + "\n")
            cand_f.flush()
            print(r["pdb_id"], timing["total_s"], {v: c["rmsd_A"] for v, c in picks.items()}, flush=True)
        for v in VARIANTS:
            dst = out / "runs" / v / src.name
            dst.mkdir(parents=True, exist_ok=True)
            if res is not None:
                rr = dict(res)
                if ok:
                    c = picks[v]
                    rr["rescore"] = dict(variant=v, kind=c["kind"], sample=c["sample"], chemplp=c["score"],
                                         **timing)
                    common = {"KITE2_RANK_BY": f"offline_{v}", "KITE2_SEED": int(r["seed"])}
                    writer.write_poses(dst, [(c["mol"], {"KITE2_SAMPLE": c["sample"], "KITE2_CHEMPLP": c["score"],
                                                         "KITE2_KIND": c["kind"]})], common)
                writer.write_result(dst, rr)
            nr = dict(r, run_dir=str(dst))
            if ok:
                nr["rescore_s"] = timing["total_s"]
            run_rows[v].append(nr)
    cand_f.close()
    for v in VARIANTS:
        (out / "runs" / v / "rows.jsonl").write_text("".join(json.dumps(x) + "\n" for x in run_rows[v]),
                                                     encoding="utf-8")
    shutil.copy(Path(a.rows), out / "source_rows.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
