"""Revizyon adım 2 (EVAL-01, EVAL-02, VALID-01): Boltz-2 Stage B görevlerinin KITE değerlendirici koduyla yeniden
değerlendirilmesi. KITE kodu ve arşivi SALT OKUNUR kullanılır (sys.path ile içe aktarma; hiçbir dosyaya yazılmaz).
Girdiler: BENCH_F_KOMPLEKSLER/05_HAM_CIKTILAR/<PDB>/<tohum>/BOLTZ2 (model, güven), 00_HAM_GIRDILER/<PDB>
(boltz_girdi.yaml, kristal_ligand.sdf), KITE/data/bench_f/raw/<PDB>-assembly1.cif.gz (kristal yapı),
KITE/artifacts/20261018T090226Z_bench_f3_residue_map_v3 (kalıntı eşlemesi; son Stage B koşusunun sürümü).
Değerlendiriciler (aynı tahmin koordinatları):
  E00   dondurulmuş: f3_rows_boltz.evaluate_task (KITE kodu, değiştirilmeden)
  E11   kayıt 24: f3_record24.evaluate_task_r24 (KITE kodu, değiştirilmeden; en küçük ligand RMSD'li permütasyon)
  E10s  yalnız P etiketi temizliği (diğer stereo kapıları korunur), zincir eşlemesi sabit
  E01   yalnız zincir permütasyonu (P temizliği yok), en küçük ligand RMSD'li permütasyon
  E11ca P temizliği + permütasyon, permütasyon ligandtan bağımsız: en küçük cep C-alfa hizalama RMSD'si
PoseBusters 0.6.5 (dock): E11 altında değerlendirilebilen görevlerde, E11 dönüşümlü protein PDB'ye yazılarak.
Kullanım: python yeniden_degerlendir.py <DOCKING_ALGORITHM_PROJECT kökü> <çıktı klasörü> [işçi] [ilk_n]"""
import csv
import hashlib
import json
import math
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
FIRST = int(sys.argv[4]) if len(sys.argv) > 4 else None
K = ROOT / "KITE"
BF = K / "BENCH_F_KOMPLEKSLER"
MAPS = K / "artifacts/20261018T090226Z_bench_f3_residue_map_v3/residue_maps"


def setup():
    for p in (str(K / "src"), str(K / "tools")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import logging
    from rdkit import RDLogger
    logging.disable(logging.CRITICAL)
    RDLogger.DisableLog("rdApp.*")


def build_tasks():
    setup()
    from bench_f import f3_rows_boltz as B
    rows = [r for r in csv.DictReader(open(BF / "03_SONUCLAR/tum_gorevler.tsv", encoding="utf-8"), delimiter="\t")
            if r["kol"] == "boltz2" and r["birincil_1478"] == "1"]
    assert len(rows) == 4434
    tasks = []
    for r in rows:
        pdb, seed = r["pdb_id"], r["tohum"]
        t = dict(pdb_id=pdb, seed=int(seed), frozen_status=r["durum"], frozen_rmsd=r["rmsd_A"],
                 emapping_class=r["kesif_emapping_sinifi"])
        if r["durum"] in ("ok", "E_MAPPING"):
            d = BF / "05_HAM_CIKTILAR" / pdb / seed / "BOLTZ2"
            chains, smiles = B.yaml_inputs(BF / "00_HAM_GIRDILER" / pdb / "boltz_girdi.yaml")
            rec = json.loads((MAPS / f"{pdb}.json").read_text())
            t.update(status="DONE", failure=None, model=str(d / f"{pdb}_model_0.cif"),
                     confidence=str(d / f"confidence_{pdb}_model_0.json"), mapping=str(MAPS / f"{pdb}.json"),
                     crystal_structure=str(K / "data/bench_f/raw" / Path(rec["source"]).name),
                     reference=str(BF / "00_HAM_GIRDILER" / pdb / "kristal_ligand.sdf"), sequences=chains, smiles=smiles)
        tasks.append(t)
    return tasks


def generic(task, p_fix, mode):
    """E10s / E01 / E11ca: f3_record24.evaluate_task_r24 akışı; RMSD işlevi ve permütasyon seçimi parametreli."""
    import numpy as np
    from rdkit import Chem
    from bench_f import f3_rows_boltz as B, f3_record24 as R
    from bench_f.f3_rows import mapped_rmsd
    rmsd_fn = R.mapped_rmsd_p if p_fix else mapped_rmsd
    mapping = B.read(task["mapping"])["chains"]
    predicted = B.gemmi.read_structure(task["model"])
    crystal = B.gemmi.read_structure(task["crystal_structure"])
    with Path(task["reference"]).open("rb") as h:
        reference = next(Chem.ForwardSDMolSupplier(h, removeHs=False))
    heavy = np.asarray([reference.GetConformer().GetAtomPosition(a.GetIdx()) for a in reference.GetAtoms() if a.GetAtomicNum() > 1])
    crystal_ca = B.crystal_ca_positions(crystal, mapping)
    predicted_ca = B.predicted_ca_positions(predicted, task["sequences"])
    perms = [{}] if mode == "none" else R.chain_permutations({c: s for c, s in task["sequences"].items() if c in mapping})
    cands, first_error = [], None
    for n, perm in enumerate(perms):
        try:
            cr, mp = R.relabel(perm, crystal_ca, mapping)
            keys = B.pocket_positions(mp, cr, heavy)
            rot, tr = B.pocket_transform(cr, predicted_ca, keys)
            matched = [k for k in keys if k in predicted_ca and k in cr]
            x = np.asarray([predicted_ca[k] for k in matched]) @ rot + tr
            y = np.asarray([cr[k] for k in matched])
            ca = float(np.sqrt(((x - y) ** 2).sum(1).mean()))
            cands.append(dict(n=n, ca=ca, rot=rot, tr=tr))
        except B.EvaluationFailure as e:
            first_error = first_error or e
    if not cands:
        raise first_error

    def lig(c):
        transformed = B.transform_structure(predicted, c["rot"], c["tr"])
        mol = B.ligand_from_structure(transformed, task["sequences"], task["smiles"])
        try:
            return rmsd_fn(mol, task["reference"])
        except Exception as error:
            raise B.EvaluationFailure("E_MAPPING", type(error).__name__) from error

    if mode == "ca_min":
        best = min(cands, key=lambda c: (c["ca"], c["n"]))
        return dict(status="ok", rmsd=lig(best), perm=best["n"], n_perm=len(perms), ca=best["ca"])
    best, err, allp = None, None, []
    for c in cands:
        try:
            v = lig(c)
        except B.EvaluationFailure as e:
            err = err or e
            allp.append([c["n"], c["ca"], None])
            continue
        allp.append([c["n"], c["ca"], v])
        if best is None or v < best[0]:
            best = (v, c)
    if best is None:
        raise err
    out = dict(status="ok", rmsd=best[0], perm=best[1]["n"], n_perm=len(perms), ca=best[1]["ca"])
    if len(perms) > 1:
        out["perms"] = allp          # [permütasyon no, cep C-alfa RMSD, ligand RMSD]
    return out


def pb_e11(task, protein_cif):
    """E11 dönüşümlü protein (evaluate_task_r24'ün yazdığı mmCIF) PDB'ye çevrilir; PoseBusters 0.6.5 dock."""
    import gemmi
    import posebusters
    from bench_f import f3_rows_boltz as B, f3_record24 as R
    assert posebusters.__version__ == "0.6.5"
    st = gemmi.read_structure(str(protein_cif))
    pdb_path = Path(str(protein_cif).replace(".cif", ".pdb"))
    st.write_pdb(str(pdb_path))
    # ligand: E11 akışının seçtiği permütasyonla yeniden üretilir
    res = {}
    def capture(mol, protein):
        res["mol"] = mol
        return None
    R.evaluate_task_r24(task, protein_cif, pb_function=capture)
    pb = posebusters.PoseBusters(config="dock", max_workers=0)
    for m in pb.config["modules"]:
        if m.get("function") == "energy_ratio":
            m.setdefault("parameters", {})["num_threads"] = 1
    table = pb.bust(mol_pred=res["mol"], mol_cond=str(pdb_path), mol_true=None, full_report=False)
    vals = table.fillna(False).astype(bool)
    failed = [c for c in vals.columns if not bool(vals[c].iloc[0])]
    return dict(pb_valid=bool(vals.to_numpy().all()), pb_failed=failed)


def run(task):
    setup()
    from bench_f import f3_rows_boltz as B, f3_record24 as R
    out = dict(pdb_id=task["pdb_id"], seed=task["seed"], frozen_status=task["frozen_status"],
               frozen_rmsd=task["frozen_rmsd"], emapping_class=task["emapping_class"])
    if task.get("status") != "DONE":
        return out
    nopb = lambda mol, protein: None
    with tempfile.TemporaryDirectory(dir=str(OUT / "tmp")) as td:
        prot = Path(td) / f"{task['pdb_id']}_{task['seed']}.cif"
        for key, fn in (("E00", lambda: B.evaluate_task(task, prot, pb_function=nopb)),
                        ("E11", lambda: R.evaluate_task_r24(task, prot, pb_function=nopb))):
            try:
                r = fn()
                out[key] = dict(status=r["status"], rmsd=r["rmsd"])
            except Exception as e:
                out[key] = dict(status="EXC", err=f"{type(e).__name__}: {e}"[:200])
        for key, p_fix, mode in (("E10s", True, "none"), ("E01", False, "ligand_min"), ("E11ca", True, "ca_min"),
                                 ("E11lig", True, "ligand_min")):
            try:
                out[key] = generic(task, p_fix, mode)
            except B.EvaluationFailure as e:
                out[key] = dict(status=e.code)
            except Exception as e:
                out[key] = dict(status="EXC", err=f"{type(e).__name__}: {e}"[:200])
        if out.get("E11", {}).get("status") == "ok":
            try:
                out["PB"] = pb_e11(task, prot)
            except Exception as e:
                out["PB"] = dict(status="EXC", err=f"{type(e).__name__}: {e}"[:200], tb=traceback.format_exc()[-400:])
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tmp").mkdir(exist_ok=True)
    tasks = build_tasks()
    if FIRST:
        tasks = tasks[:FIRST]
    dst = OUT / ("gorevler.jsonl" if not FIRST else f"deneme_{FIRST}.jsonl")
    done = set()
    if dst.exists():
        done = {(d["pdb_id"], d["seed"]) for d in map(json.loads, dst.open(encoding="utf-8"))}
    todo = [t for t in tasks if (t["pdb_id"], t["seed"]) not in done]
    print("görev", len(tasks), "kalan", len(todo), flush=True)
    with dst.open("a", encoding="utf-8") as f, ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(run, t) for t in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            f.write(json.dumps(fu.result(), default=float) + "\n")
            f.flush()
            if i % 200 == 0:
                print(i, flush=True)
    print("bitti", dst, flush=True)
