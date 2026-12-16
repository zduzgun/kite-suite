"""KITE2 tanı: çerçeve (hizalama) denetimi ve hata sınıflaması (eval_venv, yalnız dev vakaları).

Her vaka için:
- `protein_kristal.pdb` ile `reseptor_hazirlanmis.pdb` CA atomları (zincir, resseq, icode) eşlenir; fitsiz ve
  Kabsch fitli RMSD. Fitsiz değer ~0 ise reseptör kristal çerçevesindedir.
- Kristal ligand merkezinin kutu merkezine uzaklığı ve reseptör ağır atomlarına en küçük uzaklığı.
- Top-1 KITE2 pozu: kristal merkezine uzaklık, reseptöre en küçük uzaklık, değerlendirme RMSD'si (fitsiz) ve
  aynı eşlemelerle Kabsch fitli "şekil" RMSD'si.
- Sınıf: ok_2A; yanlis_yer (merkez > 4 Å); yanlis_yonelim (merkez ≤ 4 Å, şekil ≤ 2 Å); yanlis_konformer.
Kristal ligand yalnız değerlendirmede kullanılır. Karşılaştırma için aynı vakaların BENCH_F satırları eklenir.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from kite2.eval.rmsd import mapped_rmsd
from legacy_eval.f3_mapping import mapping_targets_noh, strip_hydrogens

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "bench_f" / "inputs"
BASELINES = ROOT / "baselines" / "bench_f" / "results" / "tum_gorevler.tsv"
ARMS = ("vina", "gnina", "boltz2")
SAMPLE_KEYS = ("confidence_score", "iptm", "ligand_iptm", "complex_plddt", "ligand_plddt")


def rank_rates(rows):
    """Süzgeçten geçen örnekler arasında farklı ölçütlerle seçilen pozun ≤ 2 Å oranı ve en iyi örnek tavanı."""
    out = {}
    for key in SAMPLE_KEYS + ("oracle",):
        hit = 0
        for d in rows:
            s = [x for x in d.get("samples", []) if x["rmsd_A"] is not None]
            if not s:
                continue
            pick = min(s, key=lambda x: x["rmsd_A"]) if key == "oracle" else max(s, key=lambda x: x.get(key, -1))
            hit += pick["rmsd_A"] <= 2.0
        out[key] = round(hit / len(rows), 4)
    return out


def pdb_atoms(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            elem = line[76:78].strip() or line[12:16].strip()[0]
            out.append((line[12:16].strip(), line[21], line[22:27], elem.upper(),
                        (float(line[30:38]), float(line[38:46]), float(line[46:54]))))
    return out


def kabsch_rmsd(p, q):
    p0, q0 = p - p.mean(0), q - q.mean(0)
    u, _, vt = np.linalg.svd(p0.T @ q0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(np.mean(np.sum((p0 @ r - q0) ** 2, axis=1))))


def frame_check(case_dir):
    ca = {}
    for name, chain, res, _, xyz in pdb_atoms(case_dir / "protein_kristal.pdb"):
        if name == "CA":
            ca[(chain, res)] = xyz
    pairs = [(ca[(c, r)], xyz) for n, c, r, _, xyz in pdb_atoms(case_dir / "reseptor_hazirlanmis.pdb")
             if n == "CA" and (c, r) in ca]
    if len(pairs) < 3:
        return dict(n_ca=len(pairs), ca_rmsd_nofit=None, ca_rmsd_fit=None)
    a, b = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    return dict(n_ca=len(pairs), ca_rmsd_nofit=round(float(np.sqrt(np.mean(np.sum((a - b) ** 2, 1)))), 3),
                ca_rmsd_fit=round(kabsch_rmsd(a, b), 3))


def baseline_rows(ids, seed):
    out = {}
    with BASELINES.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["pdb_id"] in ids and r["kol"] in ARMS and int(r["tohum"]) == seed:
                ok = r["basari_2A"] == "1" and r["pb_gecerli"] == "1"
                out[(r["pdb_id"], r["kol"])] = (float(r["rmsd_A"]) if r["rmsd_A"] else None, ok)
    return out


def diagnose(case_id, run_dir, status):
    case_dir = CASES / case_id
    rec = np.array([a[4] for a in pdb_atoms(case_dir / "reseptor_hazirlanmis.pdb") if a[3] != "H"])
    xtal = strip_hydrogens(next(Chem.SDMolSupplier(str(case_dir / "kristal_ligand.sdf"), removeHs=False)))
    xc = xtal.GetConformer().GetPositions()
    box = json.loads((case_dir / "docking_girdileri" / "box.json").read_text(encoding="utf-8"))
    row = dict(pdb_id=case_id, status=status, **frame_check(case_dir),
               xtal_box_center_A=round(float(np.linalg.norm(xc.mean(0) - np.array(box["center_A"]))), 2),
               xtal_min_rec_A=round(float(np.min(np.linalg.norm(rec[:, None] - xc[None], axis=2))), 2))
    poses = Path(run_dir) / "poses.sdf"
    if status != "ok" or not poses.is_file():
        return row
    allp = [m for m in Chem.SDMolSupplier(str(poses), removeHs=False) if m is not None]
    samples = []
    for m in allp:
        try:
            r = float(mapped_rmsd(m, case_dir / "kristal_ligand.sdf"))
        except ValueError:
            r = None
        props = {k: float(m.GetProp(k)) for k in SAMPLE_KEYS if m.HasProp(k)}
        samples.append(dict(sample=int(m.GetProp("KITE2_SAMPLE")), rmsd_A=r, **props))
    row["samples"] = samples
    mol = allp[0]
    q = strip_hydrogens(mol)
    pc = q.GetConformer().GetPositions()
    row.update(pred_xtal_centroid_A=round(float(np.linalg.norm(pc.mean(0) - xc.mean(0))), 2),
               pred_min_rec_A=round(float(np.min(np.linalg.norm(rec[:, None] - pc[None], axis=2))), 2))
    try:
        row["rmsd_A"] = round(float(mapped_rmsd(mol, case_dir / "kristal_ligand.sdf")), 3)
        targets = mapping_targets_noh(mol, case_dir / "kristal_ligand.sdf")
        row["shape_rmsd_fit_A"] = round(min(kabsch_rmsd(pc, t) for t in targets), 3)
    except ValueError as e:
        row["mapping_error"] = str(e)
        return row
    if row["rmsd_A"] <= 2.0:
        row["class"] = "ok_2A"
    elif row["pred_xtal_centroid_A"] > 4.0:
        row["class"] = "yanlis_yer"
    elif row["shape_rmsd_fit_A"] <= 2.0:
        row["class"] = "yanlis_yonelim"
    else:
        row["class"] = "yanlis_konformer"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="kite2_run.py rows.jsonl")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    runs = [json.loads(l) for l in Path(args.rows).read_text(encoding="utf-8").splitlines() if l.strip()]
    base = baseline_rows({r["pdb_id"] for r in runs}, args.seed)
    rows = []
    for r in runs:
        if r.get("no_input"):
            continue
        d = diagnose(r["pdb_id"], r["run_dir"], r["status"])
        for arm in ARMS:
            rm, ok = base.get((r["pdb_id"], arm), (None, False))
            d[f"{arm}_rmsd_A"], d[f"{arm}_success"] = rm, ok
        rows.append(d)
    with (out / "diag_rows.jsonl").open("w", encoding="utf-8") as f:
        for d in rows:
            f.write(json.dumps(d) + "\n")
    nofit = [d["ca_rmsd_nofit"] for d in rows if d["ca_rmsd_nofit"] is not None]
    classes = {}
    for d in rows:
        classes[d.get("class", d["status"] if d["status"] != "ok" else "E_MAPPING")] = \
            classes.get(d.get("class", d["status"] if d["status"] != "ok" else "E_MAPPING"), 0) + 1
    ok = [d for d in rows if "class" in d]
    summary = dict(
        n=len(rows),
        frame=dict(ca_rmsd_nofit_max=max(nofit) if nofit else None, ca_rmsd_nofit_median=float(np.median(nofit)),
                   n_ca_min=min(d["n_ca"] for d in rows),
                   xtal_box_center_max_A=max(d["xtal_box_center_A"] for d in rows),
                   xtal_min_rec_range_A=[min(d["xtal_min_rec_A"] for d in rows),
                                         max(d["xtal_min_rec_A"] for d in rows)]),
        classes=classes,
        shape_rmsd_fit_median_A=float(np.median([d["shape_rmsd_fit_A"] for d in ok])) if ok else None,
        pred_xtal_centroid_median_A=float(np.median([d["pred_xtal_centroid_A"] for d in ok])) if ok else None,
        n_valid_samples_median=float(np.median([len(d.get("samples", [])) for d in rows])),
        rank_le_2A=rank_rates(rows),
        arm_success={arm: sum(d[f"{arm}_success"] for d in rows) / len(rows) for arm in ARMS},
        arm_rmsd_le_2={arm: sum((d[f"{arm}_rmsd_A"] or 99) <= 2.0 for d in rows) / len(rows) for arm in ARMS},
    )
    (out / "diag_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
