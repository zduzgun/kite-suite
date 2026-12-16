"""Plan 4 Görev 3: havuz adaylarının etiketleri (eval_venv; değerlendirme yoluyla aynı: `kite2.eval`).

Her görev klasöründeki `candidates.sdf` adayı kristal ligandla `mapped_rmsd` ile karşılaştırılır; PoseBusters
("dock", hazırlanmış reseptör) yalnız RMSD ≤ 2 Å adaylarda koşulur (diğerleri etikette zaten başarısız; maliyet
düşer). Etiket = RMSD ≤ 2 Å ve PB geçerli. Eşleme hatası: RMSD boş, etiket 0, neden kayıtlı. Kristal ligand yalnız
burada (etiket) kullanılır; motor girdisi değildir.

  pool_labels.py --tasks DIR/tasks --cases DIR/cases --out labels.jsonl [--workers N]
Çıktı satırı: id, seed, cand, kind, rmsd, pb_valid (None: koşulmadı), label, err. Kayıtlı görev atlanır.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_PB = None


def _pb():
    global _PB
    if _PB is None:
        from kite2.eval.pb import PBChecker
        _PB = PBChecker()
    return _PB


def label_task(args) -> list[dict]:
    from rdkit import Chem

    from kite2.eval.rmsd import mapped_rmsd
    task, case = (Path(x) for x in args)
    ident, seed = task.name.rsplit("_", 1)
    rows = []
    for i, mol in enumerate(Chem.SDMolSupplier(str(task / "candidates.sdf"), removeHs=False)):
        row = dict(id=ident, seed=int(seed), cand=i, kind=None, rmsd=None, pb_valid=None, label=0, err=None)
        if mol is None:
            row["err"] = "parse"
            rows.append(row)
            continue
        row["kind"] = mol.GetProp("KITE2_KIND")
        if int(mol.GetProp("KITE2_CAND")) != i:
            raise RuntimeError(f"E_CAND_ORDER: {task}")
        try:
            row["rmsd"] = round(float(mapped_rmsd(mol, case / "kristal_ligand.sdf")), 4)
        except ValueError as e:
            row["err"] = f"E_MAPPING: {e}"[:200]
            rows.append(row)
            continue
        if row["rmsd"] <= 2.0:
            row["pb_valid"] = bool(_pb().valid(mol, case / "reseptor_hazirlanmis.pdb"))
            row["label"] = int(row["pb_valid"])
        rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args(argv)
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["id"], r["seed"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    jobs, empty = [], 0
    for t in sorted(Path(a.tasks).iterdir()):
        ident, seed = t.name.rsplit("_", 1)
        cand = t / "candidates.sdf"
        if not cand.is_file() or (ident, int(seed)) in done:
            continue
        if cand.stat().st_size == 0:  # boş F2c havuzu (n_candidates 0): etiketlenecek aday yok
            empty += 1
            continue
        jobs.append((str(t), str(Path(a.cases) / ident)))
    print(f"görev {len(jobs)} (kayıtlı {len(done)}, boş havuz {empty})", flush=True)
    n = 0
    with ProcessPoolExecutor(a.workers) as ex, out.open("a", encoding="utf-8") as f:
        for rows in ex.map(label_task, jobs, chunksize=4):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
