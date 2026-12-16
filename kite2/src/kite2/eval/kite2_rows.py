"""KITE2 görev çıktılarının BENCH_F docking kollarıyla aynı yoldan değerlendirilmesi (eval_venv).

Top-1 poz (`poses.sdf` ilk kaydı) kristal ligandla `mapped_rmsd` ve hazırlanmış reseptörle `PBChecker`
(PoseBusters 0.6.5, "dock"). Görev başarısızsa (`result.json` durumu "ok" değil) satır başarısızdır, RMSD boş.
Eşleme hatası `E_MAPPING`. Satır biçimi `tum_gorevler.tsv` sütunları ve ek `wall_s`.
"""
import csv
import json
from pathlib import Path

from kite2.eval.baselines import BaselineRow

COLUMNS = ("pdb_id", "katman", "birincil_1478", "kol", "poz_ureten_motor", "tohum", "durum", "rmsd_A", "basari_2A",
           "pb_gecerli", "wall_s")


def evaluate(case_id: str, run_dir: Path, seed: int, arm: str, case_dir: Path, stratum: str, primary: bool,
             pb_checker=None, wall_s: float | None = None) -> tuple[BaselineRow, float | None]:
    from rdkit import Chem

    from kite2.eval.rmsd import mapped_rmsd

    run_dir = Path(run_dir)
    status, rmsd, valid = "E_NO_RESULT", None, False
    res_path = run_dir / "result.json"
    if res_path.is_file():
        status = json.loads(res_path.read_text(encoding="utf-8")).get("status") or "E_NO_RESULT"
    if status == "ok":
        poses = run_dir / "poses.sdf"
        mol = next(iter(Chem.SDMolSupplier(str(poses), removeHs=False)), None) if poses.is_file() else None
        if mol is None:
            status = "E_NO_POSE"
        else:
            try:
                rmsd = float(mapped_rmsd(mol, Path(case_dir) / "kristal_ligand.sdf"))
            except ValueError:
                status = "E_MAPPING"
            if status == "ok" and pb_checker is not None:
                valid = bool(pb_checker.valid(mol, Path(case_dir) / "reseptor_hazirlanmis.pdb"))
    row = BaselineRow(pdb_id=case_id, arm=arm, seed=int(seed), status=status,
                      rmsd=round(rmsd, 4) if rmsd is not None else None,
                      success_2a=status == "ok" and rmsd is not None and rmsd <= 2.0,
                      pb_valid=valid, stratum=stratum, primary_1478=primary, producer="kite2")
    return row, wall_s


def write_tsv(path: Path, rows: list[tuple[BaselineRow, float | None]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(COLUMNS)
        for r, wall in rows:
            w.writerow([r.pdb_id, r.stratum, int(r.primary_1478), r.arm, r.producer, r.seed, r.status,
                        "" if r.rmsd is None else f"{r.rmsd:.4f}", int(r.success_2a), int(r.pb_valid),
                        "" if wall is None else f"{wall:.3f}"])


def read_tsv(path: Path) -> dict:
    out = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            row = BaselineRow(pdb_id=r["pdb_id"], arm=r["kol"], seed=int(r["tohum"]), status=r["durum"],
                              rmsd=float(r["rmsd_A"]) if r["rmsd_A"] else None, success_2a=r["basari_2A"] == "1",
                              pb_valid=r["pb_gecerli"] == "1", stratum=r["katman"],
                              primary_1478=r["birincil_1478"] == "1", producer=r["poz_ureten_motor"])
            out[(row.pdb_id, row.arm, row.seed)] = (row, float(r["wall_s"]) if r["wall_s"] else None)
    return out
