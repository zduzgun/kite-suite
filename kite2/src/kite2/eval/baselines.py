"""BENCH_F rakip satırları (`baselines/bench_f/results/tum_gorevler.tsv`, dondurulmuş, salt okunur)."""
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BaselineRow:
    pdb_id: str
    arm: str
    seed: int
    status: str
    rmsd: float | None
    success_2a: bool
    pb_valid: bool
    stratum: str
    primary_1478: bool
    producer: str


def _flag(value):
    if value not in ("0", "1"):
        raise ValueError(f"E_BASELINE_FLAG: {value!r}")
    return value == "1"


def load_rows(tsv):
    rows = {}
    with Path(tsv).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            row = BaselineRow(pdb_id=r["pdb_id"], arm=r["kol"], seed=int(r["tohum"]), status=r["durum"],
                              rmsd=float(r["rmsd_A"]) if r["rmsd_A"] else None,
                              success_2a=_flag(r["basari_2A"]), pb_valid=_flag(r["pb_gecerli"]),
                              stratum=r["katman"], primary_1478=_flag(r["birincil_1478"]),
                              producer=r["poz_ureten_motor"])
            key = (row.pdb_id, row.arm, row.seed)
            if key in rows:
                raise ValueError(f"E_BASELINE_DUPLICATE: {key}")
            rows[key] = row
    return rows


def success_pb(row):
    """DESIGN bölüm 6 başarı tanımı: RMSD ≤ 2 Å ve PoseBusters geçerli."""
    return row.status == "ok" and row.success_2a and row.pb_valid
