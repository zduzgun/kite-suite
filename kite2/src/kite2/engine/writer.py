"""Çıktı: `poses.sdf` (süzgeçten geçen örnekler, top-1 ilk) ve `result.json` (her durumda).

SDF'e süre bilgisi yazılmaz; aynı tohum ve girdiyle SDF bayt olarak aynı olmalıdır (DESIGN bölüm 5).
"""
import json
from pathlib import Path

POSES = "poses.sdf"
RESULT = "result.json"


def _fmt(v) -> str:
    return f"{v:.6f}" if isinstance(v, float) else str(v)


def write_poses(out_dir: Path, ranked: list[tuple], common: dict) -> Path:
    """`ranked`: [(mol, props)] top-1 ilk. `common`: her poza eklenen alanlar."""
    from rdkit import Chem

    path = Path(out_dir) / POSES
    writer = Chem.SDWriter(str(path))
    # Kekulé biçiminde yazılır (varsayılan). Pilot hatası (21.10.2026): `SetKekulize(False)` aromatik bağ tipi
    # yazıyordu; `[nH]` içeren halkalarda RDKit dosyayı geri okurken kekulize edemedi (40 vakada 5 ile 7 poz).
    for rank, (mol, props) in enumerate(ranked, start=1):
        m = Chem.Mol(mol)
        m.SetProp("_Name", f"kite2_rank{rank}")
        m.SetProp("KITE2_RANK", str(rank))
        for k, v in {**common, **props}.items():
            m.SetProp(k, _fmt(v))
        writer.write(m)
    writer.close()
    return path


def write_result(out_dir: Path, result: dict) -> Path:
    path = Path(out_dir) / RESULT
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return path
