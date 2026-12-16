"""Graf ve stereo eşlemeli, simetri dahil, fitsiz ağır atom RMSD'si.

`legacy_kite/tools/bench_f/f3_rows.py` `mapped_rmsd` (DESIGN_F kayıt 16) ile aynı mantık:
stereo tanımlayan H'ler de kaldırılır, eşleme `legacy_eval.f3_mapping.mapping_targets_noh`,
uzaklık `legacy_eval.evalkit.Context.rmsd`.
"""
import math

from legacy_eval import evalkit
from legacy_eval.f3_mapping import mapping_targets_noh, strip_hydrogens


def mapped_rmsd(mol, reference_sdf):
    query = strip_hydrogens(mol)
    ctx = object.__new__(evalkit.Context)
    # Zaten H'si kaldırılmış sorgu eşlemeye verilir; ikinci kaldırma atom sırasını korur.
    ctx.targets = mapping_targets_noh(query, reference_sdf)
    result = ctx.rmsd(query.GetConformer().GetPositions())
    if not math.isfinite(result):
        raise ValueError("E_MAPPING_NONFINITE")
    return result
