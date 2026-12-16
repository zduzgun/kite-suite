"""PoseBusters geçerliliği: BENCH_F F3 ile aynı sürüm (0.6.5), yapılandırma ("dock") ve karar kuralı.

Kaynak: `legacy_kite/tools/bench_f/f3_rows.py` `initialize_worker` ve `pose_result`.
"""
import logging
from pathlib import Path

REQUIRED_VERSION = "0.6.5"


class PBChecker:
    def __init__(self):
        import posebusters
        from rdkit import RDLogger

        if posebusters.__version__ != REQUIRED_VERSION:
            raise RuntimeError("E_PB_VERSION")
        # Üçüncü taraf tanılarının gerçek koşularda değer sızdırmaması için (F3 ile aynı).
        logging.disable(logging.CRITICAL)
        RDLogger.DisableLog("rdApp.*")
        self._pb = posebusters.PoseBusters(config="dock", max_workers=0)
        for module in self._pb.config["modules"]:
            if module.get("function") == "energy_ratio":
                module.setdefault("parameters", {})["num_threads"] = 1

    def valid(self, mol, receptor_pdb):
        table = self._pb.bust(mol_pred=mol, mol_cond=Path(receptor_pdb), mol_true=None, full_report=False)
        if len(table) != 1 or not len(table.columns):
            raise RuntimeError("E_PB_REPORT_SCHEMA")
        return bool(table.fillna(False).astype(bool).to_numpy().all())
