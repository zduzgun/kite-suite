"""yeniden_degerlendir.py PoseBusters adımının tamamlanması. 461 görevde E11 dönüşümlü protein PDB'ye yazılamadı:
assembly zincir adları ("A-2") PDB biçimi için uzun (gemmi RuntimeError). Bu görevlerde zincir adları
gemmi Structure.shorten_chain_names() ile kısaltılıp aynı PoseBusters 0.6.5 'dock' denetimi koşulur.
Zincir adı PoseBusters dock kontrollerini (mesafe, hacim örtüşmesi, iç geometri) etkilemez.
Kullanım: python pb_tamamla.py <DOCKING_ALGORITHM_PROJECT kökü> <çıktı klasörü> [işçi]
Girdi: <çıktı klasörü>/gorevler.jsonl; çıktı: <çıktı klasörü>/pb_tamamlama.jsonl"""
import json
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yeniden_degerlendir as Y

OUT = Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 8


def pb_short(task):
    Y.setup()
    import gemmi
    import posebusters
    from bench_f import f3_record24 as R
    assert posebusters.__version__ == "0.6.5"
    out = dict(pdb_id=task["pdb_id"], seed=task["seed"])
    try:
        with tempfile.TemporaryDirectory(dir=str(OUT / "tmp")) as td:
            prot = Path(td) / f"{task['pdb_id']}_{task['seed']}.cif"
            res = {}

            def capture(mol, protein):
                res["mol"] = mol
                return None
            R.evaluate_task_r24(task, prot, pb_function=capture)
            st = gemmi.read_structure(str(prot))
            st.shorten_chain_names()
            pdb_path = prot.with_suffix(".pdb")
            st.write_pdb(str(pdb_path))
            pb = posebusters.PoseBusters(config="dock", max_workers=0)
            for m in pb.config["modules"]:
                if m.get("function") == "energy_ratio":
                    m.setdefault("parameters", {})["num_threads"] = 1
            table = pb.bust(mol_pred=res["mol"], mol_cond=str(pdb_path), mol_true=None, full_report=False)
            vals = table.fillna(False).astype(bool)
            out["PB"] = dict(pb_valid=bool(vals.to_numpy().all()),
                             pb_failed=[c for c in vals.columns if not bool(vals[c].iloc[0])], chain_names_shortened=True)
    except Exception as e:
        out["PB"] = dict(status="EXC", err=f"{type(e).__name__}: {e}"[:200], tb=traceback.format_exc()[-400:])
    return out


if __name__ == "__main__":
    G = [json.loads(l) for l in (OUT / "gorevler.jsonl").open(encoding="utf-8")]
    need = {(g["pdb_id"], g["seed"]) for g in G if g.get("PB") and "pb_valid" not in g["PB"]}
    tasks = [t for t in Y.build_tasks() if (t["pdb_id"], t["seed"]) in need]
    print("görev", len(tasks), flush=True)
    with (OUT / "pb_tamamlama.jsonl").open("w", encoding="utf-8") as f, ProcessPoolExecutor(WORKERS) as ex:
        for i, fu in enumerate(as_completed([ex.submit(pb_short, t) for t in tasks]), 1):
            f.write(json.dumps(fu.result(), default=float) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, flush=True)
    print("bitti", flush=True)
