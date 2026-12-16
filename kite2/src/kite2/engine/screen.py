"""Tarama kipi (Plan 2 Görev 7): bir hedefe çok ligand.

Model, CCD kanonikleri ve reseptör ayrıştırması bir kez yüklenir; her ligand tek görev kipiyle aynı yoldan
(`dock.run_dock`) geçer, bu yüzden aynı tohumla aynı top-1'i verir. v1'de ligandlar GPU'da tek tek işlenir
(Boltz örnekleyicisi yığın boyu 1 varsayar, `boltz/model/modules/diffusionv2.py:351-353`); birden çok ligandın
aynı GPU yığınında işlenmesi bu sürümde yoktur (kullanıcı onayı, 21.10.2026).
"""
import json
import re
import time
from pathlib import Path

from kite2.engine.driver import EngineError

SUMMARY = "screen_summary.jsonl"
QUERY_FILE = "query.sdf"


def _safe(name: str, fallback: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())[:64].strip("._")
    return name or fallback


def split_ligands(source: Path, work: Path) -> list[tuple[str, Path]]:
    """Çok kayıtlı SDF ya da SDF klasörü -> [(ad, tek kayıtlı SDF)]. Adlar benzersiz; kayıt sırası korunur."""
    from rdkit import Chem

    source = Path(source)
    entries = []
    if source.is_dir():
        for p in sorted(source.glob("*.sdf")):
            entries.append((_safe(p.stem, f"lig{len(entries) + 1:05d}"), p.read_text(encoding="utf-8")))
    else:
        supplier = Chem.SDMolSupplier(str(source), removeHs=False, sanitize=False)
        for i, mol in enumerate(supplier):
            if mol is None:
                entries.append((f"lig{i + 1:05d}", ""))
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else ""
            entries.append((_safe(name, f"lig{i + 1:05d}"), Chem.MolToMolBlock(mol) + "$$$$\n"))
    out, seen = [], set()
    for name, block in entries:
        unique, k = name, 1
        while unique in seen:
            k += 1
            unique = f"{name}_{k}"
        seen.add(unique)
        d = Path(work) / unique
        d.mkdir(parents=True, exist_ok=True)
        (d / QUERY_FILE).write_text(block, encoding="utf-8")
        out.append((unique, d / QUERY_FILE))
    return out


def run_screen(receptor_pdb: Path, box_json: Path, ligands: Path, cfg, seed: int, out_dir: Path,
               t0: float | None = None, mol_dir=None) -> int:
    """Her ligand `out_dir/<ad>/` altında; özet `screen_summary.jsonl`. Bir ligandın hatası diğerlerini
    durdurmaz. Çıkış kodu: hazırlık (model, reseptör) başarısızsa 5, yoksa 0."""
    from boltz.data.mol import load_canonicals

    from kite2.engine import base, dock, driver, fastload, structure
    from kite2.engine.inputs import CaseInputs

    mol_dir = Path(mol_dir) if mol_dir else dock.MOL_DIR
    t0 = time.time() if t0 is None else t0
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    header = {"event": "start", "receptor": str(receptor_pdb), "box": str(box_json), "ligands": str(ligands),
              "seed": int(seed)}
    try:
        base.verify_boltz_base()
        driver.require_cuda()
        model = fastload.load_fast(settings=cfg.inference_settings(), use_kernels=cfg.use_kernels)
        canonicals = load_canonicals(mol_dir)
        receptor = structure.read_receptor(Path(receptor_pdb), mol_dir)
    except EngineError as e:
        header.update(event="setup_failed", status=e.code, error=str(e))
        (out_dir / SUMMARY).write_text(json.dumps(header) + "\n", encoding="utf-8")
        return 5
    header["setup_s"] = round(time.time() - t0, 3)
    items = split_ligands(Path(ligands), out_dir)
    with (out_dir / SUMMARY).open("w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for name, query in items:
            t = time.time()
            rc = dock.run_dock(CaseInputs(Path(receptor_pdb), Path(box_json), query), cfg, seed, query.parent,
                               model=model, canonicals=canonicals, t0=t, mol_dir=mol_dir, receptor=receptor)
            res = json.loads((query.parent / "result.json").read_text(encoding="utf-8"))
            top = res.get("top1_sample")
            row = {"event": "ligand", "name": name, "status": res["status"], "exit_code": rc,
                   "wall_s": round(time.time() - t, 3),
                   "top1_score": None if top is None else res["samples"][top][cfg.rank_by]}
            f.write(json.dumps(row) + "\n")
            f.flush()
        f.write(json.dumps({"event": "end", "ligands": len(items), "total_s": round(time.time() - t0, 3)}) + "\n")
    return 0
