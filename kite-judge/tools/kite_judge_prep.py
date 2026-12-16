"""Plan 5 Görev 3: PDBbind vakaları için LIPDock hazırlığı (docs/DESIGN_C.md 3.4).

`legacy_reference/tools/posebusters_pilot.py::prepare_case` mantığı birebir (adımlar, sabitler, kararlar); fark yalnız
girdinin zip yerine PDBbind klasöründen (`<id>_protein.pdb`, `<id>_ligand.sdf`) gelmesi, CCD önbelleğinin
`~/kite_wsl/judge/ccd_cache/` olması ve boş zincir adlı satırların düşürme anahtarında strip ile eşlenmesi (PDBbind). Hazırlık modülleri LIPDock_Codex'ten içe aktarılır (yol LIPDOCK_ROOT; dosya SHA256'ları
dondurmaya yazılır). Bu araç `~/lipdock_wsl/venv/bin/python` ile koşar (PDBFixer, OpenMM, Meeko 0.8.0, gemmi).
Çıktı vaka başına `~/kite_wsl/judge/<çalışma>/cases/<id>/` (receptor.pdbqt, query.sdf, query.pdbqt, reference_ligand.sdf,
result.json), `cases.jsonl` satır satır (yeniden başlatmada bitenler atlanır), `logs/<id>.log`.
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import kite_judge_common as C  # noqa: E402

LIPDOCK_ROOT = Path(os.environ.get("KITE_LIPDOCK_ROOT", "/opt/projects/LIPDOCK/LIPDock_Codex"))
LIPDOCK_PY = Path.home() / "lipdock_wsl" / "venv" / "bin" / "python"
LEGACY = ROOT / "legacy_reference/tools/posebusters_pilot.py"
LIPDOCK_MODULES = ("tools/b_ccd_receptor.py", "tools/b_named_receptor.py", "tools/b_panel_extended_preparation.py",
                   "tools/vina_comparison_study.py", "src/lipdock_studio/preparation.py", "src/lipdock_studio/raw_structure.py",
                   "src/lipdock/chemistry.py", "src/lipdock_research/metal_receptor.py")
CCD_CACHE = C.JUDGE_ROOT / "ccd_cache"
CCD_SEED = LIPDOCK_ROOT / "artifacts/posebusters/20261002T114125Z_pb1_full/ccd_cache"   # PB1 hazırlığının önbelleği
# legacy_reference/tools/posebusters_pilot.py ile aynı sabitler
PADDING_A = 5.0
POCKET_KEEP_A = 6.0
COVALENT_A = 2.0
CASE_TIMEOUT_S = 900
SEEDS = (20260926, 20260927, 20260928)
_LOCK = threading.Lock()


def _lipdock_paths():
    for p in (LIPDOCK_ROOT / "src", LIPDOCK_ROOT / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def environment():
    import importlib.metadata as md
    import platform
    pk = {}
    for n in ("numpy", "scipy", "rdkit", "gemmi", "meeko", "openmm", "pdbfixer"):
        try:
            pk[n] = md.version(n)
        except md.PackageNotFoundError:
            pk[n] = None
    return dict(executable=sys.executable, python=platform.python_version(), platform=platform.platform(), packages=pk)


def prepare_judge_case(src_dir, ident, folder, ccd_cache=CCD_CACHE):
    """posebusters_pilot.prepare_case uyarlaması; sonuç sözlüğü aynı alanlarla (status, stage, reason, box, ...)."""
    _lipdock_paths()
    import numpy as np
    from rdkit import Chem
    from scipy.spatial import cKDTree
    from pdbfixer import PDBFixer
    from openmm import app, Platform
    from lipdock.chemistry import Receptor
    from lipdock_research.metal_receptor import GenericMetalReceptor
    from lipdock_studio.preparation import independent_query, write_sdf
    from vina_comparison_study import ligand_gate
    from b_panel_extended_preparation import atoms

    src_dir, folder = Path(src_dir), Path(folder)
    res = dict(id=ident, status="failed"); stage = "extract"; t0 = time.perf_counter()
    try:
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(src_dir / f"{ident}_protein.pdb", folder / "protein.pdb")
        shutil.copyfile(src_dir / f"{ident}_ligand.sdf", folder / "reference_ligand.sdf")
        res["input_sha256"] = {n: C.sha256_file(folder / n) for n in ("protein.pdb", "reference_ligand.sdf")}

        stage = "reference"
        ref = Chem.MolFromMolFile(str(folder / "reference_ligand.sdf"), removeHs=False, sanitize=True)
        if ref is None: raise ValueError("Reference SDF unreadable")
        Chem.AssignStereochemistryFrom3D(ref)
        if len(Chem.GetMolFrags(ref)) != 1: raise ValueError("Multi-fragment reference ligand")
        heavy = Chem.RemoveHs(ref)
        unassigned = [c for c in Chem.FindMolChiralCenters(heavy, includeUnassigned=True, useLegacyImplementation=False) if c[1] == "?"]
        if unassigned: raise ValueError(f"Unassigned stereocenters {unassigned}")
        ref_xyz = heavy.GetConformer().GetPositions()
        ref_smiles = Chem.MolToSmiles(heavy, isomericSmiles=True)
        res.update(heavy_atoms=heavy.GetNumHeavyAtoms(), reference_smiles=ref_smiles)

        stage = "query"
        graph = Chem.Mol(heavy); graph.RemoveAllConformers(); errors = []
        for seed in SEEDS:
            try: query = independent_query(graph, seed); break
            except ValueError as e: errors.append(f"{seed}: {e}")
        else: raise ValueError("Query generation failed: " + "; ".join(errors))
        write_sdf(folder / "query.sdf", query)
        if Chem.MolToSmiles(Chem.RemoveHs(query), isomericSmiles=True) != ref_smiles: raise ValueError("Query graph differs from reference graph")
        qt, gate = ligand_gate(folder / "query.sdf"); (folder / "query.pdbqt").write_text(qt, encoding="utf-8")
        res.update(query_seed=seed, query_seed_failures=errors, ligand_gate=gate)

        stage = "receptor_selection"
        import gemmi
        from lipdock_studio.raw_structure import residue_kind, removal_policy, COFACTORS
        text = (folder / "protein.pdb").read_text(encoding="utf-8", errors="replace")
        st = gemmi.read_pdb_string(text); st.setup_entities()
        tree = cKDTree(ref_xyz); decisions = []; drop = set()
        linked = set()
        for c in st.connections:
            if c.type.name in ("Covale", "Disulf"):
                for q in (c.partner1, c.partner2): linked.add((q.chain_name, str(q.res_id.seqid.num), q.res_id.name))
        poly_xyz = np.array([list(a.pos) for ch in st[0] for rr in ch if residue_kind(rr) in ("protein", "unsupported_polymer") for a in rr if not a.element.is_hydrogen])
        if not len(poly_xyz): raise ValueError("No polymer heavy atoms")
        poly_tree = cKDTree(poly_xyz)
        for chain in st[0]:
            for r in chain:
                kind = residue_kind(r)
                if kind in ("protein", "unsupported_polymer"): continue
                key = (chain.name, str(r.seqid.num) + (r.seqid.icode.strip() if r.seqid.icode != " " else ""), r.name)
                xyz = np.array([list(a.pos) for a in r if not a.element.is_hydrogen])
                d = float(tree.query(xyz)[0].min()) if len(xyz) else float("inf")
                metal = any(a.element.is_metal for a in r)
                if kind == "water": action, why = "remove", "water"
                elif metal: action, why = "retain", "metal-containing component"
                elif r.name in COFACTORS: action, why = "retain", "listed cofactor"
                elif (key[0], str(r.seqid.num), key[2]) in linked: action, why = "retain", "covalently linked component (LINK record)"
                elif len(xyz) and float(poly_tree.query(xyz)[0].min()) <= COVALENT_A: action, why = "retain", f"covalently linked component (polymer contact <= {COVALENT_A} A; no LINK records in source)"
                elif d <= POCKET_KEEP_A: action, why = "retain", f"pocket component within {POCKET_KEEP_A} A"
                elif removal_policy(r)[0]: action, why = "remove", "auxiliary nonmetal noncofactor component outside pocket (B-panel policy)"
                else: action, why = "retain", "removal not allowed by policy"
                decisions.append(dict(chain=key[0], resseq=key[1], name=key[2], kind=kind, metal=metal, min_distance_to_reference_A=(round(d, 3) if d != float("inf") else None), action=action, reason=why))
                if action == "remove": drop.add(key)
        # Sapma (07.10.2026): PDBbind dosyalarında zincir alanı boş olabilir; gemmi zincir adı "" verirken satırda " " var.
        # legacy (l[21], ...) karşılaştırması bu yüzden suları düşüremiyordu; zincir adı strip ile karşılaştırılır.
        kept = [l for l in text.splitlines() if not (l.startswith(("ATOM  ", "HETATM")) and (l[21].strip(), l[22:27].strip(), l[17:20].strip()) in drop)]
        kept = [l for l in kept if l.startswith(("ATOM  ", "HETATM", "TER", "END"))]
        selected = "\n".join(kept) + "\n"; (folder / "selected.pdb").write_text(selected, encoding="utf-8")
        res["component_decisions"] = decisions
        original = atoms(selected)

        stage = "pdbfixer"
        fixer = PDBFixer(pdbfile=io.StringIO(selected), platform=Platform.getPlatformByName("CPU"))
        fixer.missingResidues = {}; fixer.findMissingAtoms(); fixer.missingTerminals = {}
        added = sum(len(a) for a in fixer.missingAtoms.values()); fixer.addMissingAtoms(seed=SEEDS[0])
        s = io.StringIO(); app.PDBFile.writeFile(fixer.topology, fixer.positions, s, keepIds=True); fixed = s.getvalue()
        (folder / "repaired.pdb").write_text(fixed, encoding="utf-8"); repaired = atoms(fixed)
        if not set(original) <= set(repaired): raise ValueError("PDBFixer lost observed heavy atoms")
        disp = max(float(np.linalg.norm(np.array(v["xyz"]) - repaired[k]["xyz"])) for k, v in original.items())
        if disp > 0.001: raise ValueError(f"Observed atoms moved {disp} A")
        res.update(observed_heavy_atoms=len(original), added_heavy_atoms=len(repaired) - len(original), pdbfixer_missing_atoms=added)

        stage = "receptor_typing"
        from b_ccd_receptor import prepare as ccd_prepare
        rigid, ccd_audit = ccd_prepare(fixed, set(), Path(ccd_cache))
        (folder / "receptor.pdbqt").write_text(rigid, encoding="utf-8")
        rec = [[float(l[s:s + 8]) for s in (30, 38, 46)] for l in rigid.splitlines() if l.startswith(("ATOM  ", "HETATM")) and l[77:].strip() not in ("H", "HD", "HS")]
        d, ix = cKDTree(rec).query(np.array([v["xyz"] for v in repaired.values()]))
        if len(rec) != len(repaired) or len(set(ix)) != len(repaired) or d.max() > 0.001:
            raise ValueError(f"Receptor heavy atom coverage changed ({len(rec)} vs {len(repaired)}, max {float(d.max()):.4f} A)")
        res["ccd_sources"] = sorted({(a["name"], a["source"]) for a in ccd_audit["residues"]}) if isinstance(ccd_audit, dict) and "residues" in ccd_audit else None

        stage = "engine_parsers"
        for label, cls in (("lipdock_0.2.1", Receptor), ("lipdock_0.2.1-m1", GenericMetalReceptor)):
            try: cls.from_pdbqt(folder / "receptor.pdbqt"); res[label] = dict(accepted=True)
            except Exception as e: res[label] = dict(accepted=False, reason=f"{type(e).__name__}: {e}")
        lo = ref_xyz.min(axis=0) - PADDING_A; hi = ref_xyz.max(axis=0) + PADDING_A
        res["box"] = dict(center_A=((lo + hi) / 2).tolist(), size_A=(hi - lo).tolist())
        ok021 = res["lipdock_0.2.1"]["accepted"]; okm1 = res["lipdock_0.2.1-m1"]["accepted"]
        res["status"] = "prepared_0.2.1" if ok021 else ("prepared_m1_only" if okm1 else "engine_rejected")
        stage = "done"
    except Exception as e:  # noqa: BLE001  (vaka başına kayıt; hat durmaz)
        res.update(reason=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
    res.update(stage=stage, seconds=round(time.perf_counter() - t0, 2))
    return res


def _write_result(folder, res):
    Path(folder).mkdir(parents=True, exist_ok=True)
    (Path(folder) / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def one(study, ident):
    """Çocuk süreç: tek vaka hazırlar, result.json yazar."""
    import kite_judge_data as D
    cases = C.judge_dir(study) / "cases"
    res = prepare_judge_case(D.pdbbind_dir(ident), ident, cases / ident)
    _write_result(cases / ident, res)
    return res


def run_case(study, ident, timeout=CASE_TIMEOUT_S):
    """Ebeveyn: çocuk süreçle tek vaka; zaman aşımı veya çökme kayda geçer."""
    study = Path(study)
    out = C.judge_dir(study) / "cases" / ident / "result.json"
    log_dir = C.judge_dir(study) / "logs"
    log_dir.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=f"{ROOT / 'src'}:{ROOT / 'tools'}")
    t0 = time.perf_counter()
    try:
        proc = subprocess.run([str(LIPDOCK_PY), "-B", str(Path(__file__).resolve()), "one", "--study", str(study), "--id", ident],
                              env=env, capture_output=True, text=True, timeout=timeout)
        (log_dir / f"{ident}.log").write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
        r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else dict(id=ident, status="failed", stage="process",
                                                                                   reason=f"child exit {proc.returncode}, no result")
    except subprocess.TimeoutExpired:
        r = dict(id=ident, status="failed", stage="process", reason=f"timeout {timeout} s")
    r["wall_seconds"] = round(time.perf_counter() - t0, 1)
    return dict(id=ident, status=r["status"], stage=r.get("stage"), reason=r.get("reason", ""), wall_seconds=r["wall_seconds"],
                box=r.get("box"), heavy_atoms=r.get("heavy_atoms"))


def seed_ccd_cache():
    CCD_CACHE.mkdir(parents=True, exist_ok=True)
    n = 0
    if CCD_SEED.is_dir():
        for p in CCD_SEED.glob("*.cif"):
            if not (CCD_CACHE / p.name).exists():
                shutil.copyfile(p, CCD_CACHE / p.name)
                n += 1
    return n


def ccd_prefetch(ids):
    """Vakalardaki HETATM kalıntı adları için eksik CCD dosyalarını indirir (TRUBA'da internet yok; önbellek birlikte taşınır)."""
    _lipdock_paths()
    import kite_judge_data as D
    from b_ccd_receptor import ccd_graph
    seed_ccd_cache()
    names = set()
    for i in ids:
        for l in (D.pdbbind_dir(i) / f"{i}_protein.pdb").read_text(encoding="utf-8", errors="replace").splitlines():
            if l.startswith("HETATM") and l[17:20].strip() != "HOH":
                names.add(l[17:20].strip())
    missing = sorted(n for n in names if not (CCD_CACHE / f"{n}.cif").exists())
    bad = {}
    for n in missing:
        try:
            ccd_graph(n, CCD_CACHE)
        except Exception as e:  # noqa: BLE001
            bad[n] = f"{type(e).__name__}: {e}"
    return dict(residues=len(names), fetched=len(missing) - len(bad), failed=bad)


def freeze(name, data_study, ids):
    data_study = Path(data_study).resolve()
    id_file = data_study / f"{ids}_ids.txt"
    study = C.new_study(name)
    shutil.copyfile(id_file, study / "ids.txt")
    fz = dict(kind="judge_prep", created_utc=datetime.now(timezone.utc).isoformat(), data_study=str(data_study),
              ids=ids, ids_sha256=C.sha256_file(id_file), n_ids=len(id_file.read_text().split()),
              tool_sha256=C.sha256_file(Path(__file__).resolve()), legacy_sha256=C.sha256_file(LEGACY),
              lipdock_root=str(LIPDOCK_ROOT), lipdock_modules={m: C.sha256_file(LIPDOCK_ROOT / m) for m in LIPDOCK_MODULES},
              constants=dict(PADDING_A=PADDING_A, POCKET_KEEP_A=POCKET_KEEP_A, COVALENT_A=COVALENT_A, CASE_TIMEOUT_S=CASE_TIMEOUT_S, SEEDS=SEEDS),
              ccd_cache=str(CCD_CACHE), ccd_seeded=seed_ccd_cache(), environment=environment(),
              rules="posebusters_pilot.prepare_case ile aynı adımlar; hazırlanamayan vaka nedeniyle kaydedilir ve düşer; durum prepared_* olanlar havuza girer")
    (study / "protocol_freeze.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False), encoding="utf-8")
    print("FREEZE", study)
    return study


def run(study, workers=8, ids=None):
    study = Path(study).resolve()
    fz = json.loads((study / "protocol_freeze.json").read_text(encoding="utf-8"))
    if fz["tool_sha256"] != C.sha256_file(Path(__file__).resolve()):
        raise RuntimeError("araç dondurmadan sonra değişti")
    all_ids = (study / "ids.txt").read_text(encoding="utf-8").split()
    if ids is not None:
        all_ids = [i for i in all_ids if i in set(ids)]
    out = C.judge_dir(study) / "cases.jsonl"
    done = C.done_ids(out)
    todo = [i for i in all_ids if i not in done]
    print(f"{len(all_ids)} vaka, {len(done)} bitmiş, {len(todo)} sırada; {workers} işçi", flush=True)
    t0 = time.perf_counter()
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for r in ex.map(lambda i: run_case(study, i), todo):
            with _LOCK:
                C.append_jsonl(out, r)
            n += 1
            print(f"{n}/{len(todo)} {r['id']} {r['status']} {r['stage']} {r['reason'][:80]} {r['wall_seconds']}s "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)


def analyze(study):
    from collections import Counter
    study = Path(study).resolve()
    if (study / "summary.json").exists():
        raise RuntimeError("summary.json var; analiz bir kez")
    rows = C.read_jsonl(C.judge_dir(study) / "cases.jsonl")
    ids = (study / "ids.txt").read_text(encoding="utf-8").split()
    st = Counter(r["status"] for r in rows)
    stages = Counter((r["stage"], r["reason"].split(":")[0][:40]) for r in rows if r["status"] == "failed")
    walls = sorted(r["wall_seconds"] for r in rows)
    out = dict(n_ids=len(ids), n_rows=len(rows), status=dict(st), prepared=sum(v for k, v in st.items() if k.startswith("prepared_")),
               failed_reasons={f"{s}:{r}": n for (s, r), n in stages.most_common(20)},
               wall_s=dict(median=walls[len(walls) // 2] if walls else None, max=walls[-1] if walls else None, total=round(sum(walls), 1)),
               n_files=C.sha_list(C.judge_dir(study) / "cases", study / "cases_sha256.txt"))
    out["prepared_ids"] = sorted(r["id"] for r in rows if r["status"].startswith("prepared_"))
    (study / "prepared_ids.txt").write_text("\n".join(out["prepared_ids"]) + "\n", encoding="utf-8")
    del out["prepared_ids"]
    (study / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--name", default="prep"); f.add_argument("--data", required=True); f.add_argument("--ids", default="pilot")
    r = sub.add_parser("run"); r.add_argument("--study", required=True); r.add_argument("--workers", type=int, default=8); r.add_argument("--ids", nargs="*")
    a = sub.add_parser("analyze"); a.add_argument("--study", required=True)
    o = sub.add_parser("one"); o.add_argument("--study", required=True); o.add_argument("--id", required=True)
    c = sub.add_parser("ccd-prefetch"); c.add_argument("--data", required=True); c.add_argument("--ids", default="full")
    ns = ap.parse_args(argv)
    if ns.cmd == "freeze":
        freeze(ns.name, ns.data, ns.ids)
    elif ns.cmd == "run":
        run(ns.study, ns.workers, ns.ids)
    elif ns.cmd == "analyze":
        analyze(ns.study)
    elif ns.cmd == "one":
        r = one(ns.study, ns.id)
        print(r["status"], r.get("stage"), r.get("reason", ""))
    else:
        ids = (Path(ns.data) / f"{ns.ids}_ids.txt").read_text(encoding="utf-8").split()
        print(json.dumps(ccd_prefetch(ids), indent=1))


if __name__ == "__main__":
    main()
