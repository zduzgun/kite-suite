"""Kullanıcı hazırlığı (hazırlık ortamında koşar; Plan 6 Görev 5, DESIGN_D 2 `prepare`).

`kite_judge_prep.prepare_judge_case` gövdesinin kopyası; dondurulmuş araç değişmez. Farklar:
(a) sorgu grafı ve stereo/parça denetimi `--ligand` dosyasından (tek kayıt; 3B konformerde AssignStereochemistryFrom3D,
    2B'de ayrıştırmadan gelen stereo; atanmamış merkez E_STEREO);
(b) cep kararlarında uzaklık `--box-ligand` ağır atomlarına ya da açık kutuya (`box_distance`), eşikler aynı;
(c) kutu `--box-ligand` sınırları +- PADDING_A ya da verilen merkez ve boyut;
(d) `reference_ligand.sdf` yalnız kutu ligandının ağır atom grafı ligandınkine eşitse yazılır (RMSD raporu için).
`--box-ligand` ligandın kendisiyken çıktı `prepare_judge_case` ile bayt düzeyinde aynıdır (test_prepare_user_equals_judge_on_dev)."""
import argparse
import io
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def box_distance(xyz, center, size):
    """Noktaların eksen hizalı kutuya uzaklığı (içeride 0)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    excess = np.maximum(np.abs(xyz - np.asarray(center, dtype=np.float64)) - np.asarray(size, dtype=np.float64) / 2.0, 0.0)
    return np.linalg.norm(excess, axis=-1)


def prepare_user(protein_pdb, ligand_sdf, folder, *, box_ligand=None, center=None, size=None, ccd_cache):
    import kite_judge_common as C
    import kite_judge_prep as KP
    from kite_judge.errors import PackageError
    KP._lipdock_paths()
    from rdkit import Chem
    from scipy.spatial import cKDTree
    from pdbfixer import PDBFixer
    from openmm import app, Platform
    from lipdock.chemistry import Receptor
    from lipdock_research.metal_receptor import GenericMetalReceptor
    from lipdock_studio.preparation import independent_query, write_sdf
    from vina_comparison_study import ligand_gate
    from b_panel_extended_preparation import atoms

    folder = Path(folder)
    mode = "ligand" if box_ligand else "explicit"
    res = dict(id="query", status="failed", box_mode=mode, validated=(mode == "ligand"), reference_graph_matches=None)
    stage = "extract"; t0 = time.perf_counter()
    try:
        folder.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(protein_pdb, folder / "protein.pdb")
        shutil.copyfile(ligand_sdf, folder / "ligand_input.sdf")
        names = ["protein.pdb", "ligand_input.sdf"]
        if box_ligand:
            shutil.copyfile(box_ligand, folder / "box_ligand.sdf"); names.append("box_ligand.sdf")
        res["input_sha256"] = {n: C.sha256_file(folder / n) for n in names}

        stage = "ligand"
        with (folder / "ligand_input.sdf").open("rb") as f:
            recs = list(Chem.ForwardSDMolSupplier(f, removeHs=False, sanitize=True))
        if len(recs) != 1 or recs[0] is None:
            raise PackageError("E_INPUT", f"ligand SDF tam olarak bir geçerli molekül içermeli ({len(recs)} kayıt)")
        lig = Chem.MolFromMolFile(str(folder / "ligand_input.sdf"), removeHs=False, sanitize=True)
        if lig.GetNumConformers() and lig.GetConformer().Is3D():
            Chem.AssignStereochemistryFrom3D(lig)
        if len(Chem.GetMolFrags(lig)) != 1: raise PackageError("E_INPUT", "çok parçalı ligand")
        heavy = Chem.RemoveHs(lig)
        unassigned = [c for c in Chem.FindMolChiralCenters(heavy, includeUnassigned=True, useLegacyImplementation=False) if c[1] == "?"]
        if unassigned: raise PackageError("E_STEREO", f"atanmamış stereo merkezleri {unassigned}")
        lig_smiles = Chem.MolToSmiles(heavy, isomericSmiles=True)
        res.update(heavy_atoms=heavy.GetNumHeavyAtoms(), reference_smiles=lig_smiles)

        stage = "site"
        if box_ligand:
            ref = Chem.MolFromMolFile(str(folder / "box_ligand.sdf"), removeHs=False, sanitize=True)
            if ref is None: raise PackageError("E_INPUT", "kutu ligandı okunamadı")
            if ref.GetNumConformers() == 0 or not ref.GetConformer().Is3D(): raise PackageError("E_INPUT", "kutu ligandı 3B koordinat içermeli")
            Chem.AssignStereochemistryFrom3D(ref)
            ref_heavy = Chem.RemoveHs(ref)
            ref_xyz = ref_heavy.GetConformer().GetPositions()
            res["reference_graph_matches"] = Chem.MolToSmiles(ref_heavy, isomericSmiles=True) == lig_smiles
            site_tree = cKDTree(ref_xyz)
            site_dist = lambda xyz: site_tree.query(xyz)[0]                          # noqa: E731
            lo = ref_xyz.min(axis=0) - KP.PADDING_A; hi = ref_xyz.max(axis=0) + KP.PADDING_A
            box = dict(center_A=((lo + hi) / 2).tolist(), size_A=(hi - lo).tolist())
            pocket_why = f"pocket component within {KP.POCKET_KEEP_A} A"
        else:
            box = dict(center_A=[float(v) for v in center], size_A=[float(v) for v in size])
            site_dist = lambda xyz: box_distance(xyz, box["center_A"], box["size_A"])  # noqa: E731
            pocket_why = f"pocket component within {KP.POCKET_KEEP_A} A of explicit box"

        stage = "query"
        graph = Chem.Mol(heavy); graph.RemoveAllConformers(); errors = []
        for seed in KP.SEEDS:
            try: query = independent_query(graph, seed); break
            except ValueError as e: errors.append(f"{seed}: {e}")
        else: raise ValueError("Query generation failed: " + "; ".join(errors))
        write_sdf(folder / "query.sdf", query)
        if Chem.MolToSmiles(Chem.RemoveHs(query), isomericSmiles=True) != lig_smiles: raise ValueError("Query graph differs from ligand graph")
        qt, gate = ligand_gate(folder / "query.sdf"); (folder / "query.pdbqt").write_text(qt, encoding="utf-8")
        res.update(query_seed=seed, query_seed_failures=errors, ligand_gate=gate)

        stage = "receptor_selection"
        import gemmi
        from lipdock_studio.raw_structure import residue_kind, removal_policy, COFACTORS
        text = (folder / "protein.pdb").read_text(encoding="utf-8", errors="replace")
        st = gemmi.read_pdb_string(text); st.setup_entities()
        decisions = []; drop = set()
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
                d = float(site_dist(xyz).min()) if len(xyz) else float("inf")
                metal = any(a.element.is_metal for a in r)
                if kind == "water": action, why = "remove", "water"
                elif metal: action, why = "retain", "metal-containing component"
                elif r.name in COFACTORS: action, why = "retain", "listed cofactor"
                elif (key[0], str(r.seqid.num), key[2]) in linked: action, why = "retain", "covalently linked component (LINK record)"
                elif len(xyz) and float(poly_tree.query(xyz)[0].min()) <= KP.COVALENT_A: action, why = "retain", f"covalently linked component (polymer contact <= {KP.COVALENT_A} A; no LINK records in source)"
                elif d <= KP.POCKET_KEEP_A: action, why = "retain", pocket_why
                elif removal_policy(r)[0]: action, why = "remove", "auxiliary nonmetal noncofactor component outside pocket (B-panel policy)"
                else: action, why = "retain", "removal not allowed by policy"
                decisions.append(dict(chain=key[0], resseq=key[1], name=key[2], kind=kind, metal=metal, min_distance_to_reference_A=(round(d, 3) if d != float("inf") else None), action=action, reason=why))
                if action == "remove": drop.add(key)
        kept = [l for l in text.splitlines() if not (l.startswith(("ATOM  ", "HETATM")) and (l[21].strip(), l[22:27].strip(), l[17:20].strip()) in drop)]
        kept = [l for l in kept if l.startswith(("ATOM  ", "HETATM", "TER", "END"))]
        selected = "\n".join(kept) + "\n"; (folder / "selected.pdb").write_text(selected, encoding="utf-8")
        res["component_decisions"] = decisions
        original = atoms(selected)

        stage = "pdbfixer"
        fixer = PDBFixer(pdbfile=io.StringIO(selected), platform=Platform.getPlatformByName("CPU"))
        fixer.missingResidues = {}; fixer.findMissingAtoms(); fixer.missingTerminals = {}
        added = sum(len(a) for a in fixer.missingAtoms.values()); fixer.addMissingAtoms(seed=KP.SEEDS[0])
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
        res["box"] = box
        if res["reference_graph_matches"]:
            shutil.copyfile(folder / "box_ligand.sdf", folder / "reference_ligand.sdf")
        ok021 = res["lipdock_0.2.1"]["accepted"]; okm1 = res["lipdock_0.2.1-m1"]["accepted"]
        res["status"] = "prepared_0.2.1" if ok021 else ("prepared_m1_only" if okm1 else "engine_rejected")
        stage = "done"
    except Exception as e:  # noqa: BLE001  (vaka kaydı; çıkış kodunu CLI verir)
        res.update(reason=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3))
    res.update(stage=stage, seconds=round(time.perf_counter() - t0, 2))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protein", required=True)
    ap.add_argument("--ligand", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--ccd-cache", required=True)
    ap.add_argument("--box-ligand")
    ap.add_argument("--center", nargs=3, type=float)
    ap.add_argument("--size", nargs=3, type=float)
    ns = ap.parse_args(argv)
    folder = Path(ns.folder)
    res = prepare_user(Path(ns.protein), Path(ns.ligand), folder, box_ligand=ns.box_ligand and Path(ns.box_ligand),
                       center=ns.center, size=ns.size, ccd_cache=Path(ns.ccd_cache))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "prep.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if res["status"].startswith("prepared_"):
        (folder / "box.json").write_text(json.dumps(res["box"]), encoding="utf-8")
    print(res["status"], res.get("stage"), res.get("reason", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
