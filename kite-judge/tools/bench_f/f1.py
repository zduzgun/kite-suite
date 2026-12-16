"""Offline BENCH_F F1 under approved DESIGN_F change 3 and Addendum 1."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import ctypes.util
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import string
import subprocess
import sys
import tarfile
import time
import urllib.request

import gemmi
import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdDepictor

ROOT = Path(__file__).resolve().parents[2]
F0 = ROOT / "artifacts/20261010T093951Z_bench_f_select"
RUNNER = ROOT / "artifacts/20261009T072219Z_runner"
WORKTREE = Path.home() / "kite_wsl/package/wt_2.0.0"
SELECTED = ROOT / "data/bench_f/selected.jsonl"
sys.path.insert(0, str(ROOT / "package/vendor/lipdock_prep/src"))
from lipdock_studio.raw_structure import residue_kind, removal_policy, COFACTORS, STANDARD
import kite_judge_prep as KP
DOCK_FILES = ("receptor.pdbqt", "query.sdf", "query.pdbqt", "prep.json", "box.json")
SEEDS = (20261201, 20261202, 20261203)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc():
    return datetime.now(timezone.utc).isoformat()


def cpu_receipt(runner=RUNNER):
    runner = Path(runner)
    marker = runner / "done/127b_g8_tag_bench.rc"
    current = runner / "current"
    queue = runner / "queue"
    code = marker.read_text().strip() if marker.is_file() else None
    queued = sorted(p.name for p in queue.iterdir()) if queue.is_dir() else None
    active = current.read_text().strip() if current.is_file() else ""
    return dict(utc=utc(), marker=str(marker), marker_code=code,
                queued=queued, current=active,
                free=code == "0" and queued == [] and not active)


def require_cpu(study):
    receipt = cpu_receipt()
    path = Path(study) / "cpu_checks" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    write_json(path, receipt)
    if receipt["marker_code"] not in (None, "0"):
        raise RuntimeError("E_CPU_BENCH_FAILED: job 127b failed")
    if not receipt["free"]:
        raise RuntimeError("E_CPU_BUSY: runner queue or current job is not empty")


def neutral_graph(mol):
    """Only heavy-atom elements and adjacency, without template bond orders."""
    rw = Chem.RWMol()
    mapping = {}
    for a in mol.GetAtoms():
        if a.GetAtomicNum() <= 1:
            continue
        i = rw.AddAtom(Chem.Atom(a.GetAtomicNum()))
        rw.GetAtomWithIdx(i).SetNoImplicit(True)
        mapping[a.GetIdx()] = i
    for b in mol.GetBonds():
        a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if a in mapping and c in mapping:
            rw.AddBond(mapping[a], mapping[c], Chem.BondType.SINGLE)
    m = rw.GetMol()
    m.UpdatePropertyCache(strict=False)
    return m


def graph_checks(crystal, template):
    a, b = neutral_graph(crystal), neutral_graph(template)
    g1 = (a.GetNumAtoms() == b.GetNumAtoms() and a.GetNumBonds() == b.GetNumBonds()
          and a.HasSubstructMatch(b, useChirality=False))
    ca = Chem.MolToSmiles(Chem.RemoveHs(crystal), isomericSmiles=True)
    cb = Chem.MolToSmiles(Chem.RemoveHs(template), isomericSmiles=True)
    return dict(G1=bool(g1), G2=ca == cb, crystal_isomeric_smiles=ca, template_isomeric_smiles=cb)


def pilot_ids(ids):
    return sorted(set(ids), key=lambda ident: (hashlib.sha256((ident + ":F1").encode()).hexdigest(), ident))[:50]


def chain_mapping(names):
    names = sorted(set(names))
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
    if len(names) > len(alphabet):
        raise ValueError("E_PDB_FORMAT: more than 62 distinct chains")
    keep = {n: n for n in names if len(n) == 1 and n in alphabet}
    unused = iter(c for c in alphabet if c not in keep.values())
    return {n: keep[n] if n in keep else next(unused) for n in names}


def bundle_files(folder):
    """An explicit whitelist; never glob or recursively copy prepared data."""
    folder = Path(folder)
    result = [folder / n for n in DOCK_FILES]
    if not all(p.is_file() for p in result):
        raise ValueError("E_BUNDLE_INPUT: missing required dock input")
    return result


def slurm_template(partition="barbun"):
    if partition not in ("barbun", "debug"):
        raise ValueError("Unknown partition")
    return f"""#!/bin/bash
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks=40
#SBATCH --cpus-per-task=1
#SBATCH --array=0-{3 if partition == 'barbun' else 0}
set -euo pipefail
# tasks.tsv lists case-seed pairs; batches have up to 40 independent tasks.
# KITE_IMAGE is the preverified kite-judge 2.0.0 Apptainer image.
: "${{KITE_IMAGE:?Set KITE_IMAGE}}"
BATCH_OFFSET=$((40 * SLURM_ARRAY_TASK_ID))
export BATCH_OFFSET
mkdir -p runs logs status
srun --ntasks=40 --cpus-per-task=1 bash -c '
row=$(sed -n "$((BATCH_OFFSET + SLURM_PROCID + 1))p" tasks.tsv)
[ -n "$row" ] || exit 0
read -r case seed <<< "$row"
start=$(date +%s)
set +e
if [ ! -f "cases/$case/prep.json" ]; then
printf "%s\\t%s\\t%s\\t%s\\n" "$case" "$seed" "E_PREP_FAILED" "0" > "status/${{case}}_${{seed}}.tsv"
exit 0
fi
apptainer exec --bind "$PWD:/bundle" "$KITE_IMAGE" kite-judge dock --prepared "/bundle/cases/$case" --out "/bundle/runs/${{case}}_${{seed}}" --seed "$seed" --threads 1 > "logs/${{case}}_${{seed}}.log" 2>&1
rc=$?
printf "%s\\t%s\\t%s\\t%s\\n" "$case" "$seed" "$rc" "$(( $(date +%s) - start ))" > "status/${{case}}_${{seed}}.tsv"
exit 0
'
"""


def selected_rows():
    rows = [json.loads(l) for l in SELECTED.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected = read_json(F0 / "summary.json")["selected_jsonl_sha256"]
    if sha(SELECTED) != expected or len(rows) != 1515:
        raise RuntimeError("E_F0_INPUT: frozen selected file differs")
    return sorted(rows, key=lambda r: r["pdb_id"])


def freeze(study):
    require_cpu(study)
    rows = selected_rows()
    diff = subprocess.check_output(["git", "diff", "kite-judge-v1.1.1", "kite-judge-v2.0.0", "--",
                                    "package/kite_judge/prep_user.py", "package/kite_judge/prep_child.py"], cwd=ROOT)
    if diff:
        raise RuntimeError("E_PREP_VERSION: preparation differs between frozen tags")
    tagged = subprocess.check_output(["git", "rev-parse", "kite-judge-v2.0.0^{commit}"], cwd=ROOT, text=True).strip()
    wt_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip()
    if tagged != wt_head or subprocess.check_output(["git", "status", "--porcelain"], cwd=WORKTREE):
        raise RuntimeError("E_WORKTREE: tagged preparation worktree differs")
    for name in ("package/vendor/lipdock_prep/src/lipdock_studio/raw_structure.py", "tools/kite_judge_prep.py"):
        if sha(ROOT / name) != sha(WORKTREE / name):
            raise RuntimeError("E_REMOVAL_VERSION: frozen preparation rule differs")
    prep_hashes = {n: sha(WORKTREE / n) for n in ("package/kite_judge/prep_user.py", "package/kite_judge/prep_child.py")}
    source_hashes = {n: sha(ROOT / n) for n in ("tools/bench_f/f1.py", "tests/test_bench_f1.py",
                                              "docs/DESIGN_F_BENCHMARK.md", "docs/CODEX_PROMPT_BENCH_F1.md")}
    mmseqs = Path.home() / "kite_wsl/bin/mmseqs"
    reference = Path(read_json(F0 / "mmseqs_search_command.json")[3])
    # Position 3 of the recorded command is the target reference FASTA.
    if not reference.is_file():
        raise RuntimeError("E_REFERENCE_MISSING: F0 reference FASTA is absent")
    protocol = dict(utc=utc(), git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    tagged_head=tagged, worktree=str(WORKTREE), preparation_diff_empty=True,
                    preparation_hashes=prep_hashes, source_hashes=source_hashes,
                    selected_sha256=sha(SELECTED), selected_count=len(rows),
                    f0_summary_sha256=sha(F0 / "summary.json"), reference_fasta=str(reference), reference_sha256=sha(reference),
                    versions=dict(python=sys.version, rdkit=rdBase.rdkitVersion, numpy=np.__version__, gemmi=gemmi.__version__,
                                  mmseqs=subprocess.check_output([str(mmseqs), "version"], text=True).strip()),
                    mmseqs_sha256=sha(mmseqs), seeds=SEEDS,
                    query_fasta_sha256=sha(Path(read_json(F0 / "mmseqs_search_command.json")[2])),
                    sort_keys=dict(extract="pdb_id ascending", chains="sorted source auth chains; preserve legal single characters, then A-Z a-z 0-9",
                                   pilot="sha256(pdb_id + ':F1') hex ascending, then pdb_id; first 50",
                                   dockcheck="first two successful cases in frozen pilot order"),
                    graph_rule="G1: element/adjacency only; G2: isomeric canonical SMILES; no G2 exclusion",
                    crystal_connectivity="RDKit MolFromPDBBlock with default proximityBonding=True, sanitize=False; independent of SMILES; original mmCIF precision restored before stereo assignment",
                    pdb_components="all protein polymer chains plus nonpolymer components except the selected ligand; frozen preparation decides retention",
                    protocol_version="Addendum 1", preparation_ligand="crystal_ligand.sdf for both ligand and box-ligand",
                    frozen_removal_hashes={n: sha(ROOT / n) for n in (
                        "package/vendor/lipdock_prep/src/lipdock_studio/raw_structure.py", "tools/kite_judge_prep.py")},
                    removal_constants=dict(POCKET_KEEP_A=KP.POCKET_KEEP_A, COVALENT_A=KP.COVALENT_A),
                    g2_informational=True, decision_points=["Boltz-2 chain choice deferred to final report"],
                    network=False, network_guard="inherited seccomp denies AF_INET/AF_INET6 sockets",
                    crystal_rmsd=False, stock_query_placeholder_context_allowed=True)
    if (Path(study) / "addendum2_authority.json").exists():
        protocol.update(protocol_version="Addendum 2, attempt 2", attempt=2,
                        previous_attempt_status="FAILED", preparation_gate=0.90,
                        altloc_rule="max(sum occupancy, label == A, -ord(label)); blank or selected heavy atoms, clear altloc, reject duplicate names",
                        altloc_source="package/vendor/lipdock_prep/tools/b_panel_extended_preparation.py:67-75",
                        altloc_source_sha256=sha(ROOT / "package/vendor/lipdock_prep/tools/b_panel_extended_preparation.py"),
                        allowed_network_url="https://files.rcsb.org/ligands/download/<CODE>.cif",
                        network_exception="Only explicit prefetch of missing CCD codes; prepare and dock remain offline",
                        ccd_helper_sha256=sha(ROOT / "package/vendor/lipdock_prep/tools/b_ccd_receptor.py"),
                        macrocycle_rule_sha256=sha(ROOT / "package/vendor/lipdock_prep/src/lipdock/chemistry.py"),
                        same_pilot_ids=read_json(Path(study) / "addendum2_authority.json")["same_pilot_ids"])
    previous = Path(study) / ("attempt1_failed/protocol_freeze.json" if (Path(study) / "addendum2_authority.json").exists()
                              else "before_addendum1/protocol_freeze.json")
    if previous.exists():
        protocol["previous_protocol_sha256"] = sha(previous)
    dest = Path(study) / "protocol_freeze.json"
    if dest.exists():
        verify_protocol(study)
        return
    write_json(dest, protocol)


def verify_protocol(study):
    p = read_json(Path(study) / "protocol_freeze.json")
    for name, expected in p["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("E_SOURCE_CHANGED: " + name)
    if sha(SELECTED) != p["selected_sha256"]:
        raise RuntimeError("E_F0_INPUT: selected changed after freeze")
    for name, expected in p.get("frozen_removal_hashes", {}).items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("E_REMOVAL_SOURCE_CHANGED: " + name)
    if "altloc_source_sha256" in p and sha(ROOT / "package/vendor/lipdock_prep/tools/b_panel_extended_preparation.py") != p["altloc_source_sha256"]:
        raise RuntimeError("E_ALTLOC_SOURCE_CHANGED")
    for field, name in (("ccd_helper_sha256", "package/vendor/lipdock_prep/tools/b_ccd_receptor.py"),
                        ("macrocycle_rule_sha256", "package/vendor/lipdock_prep/src/lipdock/chemistry.py")):
        if field in p and sha(ROOT / name) != p[field]:
            raise RuntimeError("E_FROZEN_HELPER_CHANGED")
    return p


def cif_rows(block, category, fields):
    return [{key: ("" if value in (".", "?") else gemmi.cif.as_string(value)) for key, value in zip(fields, row)}
            for row in block.find([f"_{category}.{key}" for key in fields])]


def read_block(row):
    file = ROOT / row["files"]["assembly1"]["file"]
    if not file.is_file() or sha(file) != row["files"]["assembly1"]["sha256"]:
        raise RuntimeError("E_RAW_INPUT: missing or changed " + str(file))
    with gzip.open(file, "rt", encoding="utf-8") as f:
        return gemmi.cif.read_string(f.read()).sole_block()


def instance_graph(block, row):
    fields = ["label_asym_id", "label_comp_id", "auth_seq_id", "auth_asym_id", "label_atom_id",
              "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    atoms = [a for a in cif_rows(block, "atom_site", fields)
             if a["pdbx_PDB_model_num"] in ("", "1") and gemmi.Element(a["type_symbol"]).atomic_number > 1
             and ":".join(a[k] for k in ("label_asym_id", "label_comp_id", "auth_seq_id", "auth_asym_id")) == row["assembly_copy_id"]]
    if not atoms:
        raise ValueError("E_INSTANCE: frozen assembly instance not found")
    names = [a["label_atom_id"] for a in atoms]
    if len(set(names)) != len(names):
        raise ValueError("E_INSTANCE: duplicate atom names")
    # The RDKit AssignBondOrdersFromTemplate API uses a PDB-derived molecule.
    # Infer adjacency from the isolated crystal instance before consulting its
    # SMILES, using the installed RDKit parser defaults without new parameters.
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    residue = gemmi.Residue()
    residue.name = row["component_id"]
    residue.seqid = gemmi.SeqId(1, " ")
    for a in atoms:
        atom = gemmi.Atom()
        atom.name = a["label_atom_id"]
        atom.element = gemmi.Element(a["type_symbol"])
        atom.pos = gemmi.Position(*(float(a["Cartn_" + c]) for c in "xyz"))
        atom.occ = 1.0
        residue.add_atom(atom)
    chain.add_residue(residue)
    model.add_chain(chain)
    st.add_model(model)
    mol = Chem.MolFromPDBBlock(st.make_pdb_string(), sanitize=False, removeHs=False, proximityBonding=True)
    if mol is None or mol.GetNumAtoms() != len(atoms):
        raise ValueError("E_INSTANCE: RDKit crystal-instance parsing failed")
    mol.UpdatePropertyCache(strict=False)
    conf = Chem.Conformer(len(atoms))
    conf.Set3D(True)
    by_name = {a["label_atom_id"]: a for a in atoms}
    for i, atom in enumerate(mol.GetAtoms()):
        a = by_name[atom.GetPDBResidueInfo().GetName().strip()]
        xyz = [float(a["Cartn_" + c]) for c in "xyz"]
        if not all(math.isfinite(v) for v in xyz):
            raise ValueError("E_INSTANCE: nonfinite crystal coordinates")
        conf.SetAtomPosition(i, xyz)
    mol.RemoveAllConformers()
    mol.AddConformer(conf)
    return mol


def component_decision(residue, xyz_ligand, xyz_polymer, linked=False):
    xyz = np.asarray([list(a.pos) for a in residue if not a.element.is_hydrogen], dtype=float).reshape(-1, 3)
    def distance(other):
        if not len(xyz) or not len(other):
            return None
        return float(np.sqrt(min(np.min(np.sum((other - a) ** 2, axis=1)) for a in xyz)))
    poly, ligand = distance(xyz_polymer), distance(xyz_ligand)
    allowed, reason = removal_policy(residue)
    kind = residue_kind(residue)
    metal = any(a.element.is_metal for a in residue)
    covalent = linked or (poly is not None and poly <= KP.COVALENT_A)
    omit = kind == "water" or (not metal and residue.name not in COFACTORS and not covalent
                                and poly is not None and poly > KP.COVALENT_A
                                and ligand is not None and ligand > KP.POCKET_KEEP_A and allowed)
    return dict(name=residue.name, residue=str(residue.seqid), kind=kind, contains_metal=metal,
                cofactor=residue.name in COFACTORS, covalent_record=linked, covalent=covalent,
                polymer_distance_A=poly, ligand_distance_A=ligand, removal_allowed=allowed,
                removal_policy_reason=reason, action="omit" if omit else "retain")


def select_altloc(residue, key):
    # Exact existing b_panel_extended_preparation.py lines 67-75 rule.
    labels = sorted({a.altloc for a in residue if a.altloc != '\x00'})
    label = max(labels, key=lambda l: (sum(a.occ for a in residue if a.altloc == l), l == 'A', -ord(l))) if labels else ''
    kept = [a for a in residue if not a.element.is_hydrogen and a.altloc in ('\x00', label)]
    if len({a.name for a in kept}) != len(kept):
        raise ValueError("E_ALTLOC_DUPLICATE: duplicate atoms after altloc selection")
    selected = residue.clone()
    while len(selected):
        del selected[-1]
    for atom in kept:
        copy = atom.clone()
        copy.altloc = '\x00'
        selected.add_atom(copy)
    decision = dict(key=list(key), chosen=label, available=labels, rule="max summed occupancy, tie A") if labels else None
    return selected, decision


def protein_pdb(block, row, dest, decisions=None, altlocs=None):
    st = gemmi.make_structure_from_block(block)
    st.setup_entities()
    if altlocs is not None:
        for chain in st[0]:
            for residue in chain:
                chosen, decision = select_altloc(residue, (chain.name, str(residue.seqid), residue.name))
                while len(residue):
                    del residue[-1]
                for atom in chosen:
                    residue.add_atom(atom)
                if decision:
                    altlocs.append(decision)
    protein_asym = set()
    entities = {r["entity_id"] for r in cif_rows(block, "entity_poly", ["entity_id", "type"])
                if r["type"].startswith("polypeptide")}
    protein_asym |= {r["id"] for r in cif_rows(block, "struct_asym", ["id", "entity_id"]) if r["entity_id"] in entities}
    ligand_chain, ligand_comp, ligand_seq, ligand_auth = row["assembly_copy_id"].split(":")
    xyz_ligand = np.asarray(instance_graph(block, row).GetConformer().GetPositions())
    xyz_polymer = np.asarray([list(a.pos) for c in st[0] for r in c
                             if residue_kind(r) in ("protein", "unsupported_polymer")
                             for a in r if not a.element.is_hydrogen], dtype=float).reshape(-1, 3)
    linked = {(p.chain_name, str(p.res_id.seqid.num), p.res_id.name)
              for conn in st.connections if conn.type.name in ("Covale", "Disulf")
              for p in (conn.partner1, conn.partner2)}
    out = gemmi.Structure()
    out.name = row["pdb_id"]
    model = gemmi.Model("1")
    chains = []
    for chain in st[0]:
        new = gemmi.Chain(chain.name)
        for residue in chain:
            is_selected = (residue.subchain == ligand_chain and residue.name == ligand_comp
                           and str(residue.seqid.num) == ligand_seq and chain.name == ligand_auth)
            if is_selected:
                continue
            # Retain all nonpolymer components for the frozen preparation policy,
            # including metals and cofactors; no protein-chain crop.
            if residue.subchain in protein_asym or residue.entity_type != gemmi.EntityType.Polymer:
                if not (-999 <= residue.seqid.num <= 9999) or len(residue.name) > 3:
                    if residue.entity_type != gemmi.EntityType.Polymer:
                        decision = component_decision(residue, xyz_ligand, xyz_polymer,
                            (chain.name, str(residue.seqid.num), residue.name) in linked)
                        decision.update(chain=chain.name, label_asym_id=residue.subchain)
                        if decisions is not None:
                            decisions.append(decision)
                        if decision["action"] == "omit":
                            continue
                    raise ValueError("E_PDB_FORMAT: residue identifier exceeds PDB limits")
                for atom in residue:
                    if len(atom.name) > 4 or any(v < -999.999 or v > 9999.999 for v in atom.pos):
                        raise ValueError("E_PDB_FORMAT: atom fields exceed PDB limits")
                new.add_residue(residue.clone())
        if len(new):
            chains.append(new)
    if sum(len(r) for c in chains for r in c) + len(chains) > 99999:
        raise ValueError("E_PDB_FORMAT: atom serial capacity exceeded")
    mapping = chain_mapping(c.name for c in chains)
    for c in chains:
        c.name = mapping[c.name]
        model.add_chain(c)
    out.add_model(model)
    out.write_pdb(str(dest))
    # Format roundtrip is a count check, never a pose/RMSD comparison.
    reread = gemmi.read_pdb(str(dest))
    expected = sum(len(r) for c in model for r in c)
    actual = sum(len(r) for c in reread[0] for r in c)
    if expected != actual:
        raise ValueError("E_PDB_FORMAT: atom count changed during PDB write")
    return mapping


def output_hashes(folder):
    return {p.name: sha(p) for p in sorted(Path(folder).glob("*")) if p.is_file() and p.name != "receipt.json"}


def resume_case(folder, input_hash):
    path = Path(folder) / "receipt.json"
    if not path.exists():
        return None
    record = read_json(path)
    if record["input_hash"] != input_hash:
        raise RuntimeError("E_RESUME_INPUT: frozen case inputs differ")
    for name, expected in record["outputs"].items():
        if sha(Path(folder) / name) != expected:
            raise RuntimeError("E_RESUME_OUTPUT: extracted output differs")
    return record


def summary(study, stage, records, **extra):
    result = dict(stage=stage, utc=utc(), count=len(records), statuses=dict(Counter(r["status"] for r in records)), **extra)
    write_json(Path(study) / (stage + "_summary.json"), result)
    write_json(Path(study) / (stage + "_records.json"), records)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def extract(study):
    require_cpu(study)
    verify_protocol(study)
    attempt2 = (Path(study) / "addendum2_authority.json").is_file()
    if not attempt2 and (Path(study) / "addendum1_authority.json").is_file():
        return repair_extract(study)
    root = extract_root(study)
    authority = read_json(Path(study) / "addendum2_authority.json") if attempt2 else None
    records = []
    for index, row in enumerate(selected_rows()):
        require_cpu(study)
        folder = root / row["pdb_id"]
        inp = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        record = resume_case(folder, inp)
        if record is None:
            folder.mkdir(parents=True, exist_ok=True)
            start = time.perf_counter()
            record = dict(pdb_id=row["pdb_id"], input_hash=inp, status="OK", G1=None, G2=None,
                          attempt=2 if attempt2 else 1, component_decisions=[], altloc_choices=[])
            try:
                block = read_block(row)
                raw = instance_graph(block, row)
                template = Chem.MolFromSmiles(row["SMILES_stereo"])
                if template is None:
                    raise RuntimeError("E_F0_SMILES: frozen stereo SMILES cannot be read")
                ga, gb = neutral_graph(raw), neutral_graph(template)
                record["G1"] = (ga.GetNumAtoms() == gb.GetNumAtoms() and ga.GetNumBonds() == gb.GetNumBonds()
                                and ga.HasSubstructMatch(gb))
                write_json(folder / "crystal_graph.json", dict(elements=[a.GetAtomicNum() for a in ga.GetAtoms()],
                           bonds=[[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in ga.GetBonds()]))
                if not record["G1"]:
                    # Equal isomeric SMILES would imply equal element/adjacency
                    # graphs. G2 is therefore false without forcing bond orders.
                    record.update(status="E_G1_GRAPH", G2=False, G2_reason="G1 nonisomorphic heavy-atom graph")
                else:
                    # RDKit's installed API explicitly requires a template
                    # without explicit hydrogen atoms. G2 still compares with
                    # the original stereo SMILES used by preparation.
                    crystal = AllChem.AssignBondOrdersFromTemplate(Chem.RemoveAllHs(template), raw)
                    Chem.AssignStereochemistryFrom3D(crystal, replaceExistingTags=True)
                    checks = graph_checks(crystal, template)
                    record.update(checks)
                    with Chem.SDWriter(str(folder / "crystal_ligand.sdf")) as writer:
                        writer.write(crystal)
                    query = Chem.Mol(template)
                    query.RemoveAllConformers()
                    rdDepictor.Compute2DCoords(query)
                    with Chem.SDWriter(str(folder / "query_ligand.sdf")) as writer:
                        writer.write(query)
                    record["chain_mapping"] = protein_pdb(block, row, folder / "protein.pdb",
                         record["component_decisions"], record["altloc_choices"] if attempt2 else None)
            except RuntimeError:
                # Missing immutable inputs stop the whole run.
                record.update(status="E_INPUT_STOP", wall_s=time.perf_counter() - start, outputs=output_hashes(folder))
                write_json(folder / "receipt.json", record)
                raise
            except Exception as error:
                message = str(error)
                code = "E_PDB_FORMAT" if message.startswith("E_PDB_FORMAT") else "E_EXTRACT"
                record.update(status=code, error_type=type(error).__name__, reason=message)
            record.update(wall_s=time.perf_counter() - start, outputs=output_hashes(folder))
            write_json(folder / "receipt.json", record)
        records.append(record)
        if attempt2:
            ident = row["pdb_id"]
            if record["outputs"].get("crystal_ligand.sdf") != authority["baseline_crystal_hashes"][ident]:
                raise RuntimeError("E_CRYSTAL_CHANGED: " + ident)
            if record["G1"] != authority["baseline_G1"][ident]:
                raise RuntimeError("E_G1_CHANGED: " + ident)
        if index % 50 == 0:
            print(f"extract {index + 1}/1515", flush=True)
    return summary(study, "extract", records, attempt=2 if attempt2 else 1,
                   crystal_hashes_unchanged=attempt2, G1_unchanged=attempt2,
                   altloc_choice_count=sum(len(r.get("altloc_choices", [])) for r in records))


def native_stage(study, name):
    target = Path.home() / "kite_wsl/work" / Path(study).name / name
    target.mkdir(parents=True, exist_ok=True)
    link = Path(study) / name
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)
    if link.resolve() != target.resolve():
        raise RuntimeError("E_NATIVE_STAGE: unexpected stage path")
    return target


def extract_root(study):
    return native_stage(study, "extract_attempt2") if (Path(study) / "addendum2_authority.json").is_file() else Path(study) / "extract"


def repair_extract(study):
    ids = (Path(study) / "extract_pdb_format_error_ids.txt").read_text().splitlines()
    if len(ids) != 159 or len(set(ids)) != 159:
        raise RuntimeError("E_REPAIR_SCOPE: original 159 ids required")
    archive = native_stage(study, "extract_before_addendum1")
    records = []
    protected = read_json(Path(study) / "addendum1_authority.json")["untouched_case_receipt_hashes"]
    for row in selected_rows():
        ident = row["pdb_id"]
        folder = Path(study) / "extract" / ident
        inp = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        old = resume_case(folder, inp)
        if ident not in ids:
            if sha(folder / "receipt.json") != protected[ident]:
                raise RuntimeError("E_UNTOUCHED_CASE_CHANGED: " + ident)
            records.append(old)
            continue
        if old and old.get("addendum1_repair"):
            records.append(old)
            continue
        require_cpu(study)
        if (archive / ident).exists():
            raise RuntimeError("E_REPAIR_INTERRUPTED: preserve incomplete case " + ident)
        if old["status"] != "E_PDB_FORMAT":
            raise RuntimeError("E_REPAIR_SCOPE: case not E_PDB_FORMAT")
        native_folder = folder.resolve()
        if native_folder.parent != (Path.home() / "kite_wsl/work" / Path(study).name / "extract"):
            raise RuntimeError("E_REPAIR_PATH")
        native_folder.rename(archive / ident)
        native_folder.mkdir()
        for name in old["outputs"]:
            shutil.copyfile(archive / ident / name, native_folder / name)
        record = dict(old, status="OK", addendum1_repair=True, component_decisions=[],
                      previous_receipt_sha256=sha(archive / ident / "receipt.json"))
        record.pop("reason", None)
        record.pop("error_type", None)
        start = time.perf_counter()
        try:
            record["chain_mapping"] = protein_pdb(read_block(row), row, native_folder / "protein.pdb",
                                                   record["component_decisions"])
        except ValueError as error:
            if not str(error).startswith("E_PDB_FORMAT"):
                raise
            record.update(status="E_PDB_FORMAT", reason=str(error), error_type=type(error).__name__)
        record.update(wall_s=time.perf_counter() - start, outputs=output_hashes(native_folder))
        for name in ("crystal_ligand.sdf", "query_ligand.sdf", "crystal_graph.json"):
            if record["outputs"][name] != old["outputs"][name]:
                raise RuntimeError("E_REPAIR_LIGAND_CHANGED")
        write_json(native_folder / "receipt.json", record)
        records.append(record)
        print("repair " + ident + " " + record["status"], flush=True)
    return summary(study, "extract", records, repair_scope_count=159, untouched_verified=len(protected),
                   repaired_success=sum(r.get("addendum1_repair", False) and r["status"] == "OK" for r in records))


def graphcheck(study):
    require_cpu(study)
    verify_protocol(study)
    records, excluded, mismatches, unknown = [], [], [], []
    for row in selected_rows():
        folder = extract_root(study) / row["pdb_id"]
        receipt = resume_case(folder, hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest())
        if receipt is None:
            raise RuntimeError("E_STAGE_ORDER: extract must finish first")
        g1, g2 = receipt.get("G1"), receipt.get("G2")
        boltz_smiles = None
        sdf = folder / "crystal_ligand.sdf"
        if sdf.exists():
            crystal = Chem.MolFromMolFile(str(sdf), removeHs=False)
            if crystal is None:
                raise RuntimeError("E_EXTRACT_OUTPUT: crystal SDF no longer readable")
            Chem.AssignStereochemistryFrom3D(crystal, replaceExistingTags=True)
            checked = graph_checks(crystal, Chem.MolFromSmiles(row["SMILES_stereo"]))
            g1, g2 = checked["G1"], checked["G2"]
            boltz_smiles = checked["crystal_isomeric_smiles"]
        if g1 is False:
            excluded.append(row["pdb_id"])
        if g2 is False:
            mismatches.append(row["pdb_id"])
        if g1 is None or g2 is None:
            unknown.append(row["pdb_id"])
        status = "G1_EXCLUDED" if g1 is False else "G2_MISMATCH" if g2 is False else "CHECK_UNAVAILABLE" if g2 is None else "OK"
        records.append(dict(pdb_id=row["pdb_id"], G1=g1, G2=g2, boltz_smiles=boltz_smiles,
                            status=status, extract_status=receipt["status"]))
    result = summary(study, "graphcheck", records, g1_excluded_ids=excluded, g2_mismatch_ids=mismatches,
                     unavailable_ids=unknown, g2_excluded=False,
                     g2_informational=True, decision_required=False)
    if unknown:
        raise RuntimeError("E_GRAPH_UNAVAILABLE")
    write_json(Path(study) / "ligand_annotations.json", {r["pdb_id"]: dict(boltz_smiles=r["boltz_smiles"], G1=r["G1"])
                                                        for r in records})
    if result["decision_required"]:
        write_json(Path(study) / "decision_pending.json", dict(point="G2", utc=utc(),
                   mismatch_ids=mismatches, unavailable_ids=unknown, downstream_started=False))
    return result


def require_g2_decision(study):
    report = Path(study) / "graphcheck_summary.json"
    if not report.is_file():
        raise RuntimeError("E_STAGE_ORDER: graphcheck must finish first")
    if read_json(report)["decision_required"]:
        decision = Path(study) / "g2_user_decision.json"
        if (not decision.is_file() or read_json(decision).get("graphcheck_summary_sha256") != sha(report)
                or read_json(decision).get("authority") != "direct user instruction"):
            raise RuntimeError("E_USER_DECISION: G2 mismatch handling requires the user's recorded decision")


def strata_name(identity, tanimoto):
    if identity < 0.30:
        return "new_target"
    return "known_target_new_ligand" if tanimoto < 0.70 else "similar"


def sensitivity(study):
    require_cpu(study)
    p = verify_protocol(study)
    require_g2_decision(study)
    original = read_json(F0 / "mmseqs_search_command.json")
    if sha(Path(original[2])) != p["query_fasta_sha256"]:
        raise RuntimeError("E_QUERY_CHANGED")
    if sha(Path(p["reference_fasta"])) != p["reference_sha256"]:
        raise RuntimeError("E_REFERENCE_CHANGED")
    work = native_stage(study, "sensitivity")
    output = work / "identity.tsv"
    cmd = list(original)
    cmd[4], cmd[5] = str(output), str(work / "tmp")
    cmd[cmd.index("-c") + 1] = "0"
    done = work / "search_receipt.json"
    if done.is_file():
        r = read_json(done)
        if r["command"] != cmd or r["output_sha256"] != sha(output) or r["query_sha256"] != sha(Path(cmd[2])):
            raise RuntimeError("E_SENSITIVITY_RESUME")
    else:
        if output.exists():
            raise RuntimeError("E_INCOMPLETE_SEARCH: preserve the prior MMseqs output for review")
        require_cpu(study)
        with (work / "mmseqs.log").open("wb") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        write_json(work / "command.json", cmd)
        if rc:
            raise RuntimeError(f"E_MMSEQS: exit {rc}")
        write_json(done, dict(command=cmd, exit_code=rc, output_sha256=sha(output), query_sha256=sha(Path(cmd[2])), utc=utc()))
    maxima = {}
    for line in output.read_text().splitlines():
        q, target, value = line.split("\t")
        maxima[q] = max(maxima.get(q, 0), float(value))
    rows = []
    for r in selected_rows():
        ident = r["pdb_id"]
        rows.append(dict(pdb_id=ident, status="OK", identity_c05=r["max_identity"], identity_c0=maxima.get(ident, 0),
                         no_alignment_c0=ident not in maxima, stratum_c05=r["stratum"],
                         stratum_c0=strata_name(maxima.get(ident, 0), r["max_Tanimoto"])))
    return summary(study, "sensitivity", rows, all_f0_selected=True,
                   c05=dict(Counter(r["stratum_c05"] for r in rows)), c0=dict(Counter(r["stratum_c0"] for r in rows)),
                   command=cmd, reference_fasta_sha256=p["reference_sha256"])


def quartiles(values):
    if not values:
        return None
    a = np.asarray(values, dtype=float)
    q = np.percentile(a, [0, 25, 50, 75, 100], method="linear")
    return dict(zip(("min", "q25", "median", "q75", "max"), map(float, q)))


def boltz_counts(block, row):
    polys = {r["entity_id"]: "".join(r["pdbx_seq_one_letter_code_can"].split())
             for r in cif_rows(block, "entity_poly", ["entity_id", "type", "pdbx_seq_one_letter_code_can"])
             if r["type"].startswith("polypeptide")}
    chains = {r["id"]: polys[r["entity_id"]] for r in cif_rows(block, "struct_asym", ["id", "entity_id"])
              if r["entity_id"] in polys}
    fields = ["label_asym_id", "label_comp_id", "auth_seq_id", "auth_asym_id", "type_symbol",
              "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num"]
    atoms = [a for a in cif_rows(block, "atom_site", fields)
             if a["pdbx_PDB_model_num"] in ("", "1") and gemmi.Element(a["type_symbol"]).atomic_number > 1]
    ligand = np.array([[float(a["Cartn_" + c]) for c in "xyz"] for a in atoms
                       if ":".join(a[k] for k in ("label_asym_id", "label_comp_id", "auth_seq_id", "auth_asym_id")) == row["assembly_copy_id"]])
    if not len(ligand):
        raise RuntimeError("E_BOLTZ_INSTANCE: ligand missing")
    present = {a["label_asym_id"] for a in atoms if a["label_asym_id"] in chains}
    near = set()
    for a in atoms:
        chain = a["label_asym_id"]
        if chain not in chains or chain in near:
            continue
        xyz = np.array([float(a["Cartn_" + c]) for c in "xyz"])
        if np.any(np.sum((ligand - xyz) ** 2, axis=1) <= 10.0 ** 2):
            near.add(chain)
    if not near:
        raise RuntimeError("E_BOLTZ_CHAIN: no protein chain within 10 A")
    a = sum(len(chains[c]) for c in present)
    b = sum(len(chains[c]) for c in near)
    return dict(protein_residues_A=a, protein_residues_B=b, ligand_heavy_atoms=len(ligand),
                tokens_A=a + len(ligand), tokens_B=b + len(ligand), chains_A=sorted(present), chains_B=sorted(near))


def boltz_stats(study):
    require_cpu(study)
    verify_protocol(study)
    require_g2_decision(study)
    rows = []
    for r in selected_rows():
        require_cpu(study)
        rows.append(dict(pdb_id=r["pdb_id"], status="OK", **boltz_counts(read_block(r), r)))
    distributions = {key: quartiles([r[key] for r in rows])
                     for key in ("protein_residues_A", "protein_residues_B", "tokens_A", "tokens_B", "ligand_heavy_atoms")}
    exceeds = {key: {str(t): sum(r[key] > t for r in rows) for t in (1500, 2500)}
               for key in ("protein_residues_A", "protein_residues_B", "tokens_A", "tokens_B")}
    result = summary(study, "boltz_stats", rows, distributions=distributions, exceeds=exceeds,
                     residue_definition="full canonical entity sequence per observed assembly protein chain copy",
                     quartile_method="numpy percentile linear", chains_chosen=False, decision_required=False,
                     user_chain_decision_deferred=True)
    write_json(Path(study) / "decision_pending.json", dict(point="Boltz-2 chain choice", utc=utc(),
               summary_sha256=sha(Path(study) / "boltz_stats_summary.json"), downstream_started=False))
    return result


def deny_network():
    """Kernel filter inherited through exec/fork; frozen package stays unchanged."""
    libname = ctypes.util.find_library("seccomp")
    if not libname:
        raise RuntimeError("E_OFFLINE_GUARD: libseccomp missing")
    lib = ctypes.CDLL(libname, use_errno=True)
    class ArgCmp(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_int),
                    ("datum_a", ctypes.c_uint64), ("datum_b", ctypes.c_uint64)]
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                          ctypes.c_uint, ctypes.POINTER(ArgCmp)]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("E_OFFLINE_GUARD: init failed")
    try:
        for syscall in (b"socket", b"socketpair"):
            number = lib.seccomp_syscall_resolve_name(syscall)
            for family in (2, 10):  # AF_INET and AF_INET6; UNIX IPC remains available.
                cmp = ArgCmp(0, 4, family, 0)  # SCMP_CMP_EQ
                if number < 0 or lib.seccomp_rule_add_array(ctx, 0x00050001, number, 1, ctypes.byref(cmp)):
                    raise RuntimeError("E_OFFLINE_GUARD: rule failed")
        if lib.seccomp_load(ctx):
            raise RuntimeError("E_OFFLINE_GUARD: load failed")
    finally:
        lib.seccomp_release(ctx)


def offline_process(command, log, *, timeout=None, env=None, cwd=None):
    wrapped = [sys.executable, str(Path(__file__).resolve()), "_offline_exec", *map(str, command)]
    start = time.perf_counter()
    with Path(log).open("wb") as handle:
        process = subprocess.Popen(wrapped, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True, env=env, cwd=cwd)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            code = 124
    return code, time.perf_counter() - start


def package_env():
    env = dict(os.environ, PYTHONPATH=":".join(str(WORKTREE / p) for p in ("src", "tools", "package")),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def runtime_path(study):
    path = Path(study) / "runtime_attempt2/runtime.json"
    return path.resolve() if (Path(study) / "addendum2_authority.json").exists() else WORKTREE / "package/runtime.wsl.json"


def prepare_command(folder, out, runtime=None):
    ligand = Path(folder) / "crystal_ligand.sdf"
    return [sys.executable, "-m", "kite_judge", "prepare", "--protein", str(Path(folder) / "protein.pdb"),
            "--ligand", str(ligand), "--box-ligand", str(ligand), "--out", str(out),
            "--runtime", str(runtime or WORKTREE / "package/runtime.wsl.json")]


def pilot_gate(records):
    if len(records) != 50:
        raise RuntimeError("E_PILOT_DENOMINATOR: expected 50 cases")
    n = sum(r["status"] == "OK" for r in records)
    return dict(prepared=n, denominator=50, success_rate=n / 50, threshold=0.90, passed=n >= 45,
                median_wall_s=float(np.median([r["wall_s"] for r in records])))


def pilot(study):
    require_cpu(study)
    verify_protocol(study)
    require_g2_decision(study)
    graph = read_json(Path(study) / "graphcheck_records.json")
    attempt2 = (Path(study) / "addendum2_authority.json").is_file()
    ids = (read_json(Path(study) / "addendum2_authority.json")["same_pilot_ids"] if attempt2 else
           pilot_ids(r["pdb_id"] for r in graph if r["G1"] is True and r["extract_status"] == "OK"))
    if len(ids) != 50:
        raise RuntimeError("E_PILOT_TOO_SMALL")
    if attempt2:
        status = {r["pdb_id"]: r for r in graph}
        if any(status[i]["G1"] is not True or status[i]["extract_status"] != "OK" for i in ids):
            raise RuntimeError("E_SAME_PILOT_INPUT_UNAVAILABLE")
        verify_ccd_cache(study)
    work = native_stage(study, "pilot_attempt2" if attempt2 else "pilot")
    selection = work / "selection.json"
    if selection.exists() and read_json(selection) != ids:
        raise RuntimeError("E_PILOT_SELECTION_CHANGED")
    write_json(selection, ids)
    workers = max(1, (os.cpu_count() or 1) - 2)
    def one(ident):
        require_cpu(study)
        out = work / ident
        receipt = work / (ident + ".receipt.json")
        folder = extract_root(study) / ident
        cmd = prepare_command(folder, out, runtime_path(study))
        inputs = {n: sha(folder / n) for n in ("protein.pdb", "crystal_ligand.sdf")}
        if receipt.exists():
            old = read_json(receipt)
            if old["command"] != cmd or old["input_hashes"] != inputs:
                raise RuntimeError("E_PILOT_RESUME_CHANGED")
            if old["status"] == "OK":
                for name, expected in old["prepared_hashes"].items():
                    if sha(out / "prepared" / name) != expected:
                        raise RuntimeError("E_PREPARED_CHANGED")
            return old
        if out.exists():
            raise RuntimeError("E_PILOT_INTERRUPTED: preserve incomplete case " + ident)
        code, wall = offline_process(cmd, work / (ident + ".log"), timeout=900,
                                     env=package_env(), cwd=WORKTREE)
        pj = out / "prepared/prep.json"
        prep = read_json(pj) if pj.exists() else {}
        status = str(prep.get("status", "E_NO_PREP_STATUS"))
        ok = code == 0 and status.startswith("prepared_")
        record = dict(pdb_id=ident, status="OK" if ok else status, preparation_status=status,
                      error_code=None if ok else ("E_TIMEOUT" if code == 124 else status),
                      exit_code=code, wall_s=wall, command=cmd, input_hashes=inputs,
                      network_guard=True, timeout_s=900, prepared_folder=str(out / "prepared"))
        if ok:
            record["prepared_hashes"] = {p.name: sha(p) for p in bundle_files(out / "prepared")}
        write_json(receipt, record)
        print("pilot " + ident + " " + record["status"], flush=True)
        return record
    completed = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, i): i for i in ids}
        for future in as_completed(futures):
            r = future.result()
            completed[r["pdb_id"]] = r
    records = [completed[i] for i in ids]
    gate = pilot_gate(records)
    if attempt2:
        verify_ccd_cache(study)
    return summary(study, "pilot", records, workers=workers, cores=os.cpu_count(), pilot_order=ids,
                   attempt=2 if attempt2 else 1, same_pilot_ids=attempt2,
                   gate=gate, gate_failed=not gate["passed"])


def require_pilot(study):
    result = read_json(Path(study) / "pilot_summary.json")
    if not result["gate"]["passed"]:
        raise RuntimeError("E_F1_GATE_FAILED")
    return read_json(Path(study) / "pilot_records.json")


def has_macrocycle(mol):
    return any(len(r) > 8 for r in mol.GetRingInfo().AtomRings())


def ccd_url(code):
    if not code or not all(c in string.ascii_uppercase + string.digits for c in code) or len(code) > 3:
        raise RuntimeError("E_CCD_CODE: invalid written PDB component code")
    return "https://files.rcsb.org/ligands/download/" + code + ".cif"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("E_CCD_REDIRECT: only the exact approved URL is allowed")


def cache_file_hashes(folder):
    return {p.name: sha(p) for p in sorted(Path(folder).iterdir()) if p.is_file()}


def ccd_cache(study):
    require_cpu(study)
    verify_protocol(study)
    from kite_judge.runtime import Runtime
    from kite_judge.blobs import unpack, pack_union
    rt = Runtime.load(WORKTREE / "package/runtime.wsl.json")
    work = native_stage(study, "runtime_attempt2")
    cache = native_stage(study, "ccd_cache_attempt2")
    original_tar = rt.blobs_dir / "ccd_cache.tar"
    done = Path(study) / "ccd_cache_summary.json"
    if done.exists():
        verify_ccd_cache(study)
        return read_json(done)
    baseline = work / "original_cache_receipt.json"
    if not baseline.exists():
        if any(cache.iterdir()):
            raise RuntimeError("E_CCD_CACHE_INTERRUPTED: preserve unexplained prior cache")
        unpack(original_tar, cache)
        original_hashes = cache_file_hashes(cache)
        sample = Path(read_json(Path(study) / "attempt1_failed/pilot_records.json")[0]["prepared_folder"]).parent / "_ws/home/kite_wsl/judge/ccd_cache"
        if cache_file_hashes(sample) != original_hashes:
            raise RuntimeError("E_CCD_RUNTIME_CACHE: original cache does not match runtime archive")
        write_json(baseline, dict(original_tar=str(original_tar), original_tar_sha256=sha(original_tar),
                   runtime_cache_directory=str(sample), original_hashes=original_hashes))
    original = read_json(baseline)
    # The same named graph inventory used by the frozen CCD receptor helper.
    template_path = work / "named_templates.json"
    if not template_path.exists():
        env = package_env()
        env["PYTHONPATH"] += ":" + str(rt.lipdock_root / "src") + ":" + str(rt.lipdock_root / "tools")
        script = ("import json,importlib.metadata; from meeko import ResidueChemTemplates; "
            "from b_named_receptor import add_explicit_templates; "
            "t=ResidueChemTemplates.create_from_defaults(); add_explicit_templates(t); "
            "keys=set(t.residue_templates)|set(t.ambiguous); "
            "d={k:[[n for a,n in zip(t.residue_templates[c].mol.GetAtoms(),t.residue_templates[c].atom_names) "
            "if a.GetAtomicNum()!=1] for c in t.ambiguous.get(k,[k]) if c in t.residue_templates] for k in keys}; "
            "print(json.dumps(dict(templates=d,meeko_version=importlib.metadata.version('meeko')),sort_keys=True))")
        code, wall = offline_process([str(rt.prep_python), "-c", script], template_path,
                                      env=env, cwd=WORKTREE)
        if code:
            raise RuntimeError("E_CCD_TEMPLATE_INVENTORY")
        read_json(template_path)
    templates = read_json(template_path)["templates"]
    inventory, named, water = Counter(), Counter(), Counter()
    macrocycles, readable = 0, 0
    for row in read_json(Path(study) / "extract_records.json"):
        folder = extract_root(study) / row["pdb_id"]
        sdf = folder / "crystal_ligand.sdf"
        if sdf.exists():
            mol = Chem.MolFromMolFile(str(sdf), removeHs=False)
            if mol is None:
                raise RuntimeError("E_MACROCYCLE_INPUT")
            readable += 1
            macrocycles += int(has_macrocycle(mol))
        pdb = folder / "protein.pdb"
        if row["status"] != "OK" or not pdb.exists():
            continue
        st = gemmi.read_pdb(str(pdb))
        for chain in st[0]:
            for residue in chain:
                names = {a.name for a in residue if not a.element.is_hydrogen}
                if residue.is_water():
                    water[residue.name] += 1
                elif residue.name in STANDARD or any(names == set(n) for n in templates.get(residue.name, [])):
                    named[residue.name] += 1
                else:
                    inventory[residue.name] += 1
    write_json(work / "needed_codes.json", dict(needing_ccd=dict(inventory), named_templates=dict(named),
                waters_omitted_by_frozen_preparation=dict(water), sort_key="CCD code ascending",
                helper_sha256=sha(rt.lipdock_root / "tools/b_ccd_receptor.py"),
                meeko_inventory_sha256=sha(template_path)))
    write_json(Path(study) / "macrocycle_count.json", dict(count=macrocycles, readable_crystal_ligands=readable,
                total_selected=1515, definition="any RDKit AtomRings ring has >8 atoms; same frozen ligand scope", count_only=True))
    opener = urllib.request.build_opener(NoRedirect())
    downloads = []
    for code in sorted(inventory):
        url = ccd_url(code)
        path = cache / (code + ".cif")
        receipt = work / "download_receipts" / (code + ".json")
        if code + ".cif" in original["original_hashes"]:
            if sha(path) != original["original_hashes"][path.name]:
                raise RuntimeError("E_ORIGINAL_CACHE_CHANGED")
            continue
        if receipt.exists():
            r = read_json(receipt)
            if r["url"] != url or r["sha256"] != sha(path):
                raise RuntimeError("E_CCD_DOWNLOAD_RESUME")
        else:
            if path.exists():
                raise RuntimeError("E_CCD_DOWNLOAD_INTERRUPTED")
            with opener.open(url, timeout=30) as response:
                if response.geturl() != url:
                    raise RuntimeError("E_CCD_URL_CHANGED")
                data = response.read()
            block = gemmi.cif.read_string(data.decode("utf-8")).sole_block()
            identity = block.find_value("_chem_comp.id")
            if identity is None or gemmi.cif.as_string(identity) != code:
                raise RuntimeError("E_CCD_IDENTITY")
            path.write_bytes(data)
            r = dict(code=code, url=url, sha256=sha(path), size_bytes=len(data), utc=utc())
            write_json(receipt, r)
        downloads.append(dict(status="DOWNLOADED", **r))
        print("ccd " + code, flush=True)
    assets, blobs = work / "assets", work / "blobs"
    assets.mkdir(exist_ok=True)
    blobs.mkdir(exist_ok=True)
    for source in rt.assets_dir.iterdir():
        if source.name == "MANIFEST.json":
            continue
        dest = assets / source.name
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=source.is_dir())
    for source in rt.blobs_dir.iterdir():
        if source.name == "ccd_cache.tar":
            continue
        dest = blobs / source.name
        if not dest.exists():
            dest.symlink_to(source, target_is_directory=source.is_dir())
    tar_path = blobs / "ccd_cache.tar"
    if not tar_path.exists():
        pack_union([cache], tar_path)
    with tarfile.open(tar_path) as tar:
        packed = {member.name: hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                  for member in tar.getmembers() if member.isfile()}
    if packed != cache_file_hashes(cache):
        raise RuntimeError("E_CCD_NEW_ARCHIVE_CONTENT")
    m = read_json(rt.assets_dir / "MANIFEST.json")
    entries = [e for e in m["files"] if e["path"] == "ccd_cache.tar"]
    if len(entries) != 1:
        raise RuntimeError("E_CCD_MANIFEST")
    entries[0].update(sha256=sha(tar_path), source="Addendum 2 copied frozen runtime cache plus approved missing RCSB CCD definitions")
    write_json(assets / "MANIFEST.json", m)
    runtime = {k: str(getattr(rt, k)) for k in ("code_root", "assets_dir", "blobs_dir", "kite_venv", "prep_venv", "lipdock_root", "cache_root")}
    runtime.update(assets_dir=str(assets), blobs_dir=str(blobs))
    write_json(work / "runtime.json", runtime)
    result = summary(study, "ccd_cache", downloads, original_count=len(original["original_hashes"]),
        original_tar_sha256=original["original_tar_sha256"], new_count=len(cache_file_hashes(cache)),
        cache_hashes=cache_file_hashes(cache), new_tar_sha256=sha(tar_path), runtime_path=str(work / "runtime.json"),
        runtime_sha256=sha(work / "runtime.json"), asset_manifest_sha256=sha(assets / "MANIFEST.json"),
        original_cache_unchanged=True, macrocycles=macrocycles, no_other_network=True)
    verify_ccd_cache(study)
    return result


def verify_ccd_cache(study):
    work = native_stage(study, "runtime_attempt2")
    r = read_json(work / "original_cache_receipt.json")
    if sha(Path(r["original_tar"])) != r["original_tar_sha256"]:
        raise RuntimeError("E_ORIGINAL_CCD_ARCHIVE_CHANGED")
    if cache_file_hashes(r["runtime_cache_directory"]) != r["original_hashes"]:
        raise RuntimeError("E_ORIGINAL_CCD_CACHE_CHANGED")
    report = read_json(Path(study) / "ccd_cache_summary.json")
    if cache_file_hashes(native_stage(study, "ccd_cache_attempt2")) != report["cache_hashes"]:
        raise RuntimeError("E_NEW_CCD_CACHE_CHANGED")
    for path, expected in ((work / "runtime.json", report["runtime_sha256"]),
                            (work / "assets/MANIFEST.json", report["asset_manifest_sha256"]),
                            (work / "blobs/ccd_cache.tar", report["new_tar_sha256"])):
        if sha(path) != expected:
            raise RuntimeError("E_CCD_RUNTIME_CHANGED")


def copy_dock_inputs(prepared, dest):
    prepared, dest = Path(prepared), Path(dest)
    hashes = {p.name: sha(p) for p in bundle_files(prepared)}
    removed = sorted(p.name for p in prepared.iterdir() if p.name not in DOCK_FILES)
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in hashes.items():
        target = dest / name
        if not target.exists():
            shutil.copyfile(prepared / name, target)
        if sha(target) != expected:
            raise RuntimeError("E_DOCK_INPUT_CHANGED")
    if sorted(p.name for p in dest.iterdir()) != sorted(DOCK_FILES):
        raise RuntimeError("E_DOCK_WHITELIST")
    return dict(read_files=list(DOCK_FILES), omitted_files=removed, hashes=hashes)


def null_reference_check(path):
    # Inspect only nullness. Never return a value, rank, feature, score or pose.
    data = read_json(path)
    poses = data.get("poses")
    if data.get("has_reference") is not False or not isinstance(poses, list) or not poses:
        raise RuntimeError("E_DOCK_NULL_UNCONFIRMED")
    if any("rmsd_ref" not in p or p["rmsd_ref"] is not None for p in poses):
        raise RuntimeError("E_DOCK_REFERENCE_LEAK: non-null reference field")
    return dict(all_rmsd_ref_null=True)


def dockcheck(study):
    require_cpu(study)
    verify_protocol(study)
    chosen = [r for r in require_pilot(study) if r["status"] == "OK"][:2]
    work = native_stage(study, "dockcheck")
    records = []
    for r in chosen:
        require_cpu(study)
        ident = r["pdb_id"]
        dest = work / "inputs" / ident
        removal = copy_dock_inputs(r["prepared_folder"], dest)
        out = work / "outputs" / ident
        cmd = [sys.executable, "-m", "kite_judge", "dock", "--prepared", str(dest), "--out", str(out),
               "--runtime", str(runtime_path(study)), "--seed", "20261201", "--threads", "1"]
        receipt = work / (ident + ".receipt.json")
        if receipt.exists():
            record = read_json(receipt)
            if record["command"] != cmd or record["input_removal"] != removal:
                raise RuntimeError("E_DOCKCHECK_RESUME_CHANGED")
            if record["status"] == "OK":
                null_reference_check(out / "dock_result.json")
        else:
            if out.exists():
                raise RuntimeError("E_DOCKCHECK_INTERRUPTED: preserve incomplete output")
            code, wall = offline_process(cmd, work / (ident + ".log"), env=package_env(), cwd=WORKTREE)
            files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()) if out.exists() else []
            null_check = null_reference_check(out / "dock_result.json") if (out / "dock_result.json").is_file() else dict(all_rmsd_ref_null=None)
            record = dict(pdb_id=ident, status="OK" if code == 0 else "E_DOCK", exit_code=code,
                          wall_s=wall, files=files, command=cmd, input_removal=removal, **null_check)
            write_json(receipt, record)
        records.append(record)
        print("dockcheck " + ident + " " + record["status"], flush=True)
    return summary(study, "dockcheck", records, all_rmsd_ref_null=all(r["all_rmsd_ref_null"] is True for r in records),
                   poses_inspected=False, stock_dock_unchanged=True)


def bundle(study):
    require_cpu(study)
    verify_protocol(study)
    pilot_records = require_pilot(study)
    if not (Path(study) / "dockcheck_summary.json").is_file():
        raise RuntimeError("E_STAGE_ORDER: dockcheck required")
    work = native_stage(study, "truba_bundle")
    rows = []
    for record in pilot_records:
        ident = record["pdb_id"]
        dest = work / "cases" / ident
        dest.mkdir(parents=True, exist_ok=True)
        if record["status"] == "OK":
            removal = copy_dock_inputs(record["prepared_folder"], dest)
            rows.append(dict(pdb_id=ident, status="OK", **removal))
        else:
            rows.append(dict(pdb_id=ident, status="E_PREP_FAILED", preparation_status=record["preparation_status"],
                             exit_code=record["exit_code"]))
    write_json(work / "case_status.json", rows)
    (work / "tasks.tsv").write_text("".join(f"{r['pdb_id']}\t{seed}\n" for r in rows for seed in SEEDS))
    for partition, name in (("barbun", "run_kite_dock.slurm"), ("debug", "run_kite_dock_debug.slurm")):
        path = work / name
        path.write_text(slurm_template(partition))
        subprocess.run(["bash", "-n", str(path)], check=True)
    (work / "README.txt").write_text(
        "Local bundle only. No transfer or submission performed.\n"
        "Set KITE_IMAGE to a preverified kite-judge 2.0.0 Apptainer image.\n"
        "barbun array 0..3 covers 150 case-seed tasks, 40 one-thread slots per node.\n"
        "The last batch has 30 tasks and 10 idle slots. debug array 0 tests the first 40 tasks.\n"
        "All 50 pilot cases remain in tasks.tsv; unprepared cases emit E_PREP_FAILED.\n"
        "Only receptor.pdbqt, query.sdf, query.pdbqt, prep.json and box.json are copied.\n"
        "Input removal decisions and preparation failures are in case_status.json.\n"
        "No crystal reference, pose analysis, GNINA or Boltz template is included.\n")
    files = {str(p.relative_to(work)): sha(p) for p in sorted(work.rglob("*")) if p.is_file() and p.name != "MANIFEST_SHA256.json"}
    write_json(work / "MANIFEST_SHA256.json", dict(algorithm="SHA256", files=files,
                tagged_head=read_json(Path(study) / "protocol_freeze.json")["tagged_head"], image_version="2.0.0"))
    return summary(study, "bundle", rows, task_count=150, seeds=list(SEEDS), slots_per_node=40,
                   bundle_path=str(Path(study) / "truba_bundle"),
                   manifest_sha256=sha(work / "MANIFEST_SHA256.json"), submitted=False)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "_offline_exec":
        deny_network()
        os.execv(args[1], args[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("freeze", "extract", "graphcheck", "sensitivity", "boltz_stats", "ccd_cache", "pilot", "dockcheck", "bundle"))
    ap.add_argument("--study", type=Path, required=True)
    ns = ap.parse_args(argv)
    study = ns.study.resolve()
    if study.parent != ROOT / "artifacts" or not study.name.endswith("_bench_f1"):
        ap.error("Study must be the single new artifacts/<UTC>_bench_f1 folder")
    study.mkdir(exist_ok=True)
    try:
        result = globals()[ns.command](study)
        return 6 if isinstance(result, dict) and result.get("gate_failed") else 5 if isinstance(result, dict) and result.get("decision_required") else 0
    except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
        write_json(study / (ns.command + "_stop.json"), dict(utc=utc(), command=ns.command,
                   error_type=type(error).__name__, reason=str(error), exit_code=4))
        print(str(error), file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
