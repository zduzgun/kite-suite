"""Frozen DESIGN_F data selection, without docking or pose evaluation.

PLINDER molecular rules are ported from ligand_utils.py at the authorized
commit. Raw source files and versioned receipts stay in the study directory.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import gemmi
import numpy as np
from rdkit import Chem, DataStructs
import kite_judge_data as J

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/bench_f"
STAGES = ("search", "meta", "filter", "download", "geom", "cluster", "strata", "finalize")
ALLOWED_HOSTS = {"search.rcsb.org", "data.rcsb.org", "files.rcsb.org"}
BADLIST_SHA = "37827e3adc8ac2fd5378ba5282a2898f660a7fc314e117448edfa45306e19b12"
MISSING_REFERENCE_FP_IDS = frozenset({"1lvk", "2pll", "3vjs", "3vjt", "4hrd"})
THRESHOLDS = dict(release_from="2023-06-01", release_to="2026-09-30", method="X-RAY DIFFRACTION",
                  resolution_max=2.5, r_free_max=0.30, rscc_min=0.90, completeness=1.0,
                  formula_weight_min=200, formula_weight_max=800, heavy_max=85,
                  elements=["C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I"],
                  distance=4.0, sequence_identity=0.30, coverage=0.50, cov_mode=0,
                  cluster_cap=3, ligand_tanimoto=0.70, fingerprint_radius=2, fingerprint_bits=2048,
                  total_min=1000, new_target_min=200,
                  plinder_min_c=2, plinder_min_heavy=5, plinder_max_charge=6, plinder_max_linker=12)
SORT_KEYS = dict(search="PDB id ascending", meta="search ids in batches of 100",
                 ligand="contacts descending, RSCC descending, RSR ascending (missing last), instance id ascending, assembly copy id ascending",
                 pocket_chain="protein contact count descending, label asym id ascending",
                 cluster="resolution ascending, PDB id ascending; greedy diverse ligands, cap 3",
                 output="PDB id ascending")
META_QUERY = """query($ids:[String!]!){ entries(entry_ids:$ids){ rcsb_id
 exptl{method} rcsb_accession_info{initial_release_date}
 rcsb_entry_info{resolution_combined} refine{ls_R_factor_R_free}
 rcsb_binding_affinity{comp_id type value unit provenance_code}
 polymer_entities{rcsb_id entity_poly{pdbx_seq_one_letter_code_can rcsb_entity_polymer_type}}
 nonpolymer_entities{rcsb_nonpolymer_entity_container_identifiers{nonpolymer_comp_id}
 nonpolymer_comp{chem_comp{id type formula_weight formula} rcsb_chem_comp_descriptor{SMILES SMILES_stereo InChIKey}}
 nonpolymer_entity_instances{rcsb_id
 rcsb_nonpolymer_instance_validation_score{RSCC RSR completeness alt_id intermolecular_clashes is_subject_of_investigation ranking_model_fit is_best_instance type}
 rcsb_nonpolymer_struct_conn{connect_type connect_partner{label_comp_id}}}}}}"""


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


class RcsbRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).hostname not in ALLOWED_HOSTS:
            raise RuntimeError("Redirect outside authorized RCSB hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request(url, payload=None):
    if urlparse(url).hostname not in ALLOWED_HOSTS:
        raise RuntimeError("Unauthorized network host")
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"User-Agent": "KITE-bench-F", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with build_opener(RcsbRedirects()).open(req, timeout=90) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
        except (URLError, TimeoutError):
            if attempt == 5:
                raise
        time.sleep(min(2 ** attempt, 32))


def api_json(study, name, url, payload=None, missing_ok=False):
    cache = study / "api" / f"{name}.json.gz"
    receipt = cache.with_suffix(".receipt.json")
    if cache.exists():
        if not receipt.exists() or read_json(receipt)["sha256"] != sha(cache):
            raise RuntimeError(f"Unverified API cache: {cache}")
        with gzip.open(cache, "rt") as handle:
            return json.load(handle)
    try:
        raw = request(url, payload)
        result = json.loads(raw or b"{}")
    except HTTPError as error:
        if error.code != 404 or not missing_ok:
            raise
        result = {"http_status": 404}
        raw = json.dumps(result).encode()
    if result.get("errors"):
        raise RuntimeError(f"GraphQL errors: {result['errors']}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_name(cache.name + ".part")
    temp.write_bytes(gzip.compress(raw, mtime=0))
    temp.replace(cache)
    write_json(receipt, dict(url=url, query=payload, utc=utc(), size=cache.stat().st_size,
                            sha256=sha(cache), response_sha256=hashlib.sha256(raw).hexdigest()))
    return result


def search_query(start=0):
    def terminal(attribute, operator, value):
        return dict(type="terminal", service="text", parameters=dict(attribute=attribute, operator=operator, value=value))
    nodes = [terminal("exptl.method", "exact_match", THRESHOLDS["method"]),
             terminal("rcsb_accession_info.initial_release_date", "range",
                      {"from": THRESHOLDS["release_from"], "to": THRESHOLDS["release_to"],
                       "include_lower": True, "include_upper": True})]
    nodes += [terminal("rcsb_entry_info.resolution_combined", "less_or_equal", 2.5),
              terminal("rcsb_entry_info.nonpolymer_entity_count", "greater_or_equal", 1),
              terminal("rcsb_entry_info.polymer_entity_count_protein", "greater_or_equal", 1),
              terminal("refine.ls_R_factor_R_free", "less_or_equal", 0.30)]
    return dict(query=dict(type="group", logical_operator="and", nodes=nodes), return_type="entry",
                request_options=dict(paginate=dict(start=start, rows=10000)))


def result(study, stage, n_in, rows, rejected=None, **details):
    if stage not in ("search", "finalize"):
        write_rows(study / f"{stage}.jsonl", rows)
    summary = dict(stage=stage, utc=utc(), in_count=n_in, out_count=len(rows),
                   rejected_by_reason=dict(sorted((rejected or {}).items())), **details)
    if stage not in ("search", "finalize"):
        summary["output_sha256"] = sha(study / f"{stage}.jsonl")
    write_json(study / f"summary_{stage}.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def canonical(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else None


def lig_has_dummies(code):
    # PLINDER ligand_utils.lig_has_dummies, including composite CCD codes.
    return bool(set(code.split("-")) & {"UNX", "ASX", "GLX", "UNL", "UNK", "UPL", "DN", "N"})


def is_single_atom_or_ion(mol):
    # PLINDER ligand_utils.is_single_atom_or_ion, exact SMARTS and heavy count.
    skip = Chem.MolFromSmarts("[#6,#1,#0,#7,#8,#15,#16,#34,#52]")
    return mol.GetNumHeavyAtoms() == 1 and len(mol.GetSubstructMatches(skip)) == 0


def longest_linker(mol, max_count=13):
    # PLINDER ligand_utils.get_len_of_longest_linear_hydrocarbon_linker.
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.rdmolops.SanitizeFlags.SANITIZE_SYMMRINGS)
        for count in range(max_count):
            pattern = Chem.MolFromSmarts("~".join(["[#6D2R0]"] * (count + 1)))
            if not mol.HasSubstructMatch(pattern):
                return count
        return max_count
    except Exception:
        return None


def is_excluded_mol(smiles):
    # PLINDER ligand_utils.is_excluded_mol, exact defaults, sanitize=False.
    mol = Chem.MolFromSmiles(smiles or "", sanitize=False)
    if mol is None:
        return True
    if mol.GetNumHeavyAtoms() < 5 or len(mol.GetSubstructMatches(Chem.MolFromSmarts("[#6]"))) < 2:
        return True
    if abs(Chem.rdmolops.GetFormalCharge(mol)) > 6:
        return True
    length = longest_linker(mol)
    return length is None or length > 12


def proper_reason(code, smiles, codes, reference_smiles):
    # PLINDER Ligand.identify_artifacts_cofactors_and_other: ion precedes artifact.
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is not None and is_single_atom_or_ion(mol):
        return "ion"
    if code in codes:
        return "artifact_code"
    if canonical(smiles) in reference_smiles:
        return "artifact_smiles"
    if lig_has_dummies(code):
        return "dummy_code"
    if is_excluded_mol(smiles):
        return "excluded_mol"
    return None


def formula_counts(formula):
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula or "")
    residual = re.sub(r"([A-Z][a-z]?)(\d*)", "", formula or "").strip()
    if not tokens or (residual and not re.fullmatch(r"[+-]\d*|\d+[+-]", residual)):
        raise ValueError("Unparseable formula")
    counts = Counter()
    for element, count in tokens:
        counts[element] += int(count or 1)
    return counts


def structure_reason(entry):
    if THRESHOLDS["method"] not in [r.get("method") for r in entry.get("exptl") or []]:
        return "method"
    date = (entry.get("rcsb_accession_info") or {}).get("initial_release_date", "")[:10]
    if not THRESHOLDS["release_from"] <= date <= THRESHOLDS["release_to"]:
        return "release_date"
    resolutions = (entry.get("rcsb_entry_info") or {}).get("resolution_combined") or []
    if not resolutions or min(resolutions) > 2.5:
        return "resolution"
    rf = [r.get("ls_R_factor_R_free") for r in entry.get("refine") or [] if r.get("ls_R_factor_R_free") is not None]
    if not rf or min(rf) > 0.30:
        return "r_free"
    return None


def instance_reason(component, instance, codes, refs, nonpoly_codes):
    descriptor = component.get("rcsb_chem_comp_descriptor") or {}
    chem = component.get("chem_comp") or {}
    code = chem.get("id", "")
    reason = proper_reason(code, descriptor.get("SMILES"), codes, refs)
    if reason:
        return reason
    weight = chem.get("formula_weight")
    if weight is None or not 200 <= weight <= 800:
        return "formula_weight"
    try:
        counts = formula_counts(chem.get("formula"))
    except ValueError:
        return "formula_unparseable"
    if set(counts) - set(THRESHOLDS["elements"]):
        return "elements"
    if sum(n for element, n in counts.items() if element != "H") > 85:
        return "heavy_atoms"
    if canonical(descriptor.get("SMILES_stereo")) is None:
        return "stereo_smiles"
    scores = instance.get("rcsb_nonpolymer_instance_validation_score") or []
    if not scores:
        return "validation_missing"
    # Accept an instance only if every available alt-location validation row passes.
    for score in scores:
        if score.get("alt_id") is not None:
            return "alternate_location"
        if score.get("completeness") != 1.0:
            return "incomplete"
        if score.get("RSCC") is None or score["RSCC"] < 0.90:
            return "rscc"
    for connection in instance.get("rcsb_nonpolymer_struct_conn") or []:
        if "covale" in (connection.get("connect_type") or "").lower():
            partners = connection.get("connect_partner") or []
            if isinstance(partners, dict):
                partners = [partners]
            if any(p.get("label_comp_id") not in nonpoly_codes | {"HOH", "DOD"} for p in partners):
                return "covalent_polymer"
    return None


def stage_search(study):
    ids, total = [], None
    write_json(study / "search_query.json", search_query())
    while total is None or len(ids) < total:
        query = search_query(len(ids))
        obj = api_json(study, f"search_{len(ids):06d}", "https://search.rcsb.org/rcsbsearch/v2/query", query)
        if total is None:
            total = obj.get("total_count", 0)
        if obj.get("total_count", 0) != total:
            raise RuntimeError("RCSB search total changed between pages")
        page = [r["identifier"].upper() for r in obj.get("result_set", [])]
        if not page and len(ids) < total:
            raise RuntimeError("Premature empty search page")
        ids.extend(page)
    if len(ids) != len(set(ids)) or len(ids) != total:
        raise RuntimeError("Duplicate or missing search ids")
    ids.sort()
    (study / "search_ids.txt").write_text("".join(f"{i}\n" for i in ids))
    result(study, "search", total, ids, total_count=total, ids_sha256=sha(study / "search_ids.txt"))


def stage_meta(study):
    ids = (study / "search_ids.txt").read_text().split()
    entries = []
    for start in range(0, len(ids), 100):
        batch = ids[start:start + 100]
        obj = api_json(study, f"meta_{start:06d}", "https://data.rcsb.org/graphql",
                       dict(query=META_QUERY, variables=dict(ids=batch)))
        found = obj["data"]["entries"]
        if not found or any(e is None for e in found) or {e["rcsb_id"] for e in found} != set(batch):
            raise RuntimeError("Incomplete RCSB metadata batch")
        entries.extend(found)
        if start % 1000 == 0:
            print(f"meta {len(entries)}/{len(ids)}", flush=True)
    entries.sort(key=lambda e: e["rcsb_id"])
    result(study, "meta", len(ids), entries)


def artifact_references(study):
    source = study / "sources_v2/artifacts_badlist.csv"
    if sha(source) != BADLIST_SHA:
        raise RuntimeError("Artifact source integrity mismatch")
    codes = {s.strip() for s in source.read_text().splitlines() if s.strip() and not s.startswith("#")}
    refs, missing = set(), []
    def fetch(code):
        obj = api_json(study, f"ccd_{code}", f"https://data.rcsb.org/rest/v1/core/chemcomp/{code}", missing_ok=True)
        return code, obj
    with ThreadPoolExecutor(max_workers=4) as pool:
        for code, obj in pool.map(fetch, sorted(codes)):
            smi = canonical((obj.get("rcsb_chem_comp_descriptor") or {}).get("SMILES"))
            if smi:
                refs.add(smi)
            else:
                missing.append(code)
    write_json(study / "artifact_references.json", dict(codes=sorted(codes), canonical_smiles=sorted(refs),
                                                       unresolved_codes=sorted(missing)))
    return codes, refs


def stage_filter(study):
    entries = read_rows(study / "meta.jsonl")
    codes, refs = artifact_references(study)
    rows, reasons, entry_reasons = [], Counter(), Counter()
    n_instances = 0
    for entry in entries:
        bad = structure_reason(entry)
        if bad:
            entry_reasons[bad] += 1
            continue
        nonpoly = entry.get("nonpolymer_entities") or []
        comp_ids = {(entity.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("nonpolymer_comp_id") for entity in nonpoly}
        candidates = []
        for entity in nonpoly:
            component = entity.get("nonpolymer_comp") or {}
            for instance in entity.get("nonpolymer_entity_instances") or []:
                n_instances += 1
                bad = instance_reason(component, instance, codes, refs, comp_ids)
                if bad:
                    reasons[bad] += 1
                    continue
                chem = component["chem_comp"]
                desc = component["rcsb_chem_comp_descriptor"]
                score = sorted(instance["rcsb_nonpolymer_instance_validation_score"],
                               key=lambda r: (r.get("type") or "", -(r.get("RSCC") or 0)))[0]
                candidates.append(dict(pdb_id=entry["rcsb_id"], instance_id=instance["rcsb_id"],
                                       asym_id=instance["rcsb_id"].split(".", 1)[1], component_id=chem["id"],
                                       SMILES=desc["SMILES"], SMILES_stereo=desc["SMILES_stereo"],
                                       InChIKey=desc.get("InChIKey"), formula=chem["formula"], formula_weight=chem["formula_weight"],
                                       RSCC=score["RSCC"], RSR=score.get("RSR"), validation=score,
                                       binding_affinity=[r for r in entry.get("rcsb_binding_affinity") or [] if r.get("comp_id") == chem["id"]]))
        if candidates:
            rf = [r["ls_R_factor_R_free"] for r in entry["refine"] if r.get("ls_R_factor_R_free") is not None]
            rows.append(dict(pdb_id=entry["rcsb_id"], candidates=sorted(candidates, key=lambda r: r["instance_id"]),
                             resolution=min(entry["rcsb_entry_info"]["resolution_combined"]), R_free=min(rf),
                             release_date=entry["rcsb_accession_info"]["initial_release_date"][:10],
                             components=nonpoly))
        else:
            entry_reasons["no_passing_instance"] += 1
    result(study, "filter", len(entries), rows, entry_reasons, instances_in=n_instances,
           instances_out=sum(len(r["candidates"]) for r in rows), instance_rejections=dict(reasons))


def download_one(study, ident, kind):
    filename = f"{ident}-assembly1.cif.gz" if kind == "assembly1" else f"{ident}.cif.gz"
    dest = DATA / "raw" / filename
    receipt = study / "downloads" / f"{filename}.json"
    if receipt.exists():
        record = read_json(receipt)
        if record.get("status") == "not_available":
            return record
        if not dest.exists() or sha(dest) != record["sha256"]:
            raise RuntimeError(f"Downloaded file changed: {dest}")
        return record
    if dest.exists():
        raise RuntimeError(f"Unreceipted data file: {dest}")
    url = f"https://files.rcsb.org/download/{filename}"
    try:
        raw = request(url)
        gzip.decompress(raw)  # Validate transport before accepting the frozen file.
    except HTTPError as error:
        if error.code != 404:
            raise
        record = dict(pdb_id=ident, kind=kind, url=url, utc=utc(), status="not_available", http_status=404)
        write_json(receipt, record)
        return record
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + ".part")
    temp.write_bytes(raw)
    temp.replace(dest)
    record = dict(pdb_id=ident, kind=kind, url=url, utc=utc(), status="downloaded", file=str(dest.relative_to(ROOT)),
                  size=len(raw), sha256=sha(dest))
    write_json(receipt, record)
    return record


def stage_download(study):
    rows = read_rows(study / "filter.jsonl")
    jobs = [(row["pdb_id"], kind) for row in rows for kind in ("assembly1", "asymmetric_unit")]
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_one, study, ident, kind): (ident, kind) for ident, kind in jobs}
        for future in as_completed(futures):
            records.append(future.result())
            if len(records) % 100 == 0:
                print(f"download {len(records)}/{len(jobs)}", flush=True)
    records.sort(key=lambda r: (r["pdb_id"], r["kind"]))
    write_rows(DATA / "files.jsonl", records)
    by = defaultdict(dict)
    for record in records:
        by[record["pdb_id"]][record["kind"]] = record
    passed, reasons = [], Counter()
    for row in rows:
        files = by[row["pdb_id"]]
        if any(r["status"] != "downloaded" for r in files.values()):
            reasons["structure_file_not_available"] += 1
        else:
            passed.append(dict(row, files=files))
    result(study, "download", len(rows), passed, reasons, files_downloaded=sum(r["status"] == "downloaded" for r in records),
           files_manifest_sha256=sha(DATA / "files.jsonl"))


def cif_text(value):
    return "" if value in (".", "?") else gemmi.cif.as_string(value)


def cif_rows(block, category, fields):
    table = block.find([f"_{category}.{field}" for field in fields])
    return [{field: cif_text(value) for field, value in zip(fields, row)} for row in table]


def parse_assembly(text):
    block = gemmi.cif.read_string(text).sole_block()
    entity_types = {r["id"]: r["type"] for r in cif_rows(block, "entity", ["id", "type"])}
    poly = {r["entity_id"]: r for r in cif_rows(block, "entity_poly", ["entity_id", "type", "pdbx_seq_one_letter_code_can"])}
    asym = {r["id"]: r["entity_id"] for r in cif_rows(block, "struct_asym", ["id", "entity_id"])}
    fields = ["group_PDB", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
              "label_entity_id", "label_seq_id", "auth_seq_id", "auth_asym_id", "Cartn_x", "Cartn_y", "Cartn_z",
              "pdbx_PDB_model_num"]
    atoms = cif_rows(block, "atom_site", fields)
    if not atoms:
        raise RuntimeError("Missing mmCIF atom_site fields")
    molecules, proteins = {}, defaultdict(list)
    for atom in atoms:
        if atom["pdbx_PDB_model_num"] not in ("", "1") or gemmi.Element(atom["type_symbol"]).atomic_number <= 1:
            continue
        chain, comp, entity = atom["label_asym_id"], atom["label_comp_id"], atom["label_entity_id"]
        entity = entity or asym.get(chain, "")
        coord = tuple(float(atom[f"Cartn_{axis}"]) for axis in "xyz")
        if not all(math.isfinite(x) for x in coord):
            raise RuntimeError("Nonfinite mmCIF coordinates")
        if entity in poly and poly[entity]["type"].startswith("polypeptide"):
            proteins[chain].append(coord)
            continue
        if entity in poly:
            continue
        if entity_types.get(entity) == "water" or gemmi.find_tabulated_residue(comp).is_water():
            continue
        key = (chain, comp, atom["auth_seq_id"], atom["auth_asym_id"])
        if key not in molecules:
            molecules[key] = dict(chain=chain, auth_chain=atom["auth_asym_id"], component_id=comp,
                                  entity_id=entity, residue_id=atom["auth_seq_id"], atoms=[], elements=[], alt_ids=[], atom_ids=[])
        mol = molecules[key]
        mol["atoms"].append(coord)
        mol["elements"].append(atom["type_symbol"])
        mol["alt_ids"].append(atom["label_alt_id"])
        mol["atom_ids"].append(atom["label_atom_id"])
    sequences = {}
    for chain in proteins:
        entity = next((a["label_entity_id"] for a in atoms if a["label_asym_id"] == chain), asym.get(chain))
        if entity in poly:
            sequences[chain] = re.sub(r"\s+", "", poly[entity]["pdbx_seq_one_letter_code_can"])
    connections = cif_rows(block, "struct_conn", ["conn_type_id", "ptnr1_label_asym_id", "ptnr2_label_asym_id"])
    polymer_asym = {a["label_asym_id"] for a in atoms if a["label_entity_id"] in poly}
    return dict(molecules=molecules, proteins=dict(proteins), sequences=sequences,
                connections=connections, polymer_asym=polymer_asym)


def nearby_count(target, ligand, distance=4.0):
    target, ligand = np.asarray(target, dtype=float), np.asarray(ligand, dtype=float)
    if target.size == 0 or ligand.size == 0:
        return 0
    near = np.zeros(len(target), dtype=bool)
    for start in range(0, len(target), 1024):
        dist2 = np.sum((target[start:start + 1024, None, :] - ligand[None, :, :]) ** 2, axis=2)
        near[start:start + 1024] = np.any(dist2 <= distance ** 2, axis=1)
    return int(near.sum())


def molecule_ion(molecule, components):
    component = components.get(molecule["component_id"], {})
    smi = (component.get("rcsb_chem_comp_descriptor") or {}).get("SMILES")
    mol = Chem.MolFromSmiles(smi) if smi else None
    if mol is None and len(molecule["atoms"]) == 1:
        # A single observed atom has the exact graph needed by the PLINDER ion rule.
        editable = Chem.RWMol()
        editable.AddAtom(Chem.Atom(gemmi.Element(molecule["elements"][0]).atomic_number))
        mol = editable.GetMol()
    return mol is not None and is_single_atom_or_ion(mol)


def base_asym(chain, known):
    if chain in known:
        return chain
    # RCSB assembly exports suffix symmetry copies with a numeric operation id.
    base = re.sub(r"[-_]\d+$", "", chain)
    return base if base in known else chain


def ligand_choice(rows):
    return min(rows, key=lambda r: (-r["contacts"], -r["RSCC"],
                                    r["RSR"] if r["RSR"] is not None else float("inf"),
                                    r["instance_id"], r.get("assembly_copy_id", "")))


def geometry_entry(row, assembly, asymmetric):
    comps = {e["nonpolymer_comp"]["chem_comp"]["id"]: e["nonpolymer_comp"] for e in row["components"] if e.get("nonpolymer_comp")}
    known = {c["asym_id"] for c in row["candidates"]} | set(asymmetric["proteins"])
    known |= {m["chain"] for m in asymmetric["molecules"].values()}
    reasons, passed = Counter(), []
    for candidate in row["candidates"]:
        hits = [(key, mol) for key, mol in assembly["molecules"].items()
                if base_asym(mol["chain"], known) == candidate["asym_id"] and mol["component_id"] == candidate["component_id"]]
        if not hits:
            reasons["not_in_assembly1"] += 1
            continue
        for key, molecule in sorted(hits):
            bad = None
            if any(molecule["alt_ids"]):
                bad = "alternate_location_coordinates"
            expected_heavy = sum(n for element, n in formula_counts(candidate["formula"]).items() if element != "H")
            if len(set(molecule["atom_ids"])) != expected_heavy:
                bad = bad or "incomplete_coordinates"
            for conn in asymmetric["connections"]:
                if "covale" in conn["conn_type_id"].lower():
                    a, b = conn["ptnr1_label_asym_id"], conn["ptnr2_label_asym_id"]
                    if ((a == candidate["asym_id"] and b in asymmetric["polymer_asym"]) or
                            (b == candidate["asym_id"] and a in asymmetric["polymer_asym"])):
                        bad = bad or "covalent_polymer_coordinates"
            ions, ion_codes = 0, Counter()
            for other_key, other in assembly["molecules"].items():
                if other_key == key:
                    continue
                if molecule_ion(other, comps):
                    if nearby_count(other["atoms"], molecule["atoms"]):
                        ions += 1
                        ion_codes[other["component_id"]] += 1
                elif nearby_count(other["atoms"], molecule["atoms"]):
                    bad = bad or "other_nonpolymer_clash"
            contacts = {chain: nearby_count(atoms, molecule["atoms"]) for chain, atoms in assembly["proteins"].items()}
            total = sum(contacts.values())
            if total == 0:
                bad = bad or "no_protein_contacts"
            if bad:
                reasons[bad] += 1
                continue
            chain = min(contacts, key=lambda c: (-contacts[c], c))
            seq = assembly["sequences"].get(chain) or asymmetric["sequences"].get(base_asym(chain, known))
            if not seq:
                raise RuntimeError(f"Missing pocket chain sequence: {row['pdb_id']} {chain}")
            passed.append(dict(candidate, resolution=row["resolution"], R_free=row["R_free"],
                               release_date=row["release_date"], contacts=total, pocket_chain_id=chain,
                               pocket_chain_sequence=seq, pocket_chain_contacts=contacts[chain],
                               assembly_copy_id=":".join(key), nearby_ion_count=ions, nearby_ion_codes=dict(ion_codes),
                               files=row["files"]))
    return (ligand_choice(passed) if passed else None), reasons


def stage_geom(study):
    entries = read_rows(study / "download.jsonl")
    rows, rejection, instance_rejection = [], Counter(), Counter()
    for idx, entry in enumerate(entries):
        ident = entry["pdb_id"]
        cache = study / "geometry" / f"{ident}.json"
        if cache.exists():
            obj = read_json(cache)
        else:
            structures = {}
            for kind, file in entry["files"].items():
                path = ROOT / file["file"]
                if sha(path) != file["sha256"]:
                    raise RuntimeError(f"Structure integrity mismatch: {ident}")
                with gzip.open(path, "rt") as handle:
                    structures[kind] = parse_assembly(handle.read())
            chosen, bad = geometry_entry(entry, structures["assembly1"], structures["asymmetric_unit"])
            obj = dict(row=chosen, instance_rejections=dict(bad))
            write_json(cache, obj)
        instance_rejection.update(obj["instance_rejections"])
        if obj["row"]:
            rows.append(obj["row"])
        else:
            rejection["no_geometry_passing_instance"] += 1
        if idx % 100 == 0:
            print(f"geom {idx + 1}/{len(entries)}", flush=True)
    result(study, "geom", len(entries), rows, rejection, instance_rejections=dict(instance_rejection))


def cluster_select(rows, cluster_map):
    groups = defaultdict(list)
    for row in rows:
        groups[cluster_map[row["pdb_id"]]].append(row)
    gen = J.fp_generator()
    selected, reasons = [], Counter()
    for group in sorted(groups):
        fps = []
        for row in sorted(groups[group], key=lambda r: (r["resolution"], r["pdb_id"])):
            if len(fps) >= 3:
                reasons["cluster_cap"] += 1
                continue
            fp = J.fingerprint(gen, Chem.MolFromSmiles(row["SMILES_stereo"]))
            if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) >= 0.70:
                reasons["cluster_ligand_similarity"] += 1
                continue
            selected.append(dict(row, cluster_id=group))
            fps.append(fp)
    return sorted(selected, key=lambda r: r["pdb_id"]), reasons


def work_dir(study):
    path = Path.home() / "kite_wsl/work" / study.name
    path.mkdir(parents=True, exist_ok=True)
    return path


def stage_cluster(study):
    rows = read_rows(study / "geom.jsonl")
    if not rows:
        result(study, "cluster", 0, [], n_clusters=0)
        return
    work = work_dir(study) / "cluster"
    work.mkdir(exist_ok=True)
    fasta = work / "pockets.fasta"
    J.write_fasta([(r["pdb_id"], r["pocket_chain_sequence"]) for r in rows], fasta)
    cluster_file = study / "cluster_map.json"
    if cluster_file.exists():
        mapping = read_json(cluster_file)
    else:
        mapping = J.mmseqs_cluster(fasta, work, min_id=0.30, cov=0.5, threads=4)
        if set(mapping) != {r["pdb_id"] for r in rows}:
            raise RuntimeError("Incomplete cluster mapping")
        write_json(cluster_file, mapping)
    chosen, reasons = cluster_select(rows, mapping)
    result(study, "cluster", len(rows), chosen, reasons, n_clusters=len(set(mapping.values())),
           map_sha256=sha(cluster_file), fasta_sha256=sha(fasta))


def classify_stratum(identity, tanimoto):
    if identity < 0.30:
        return "new_target"
    return "known_target_new_ligand" if tanimoto < 0.70 else "similar"


def permitted_missing_fingerprint(failure):
    # User clarification 2026-10-10: preserve the judge reader's None result.
    return (failure["reference"] == "pdbbind" and failure["id"] in MISSING_REFERENCE_FP_IDS
            and failure["reason"] == "unreadable_ligand")


def alignment_identities(output):
    identities, missing_matches = {}, defaultdict(dict)
    for line in Path(output).read_text().splitlines():
        if not line.strip():
            continue
        qid, target_id, value = line.split("\t")
        identity = float(value)
        identities[qid] = max(identities.get(qid, 0.0), identity)
        parts = target_id.split("_", 2)
        if (len(parts) == 3 and parts[0] == "pdbbind" and parts[1] in MISSING_REFERENCE_FP_IDS
                and identity >= THRESHOLDS["sequence_identity"]):
            matches = missing_matches[qid]
            matches[parts[1]] = max(matches.get(parts[1], 0.0), identity)
    return identities, dict(missing_matches)


def reference_data(study):
    work = work_dir(study) / "references"
    work.mkdir(exist_ok=True)
    pb_ids, pb = J.pb_sources(work)
    bind_ids = J.pdbbind_ids()
    if len(pb_ids) != 428 or len(bind_ids) != 19037:
        raise RuntimeError(f"Reference set counts differ: PB={len(pb_ids)} PDBbind={len(bind_ids)}")
    gen = J.fp_generator()
    fps, sequences, failures, input_hash = [], [], [], hashlib.sha256()
    for idx, ident in enumerate(bind_ids):
        directory = J.pdbbind_dir(ident)
        protein, ligand = directory / f"{ident}_protein.pdb", directory / f"{ident}_ligand.sdf"
        input_hash.update(f"{ident}\t{sha(protein)}\t{sha(ligand)}\n".encode())
        sequences.extend((f"pdbbind_{ident}_{chain}", seq) for chain, seq in J.chain_sequences(protein))
        mol = J.read_ligand(ligand)
        if mol is None:
            failures.append(dict(reference="pdbbind", id=ident, reason="unreadable_ligand"))
        else:
            try:
                fps.append(J.fingerprint(gen, mol))
            except Exception as error:
                failures.append(dict(reference="pdbbind", id=ident, reason=str(error)))
        if idx % 2000 == 0:
            print(f"references pdbbind {idx + 1}/19037", flush=True)
    for ident in pb_ids:
        protein, ligand = pb / f"{ident}_protein.pdb", pb / f"{ident}_ligand.sdf"
        input_hash.update(f"{ident}\t{sha(protein)}\t{sha(ligand)}\n".encode())
        sequences.extend((f"pb_{ident}_{chain}", seq) for chain, seq in J.chain_sequences(protein))
        mol = J.read_ligand(ligand)
        if mol is None:
            failures.append(dict(reference="posebusters", id=ident, reason="unreadable_ligand"))
        else:
            try:
                fps.append(J.fingerprint(gen, mol))
            except Exception as error:
                failures.append(dict(reference="posebusters", id=ident, reason=str(error)))
    unexpected = [f for f in failures if not permitted_missing_fingerprint(f)]
    write_json(study / "reference_receipt.json", dict(pb_count=len(pb_ids), pdbbind_count=len(bind_ids),
               chains=len(sequences), fingerprints=len(fps), failed_ligands=failures,
               missing_fingerprints=[f for f in failures if permitted_missing_fingerprint(f)],
               unexpected_failures=unexpected, all_reference_ids_and_sequences_retained=True,
               reference_inputs_sha256=input_hash.hexdigest(), pb_zip_sha256=sha(J.PB_ZIP), pb_ids_sha256=sha(J.PB_IDS)))
    if unexpected:
        raise RuntimeError(f"Unexpected unusable reference ligands: {len(unexpected)}; see reference_receipt.json")
    target = work / "references.fasta"
    J.write_fasta(sorted(sequences), target)
    return {i.upper() for i in bind_ids} | {i.split("_")[0].upper() for i in pb_ids}, fps, target, len(sequences)


def stage_strata(study):
    rows = read_rows(study / "cluster.jsonl")
    ref_ids, ref_fps, target, n_chains = reference_data(study)
    kept = [r for r in rows if r["pdb_id"] not in ref_ids]
    reasons = Counter(reference_pdb_id=len(rows) - len(kept))
    work = work_dir(study) / "strata"
    work.mkdir(exist_ok=True)
    query = work / "query.fasta"
    J.write_fasta([(r["pdb_id"], r["pocket_chain_sequence"]) for r in kept], query)
    identities, missing_matches = {}, {}
    if kept:
        output = work / "identity.tsv"
        if not output.exists():
            cmd = ["easy-search", query, target, output, work / "tmp", "--min-seq-id", "0.0", "-c", "0.5",
                   "--cov-mode", "0", "--max-seqs", str(n_chains), "--format-output", "query,target,fident", "--threads", "4"]
            # Same easy-search and bidirectional coverage as J.mmseqs_search;
            # retain identities, including subthreshold hits, for reporting.
            p = J._mmseqs(cmd, work)
            (study / "mmseqs_search.log").write_text(p.stdout + p.stderr)
            write_json(study / "mmseqs_search_command.json", [str(J.MMSEQS)] + [str(c) for c in cmd])
        identities, missing_matches = alignment_identities(output)
        write_json(study / "sequence_identity.json", dict(identities))
    gen = J.fp_generator()
    out = []
    for row in kept:
        no_alignment = row["pdb_id"] not in identities
        identity = identities.get(row["pdb_id"], 0.0)
        fp = J.fingerprint(gen, Chem.MolFromSmiles(row["SMILES_stereo"]))
        tanimoto = J.tanimoto_max(fp, ref_fps)
        out.append(dict(row, max_identity=identity, max_Tanimoto=tanimoto,
                        stratum=classify_stratum(identity, tanimoto),
                        identity_no_alignment=no_alignment,
                        missing_reference_fp_matches=missing_matches.get(row["pdb_id"], {})))
    result(study, "strata", len(rows), out, reasons, strata=dict(Counter(r["stratum"] for r in out)),
           missing_reference_fp_sequence_match_count=sum(bool(r["missing_reference_fp_matches"]) for r in out),
           reference_receipt_sha256=sha(study / "reference_receipt.json"))


def stage_finalize(study):
    rows = sorted(read_rows(study / "strata.jsonl"), key=lambda r: r["pdb_id"])
    if len({r["pdb_id"] for r in rows}) != len(rows):
        raise RuntimeError("Repeated selected PDB id")
    DATA.mkdir(parents=True, exist_ok=True)
    write_rows(DATA / "selected.jsonl", rows)
    (DATA / "selected_ids.txt").write_text("".join(f"{r['pdb_id']}\n" for r in rows))
    manifest = []
    for row in rows:
        manifest.append(dict(pdb_id=row["pdb_id"], ligand_instance_id=row["instance_id"],
                             component_id=row["component_id"], release_date=row["release_date"],
                             files=row["files"], stratum=row["stratum"],
                             filter_record=row, selector_sha256=sha(__file__)))
    write_rows(DATA / "manifest.jsonl", manifest)
    affected = [dict(pdb_id=r["pdb_id"], reference_max_identities=r["missing_reference_fp_matches"])
                for r in rows if r.get("missing_reference_fp_matches")]
    matches_file = DATA / "missing_reference_fp_matches.jsonl"
    matches_ids = DATA / "missing_reference_fp_matches_ids.txt"
    write_rows(matches_file, affected)
    matches_ids.write_text("".join(f"{r['pdb_id']}\n" for r in affected))
    strata = {s: sum(r["stratum"] == s for r in rows) for s in ("new_target", "known_target_new_ligand", "similar")}
    verdict = gate_verdict(len(rows), strata["new_target"])
    summary = dict(status="FINALIZED", utc=utc(), F0=verdict, n_selected=len(rows), strata=strata,
                   release_years=dict(sorted(Counter(r["release_date"][:4] for r in rows).items())),
                   affinity_counts={kind: sum(any(a.get("type", "").lower() == kind.lower() for a in r["binding_affinity"]) for r in rows)
                                    for kind in ("Kd", "Ki", "IC50")},
                   selected_jsonl_sha256=sha(DATA / "selected.jsonl"), selected_ids_sha256=sha(DATA / "selected_ids.txt"),
                   manifest_sha256=sha(DATA / "manifest.jsonl"), stages={s: read_json(study / f"summary_{s}.json") for s in STAGES[:-1]},
                   reference_coverage=read_json(study / "reference_receipt.json"),
                   missing_reference_fp_sequence_matches=dict(count=len(affected),
                       pdb_ids=[r["pdb_id"] for r in affected],
                       per_reference_count=dict(Counter(i for r in affected for i in r["reference_max_identities"])),
                       identity_min=THRESHOLDS["sequence_identity"], annotation_only=True,
                       matches_file=str(matches_file.relative_to(ROOT)), matches_sha256=sha(matches_file),
                       ids_file=str(matches_ids.relative_to(ROOT)), ids_sha256=sha(matches_ids)),
                   protocol_sha256=sha(study / "protocol_freeze.json"))
    result(study, "finalize", len(rows), rows, selected_jsonl_sha256=summary["selected_jsonl_sha256"],
           selected_ids_sha256=summary["selected_ids_sha256"], F0=verdict)
    summary["stages"]["finalize"] = read_json(study / "summary_finalize.json")
    old = study / "summary.json"
    if old.exists() and not (study / "summary_source_blocked_v1.json").exists():
        old.rename(study / "summary_source_blocked_v1.json")
    write_json(study / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def gate_verdict(total, new_target):
    return "PASS" if total >= 1000 and new_target >= 200 else "FAIL"


def freeze(study):
    receipt = read_json(study / "source_prerequisites_v2.json")
    if receipt["status"] != "VERIFIED":
        raise RuntimeError("Source prerequisites not verified")
    for source in receipt["sources"]:
        if sha(study / "sources_v2" / source["name"]) != source["sha256"]:
            raise RuntimeError("Source receipt integrity mismatch")
    tests = read_json(study / "unit_tests_verified.json")
    if tests.get("exit_code") != 0 or tests.get("selector_sha256") != sha(__file__):
        raise RuntimeError("Selector unit tests must pass before freezing")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    if branch != "motor-b":
        raise RuntimeError("Wrong branch")
    path = study / "protocol_freeze.json"
    protocol = dict(utc=utc(), git_head=head, git_branch=branch, selector_sha256=sha(__file__),
                    design_sha256=sha(ROOT / "docs/DESIGN_F_BENCHMARK.md"),
                    prompt_sha256=sha(ROOT / "docs/CODEX_PROMPT_BENCH_F.md"),
                    helper_sha256=sha(ROOT / "tools/kite_judge_data.py"), thresholds=THRESHOLDS, sort_keys=SORT_KEYS,
                    sources=receipt["sources"], versions=dict(python=sys.version, rdkit=Chem.rdBase.rdkitVersion,
                    numpy=np.__version__, gemmi=gemmi.__version__,
                    mmseqs=subprocess.check_output([str(J.MMSEQS), "version"], text=True).strip()),
                    mmseqs_sha256=sha(J.MMSEQS), scratch=str(work_dir(study)),
                    previous_protocol_sha256=(sha(study / "protocol_before_reader_handling_v1.json")
                        if (study / "protocol_before_reader_handling_v1.json").exists() else None),
                    reference_reader_handling=dict(missing_fp_ids=sorted(MISSING_REFERENCE_FP_IDS),
                        missing_fp_condition="pdbbind read_ligand returns None; all ids and sequences retained",
                        sequence_matches_annotation_only=True, sequence_match_identity_min=THRESHOLDS["sequence_identity"]),
                    implementation_notes=["Artifact and candidate canonical SMILES use RCSB non-stereo SMILES; PLINDER uses its CCD copy.",
                    "PLINDER _reference_smiles skips unresolved CCD descriptors; all such codes are recorded.",
                    "Assembly copies are matched to original label asym ids; copy suffix and tie keys recorded.",
                    "No-alignment max_identity is zero; this means no qualifying MMseqs alignment, not an exhaustive global-alignment identity.",
                    "MMseqs search uses min identity zero and max-seqs equal to number of reference chains to report subthreshold identities.",
                    "Missing RSR sorts last; alternate validation rows must all meet validation requirements.",
                    "User clarification 2026-10-10: record the five judge-reader None fingerprints; preserve ids and sequences; annotate their sequence matches without changing strata.",
                    "B2 completion and full technical test success are required before filter or later selection stages."])
    if path.exists():
        old = read_json(path)
        for key in ("selector_sha256", "design_sha256", "prompt_sha256", "helper_sha256", "thresholds", "sources"):
            if old[key] != protocol[key]:
                raise RuntimeError("Existing protocol differs; never overwrite a frozen selection")
        print("Existing protocol verified", flush=True)
        return
    write_json(path, protocol)
    print(f"FROZEN {path}", flush=True)


def verify_protocol(study, stage):
    protocol = read_json(study / "protocol_freeze.json")
    for path, key in ((__file__, "selector_sha256"), (ROOT / "docs/DESIGN_F_BENCHMARK.md", "design_sha256"),
                      (ROOT / "docs/CODEX_PROMPT_BENCH_F.md", "prompt_sha256"), (ROOT / "tools/kite_judge_data.py", "helper_sha256")):
        if sha(path) != protocol[key]:
            raise RuntimeError(f"Frozen source changed: {path}")
    if protocol["thresholds"] != THRESHOLDS:
        raise RuntimeError("Frozen thresholds changed")
    if stage not in ("search", "meta"):
        receipt = read_json(study / "full_tests_verified.json")
        if receipt.get("exit_code") != 0 or receipt.get("selector_sha256") != sha(__file__):
            raise RuntimeError("Full technical tests must pass before selection")
    predecessor = dict(zip(STAGES[1:], STAGES[:-1])).get(stage)
    if predecessor:
        summary = read_json(study / f"summary_{predecessor}.json")
        if predecessor == "search":
            if sha(study / "search_ids.txt") != summary["ids_sha256"]:
                raise RuntimeError("Search ids changed")
        elif predecessor != "finalize" and sha(study / f"{predecessor}.jsonl") != summary["output_sha256"]:
            raise RuntimeError("Previous stage changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze",) + STAGES)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    study = args.study.resolve()
    if study.parent != ROOT / "artifacts" or not study.name.endswith("_bench_f_select"):
        raise RuntimeError("Study must be an authorized artifacts directory")
    if args.stage == "freeze":
        freeze(study)
    else:
        verify_protocol(study, args.stage)
        globals()[f"stage_{args.stage}"](study)


if __name__ == "__main__":
    main()
