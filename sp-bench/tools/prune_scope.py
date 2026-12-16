"""Apply series-level or exact (series_id, inchi_key) pair-level scope pruning to SP_Bench.

When a pair-level active scope manifest is provided (default: provenance/active-scope-pairs.csv.gz
if present), this tool:
  - Filters data/affinities.csv.gz, data/measurements.csv.gz, and prediction-template.csv to exact
    active (series_id, inchi_key) pairs while preserving original chemical identities and median_pK.
  - Filters data/ligands.csv.gz and data/ligands-2d.sdf.gz to the exact active InChIKey set.
  - Filters data/series.csv.gz to active series and re-derives n, levels, log_sd, pK_span,
    numeric_optimization, mean_morgan_tanimoto (via RDKit or --tanimoto-json), congeneric,
    spans_100_fold, small_descriptive, and experimental_3d_ligand_count, then propagates
    hit_to_lead / in_hit_to_lead flags to affinities and ligands.
  - Filters provenance/experimental-complexes/* at the series level so crystal reference ligands
    and receptors remain preserved as structural evidence for every active series.
  - Filters structures/* and provenance/laboratories/* and updates provenance/build.json and
    provenance/verification-audit.json deterministically.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import statistics
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from score import load_scope_exclusions


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
LAB = "provenance/laboratories"
EXP = "provenance/experimental-complexes"
SERIES = "data/series.csv.gz"
AFFINITIES = "data/affinities.csv.gz"
DEFAULT_PAIRS_MANIFEST = "provenance/active-scope-pairs.csv.gz"


def csv_rows(root: Path, name: str) -> Tuple[List[str], List[Dict[str, str]]]:
    path = root / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_csv(root: Path, name: str, fields: Sequence[str], rows: Iterable[Dict[str, str]], *, bom: bool = False) -> None:
    path = root / name
    part = path.with_name(path.name + ".tmp")
    enc = "utf-8-sig" if bom and path.suffix != ".gz" else "utf-8"
    with part.open("wb") as raw:
        if path.suffix == ".gz":
            data = gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0)
        else:
            data = raw
        with io.TextIOWrapper(data, encoding=enc, newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    part.replace(path)


def filtered(root: Path, name: str, predicate, *, bom: bool = False) -> List[Dict[str, str]]:
    fields, old = csv_rows(root, name)
    rows = [r for r in old if predicate(r)]
    if len(rows) != len(old):
        write_csv(root, name, fields, rows, bom=bom)
    return rows


def filter_series_links(root: Path, name: str, column: str, active: Set[str]) -> List[Dict[str, str]]:
    fields, old = csv_rows(root, name)
    out = []
    for r in old:
        links = [x for x in re.split(r"[|;,]", r[column]) if x]
        retained = [x for x in links if x in active]
        if retained:
            if len(retained) != len(links):
                separator = next((x for x in r[column] if x in "|;,"), "|")
                r = {**r, column: separator.join(retained)}
            out.append(r)
    write_csv(root, name, fields, out)
    return out


def filter_sdf(root: Path, name: str, fields: Sequence[bytes], allowed: Set[Tuple[str, ...]]) -> int:
    path = root / name
    part = path.with_name(path.name + ".tmp")
    count = 0
    with gzip.open(path, "rb") as source, part.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as output:
            structure = bytearray()
            for line in source:
                structure.extend(line)
                if line.rstrip() != b"$$$$":
                    continue
                identity = tuple(
                    re.search(rb"(?m)^> *<" + field + rb">[^\r\n]*\r?\n([^\r\n]+)", structure)
                    .group(1)
                    .decode("ascii")
                    .strip()
                    for field in fields
                )
                if identity in allowed:
                    output.write(structure)
                    count += 1
                structure.clear()
            if structure.strip():
                raise ValueError(f"Unterminated SDF record in {name}")
    part.replace(path)
    return count


def read_json(root: Path, name: str) -> dict:
    return json.loads((root / name).read_bytes())


def write_json(root: Path, name: str, value: dict) -> None:
    p = root / name
    part = p.with_name(p.name + ".tmp")
    part.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    part.replace(p)


def coverage(rows: Sequence[Dict[str, str]]) -> dict:
    return dict(
        series=len({r["series_id"] for r in rows}),
        accessions=len({r["uniprot"] for r in rows}),
        different_ligands=len({r["inchi_key"] for r in rows}),
        pdb_entries=len({r["pdb_id"] for r in rows}),
        target_ligand_pairs=len({(r["uniprot"], r["inchi_key"]) for r in rows}),
    )


def load_active_pairs(path: Path) -> Set[Tuple[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    pairs: Set[Tuple[str, str]] = set()
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            sid = row["series_id"].strip()
            ik = row["inchi_key"].strip()
            if not sid or not ik:
                raise ValueError(f"Blank series_id or inchi_key in {path}")
            pairs.add((sid, ik))
    if not pairs:
        raise ValueError(f"No active pairs found in {path}")
    return pairs


def compute_mean_morgan_tanimoto(
    series_keys: Sequence[str],
    smiles_by_key: Dict[str, str],
    fp_cache: dict,
) -> float:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = fp_cache.get("_gen")
    if gen is None:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
        fp_cache["_gen"] = gen
    fps = []
    for ik in series_keys:
        fp = fp_cache.get(ik)
        if fp is None:
            mol = Chem.MolFromSmiles(smiles_by_key[ik])
            if mol is None:
                raise ValueError(f"RDKit failed to parse SMILES for {ik}: {smiles_by_key[ik]!r}")
            fp = gen.GetFingerprint(mol)
            fp_cache[ik] = fp
        fps.append(fp)
    n = len(fps)
    sims: List[float] = []
    for i in range(n):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :]))
    return sum(sims) / len(sims)


def rdkit_available() -> bool:
    try:
        import rdkit  # noqa: F401
        return True
    except ImportError:
        return False


def compute_canonical_hashes(ligands: Sequence[Dict[str, str]], affinity: Sequence[Dict[str, str]]) -> Tuple[str, str]:
    h_smiles = sha256()
    for r in sorted(ligands, key=lambda x: x["inchi_key"]):
        h_smiles.update(f"{r['inchi_key']}\t{r['smiles']}\n".encode("utf-8"))
    h_obs = sha256()
    for r in sorted(affinity, key=lambda x: (x["series_id"], x["inchi_key"])):
        h_obs.update(f"{r['series_id']}\t{r['inchi_key']}\t{r['median_pK']}\n".encode("utf-8"))
    return h_smiles.hexdigest(), h_obs.hexdigest()


def prune_dataset(
    root: Path,
    *,
    pairs_path: Optional[Path] = None,
    series_only: bool = False,
    tanimoto_json: Optional[Path] = None,
) -> dict:
    excluded = load_scope_exclusions(root)
    ser_fields, original_series = csv_rows(root, SERIES)
    aff_fields, original_aff = csv_rows(root, AFFINITIES)
    lig_fields, old_ligands = csv_rows(root, "data/ligands.csv.gz")
    smiles_by_key = {r["inchi_key"]: r["smiles"] for r in old_ligands}

    orig_pairs_by_series: Dict[str, Set[str]] = defaultdict(set)
    for r in original_aff:
        orig_pairs_by_series[r["series_id"]].add(r["inchi_key"])

    if not series_only and pairs_path is None:
        default_pairs = root / DEFAULT_PAIRS_MANIFEST
        if default_pairs.is_file():
            pairs_path = default_pairs

    pair_mode = pairs_path is not None and not series_only
    if pair_mode:
        allowed_pairs = load_active_pairs(pairs_path)
        active = {sid for sid, _ in allowed_pairs}
        overlap = active & excluded
        if overlap:
            raise ValueError(
                f"Active pair manifest overlaps {len(overlap)} excluded series "
                f"(sample: {sorted(overlap)[:5]})"
            )
        series = [dict(r) for r in original_series if r["series_id"] in active]
        missing_series = active - {r["series_id"] for r in series}
        if missing_series:
            raise ValueError(f"Active pairs reference unknown series: {sorted(missing_series)[:5]}")
        affinity = [dict(r) for r in original_aff if (r["series_id"], r["inchi_key"]) in allowed_pairs]
        actual_pairs = {(r["series_id"], r["inchi_key"]) for r in affinity}
        if actual_pairs != allowed_pairs:
            missing_pairs = sorted(allowed_pairs - actual_pairs)
            raise ValueError(
                f"Active pair manifest has {len(missing_pairs)} pair(s) absent from {AFFINITIES} "
                f"(sample: {missing_pairs[:5]})"
            )
        measures = filtered(root, "data/measurements.csv.gz", lambda r: (r["series_id"], r["inchi_key"]) in allowed_pairs)
        retired_series = [r for r in original_series if r["series_id"] not in active]
    else:
        retired_series = [r for r in original_series if r["series_id"] in excluded]
        series = [dict(r) for r in original_series if r["series_id"] not in excluded]
        active = {r["series_id"] for r in series}
        affinity = [dict(r) for r in original_aff if r["series_id"] in active]
        actual_pairs = {(r["series_id"], r["inchi_key"]) for r in affinity}
        measures = filtered(root, "data/measurements.csv.gz", lambda r: r["series_id"] in active)

    assert len(actual_pairs) == len(affinity), "Duplicate (series_id, inchi_key) in affinities"
    meas_pairs = {(r["series_id"], r["inchi_key"]) for r in measures}
    assert actual_pairs == meas_pairs, (
        f"Measurement pair coverage mismatch: missing={len(actual_pairs - meas_pairs)}, "
        f"extra={len(meas_pairs - actual_pairs)}"
    )

    # Re-derive series-level statistical metrics and subset tags from the active pairs
    aff_by_series: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in affinity:
        aff_by_series[r["series_id"]].append(r)

    precomputed_tanimoto: Dict[str, float] = {}
    if tanimoto_json is not None:
        precomputed_tanimoto = {
            k: float(v) for k, v in json.loads(tanimoto_json.read_text(encoding="utf-8")).items()
        }
    has_rdkit = rdkit_available()
    fp_cache: dict = {}

    congeneric_by_series: Dict[str, str] = {}
    for r in series:
        sid = r["series_id"]
        srows = aff_by_series[sid]
        pks = [float(x["median_pK"]) for x in srows]
        n = len(pks)
        levels = len(set(pks))
        if n < 5 or levels < 3:
            raise ValueError(f"Active series {sid} violates thresholds: n={n}, levels={levels}")
        pstdev = statistics.pstdev(pks)
        span = max(pks) - min(pks)
        numopt = n >= 10 and levels >= 10 and (levels / n) >= 0.2 and pstdev >= 0.25
        cur_keys = {x["inchi_key"] for x in srows}
        unchanged_membership = (cur_keys == orig_pairs_by_series[sid])

        if numopt:
            if sid in precomputed_tanimoto:
                mtan = precomputed_tanimoto[sid]
            elif has_rdkit:
                mtan = compute_mean_morgan_tanimoto(sorted(cur_keys), smiles_by_key, fp_cache)
            elif unchanged_membership and r.get("mean_morgan_tanimoto", "").strip():
                mtan = float(r["mean_morgan_tanimoto"])
            else:
                raise RuntimeError(
                    f"Series {sid} requires RDKit mean_morgan_tanimoto recomputation; "
                    "run with RDKit installed or pass --tanimoto-json."
                )
            r["mean_morgan_tanimoto"] = repr(mtan)
            cong = "1" if mtan >= 0.25 else "0"
        else:
            r["mean_morgan_tanimoto"] = ""
            cong = "0"

        r["n"] = str(n)
        r["levels"] = str(levels)
        r["log_sd"] = repr(pstdev)
        r["pK_span"] = repr(span)
        r["numeric_optimization"] = "1" if numopt else "0"
        r["congeneric"] = cong
        r["spans_100_fold"] = "1" if span >= 2.0 else "0"
        r["small_descriptive"] = "1" if 5 <= n <= 9 else "0"
        congeneric_by_series[sid] = cong

    # Propagate recomputed hit_to_lead flag to affinities & ligands
    for r in affinity:
        r["hit_to_lead"] = congeneric_by_series[r["series_id"]]
    write_csv(root, AFFINITIES, aff_fields, affinity)

    keys = {key for _, key in actual_pairs}
    htl = {r["inchi_key"] for r in affinity if r["hit_to_lead"] == "1"}
    ligands = [
        {**r, "in_hit_to_lead": "1" if r["inchi_key"] in htl else "0"}
        for r in old_ligands
        if r["inchi_key"] in keys
    ]
    assert {r["inchi_key"] for r in ligands} == keys
    write_csv(root, "data/ligands.csv.gz", lig_fields, ligands)

    sdf_count = filter_sdf(root, "data/ligands-2d.sdf.gz", (b"INCHI_KEY",), {(key,) for key in keys})
    assert sdf_count == len(keys), f"2D SDF count mismatch: {sdf_count} != {len(keys)}"

    write_csv(
        root,
        "prediction-template.csv",
        ["series_id", "inchi_key", "score"],
        [{"series_id": r["series_id"], "inchi_key": r["inchi_key"], "score": ""} for r in affinity],
    )

    # Preserve crystal reference ligands & receptors at the SERIES level as structural evidence
    contact = filter_series_links(root, f"{EXP}/target-contacts.csv.gz", "series_ids", active)
    entry = filter_series_links(root, f"{EXP}/entry-matches.csv.gz", "matching_series_ids", active)
    contacts = {(r["uniprot_accession"], r["full_inchi_key"]) for r in contact}
    witness_keys: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
    observed_by_series: Dict[str, Set[str]] = defaultdict(set)
    for r in contact:
        witness_keys[(r["uniprot_accession"], r["pdb_id"], r["target_author_chain"])].add(r["full_inchi_key"])
        for sid in re.split(r"[|;,]", r["series_ids"]):
            if sid in active:
                observed_by_series[sid].add(r["full_inchi_key"])
    for r in series:
        r["experimental_3d_ligand_count"] = str(len(observed_by_series[r["series_id"]]))
    write_csv(root, SERIES, ser_fields, series)

    filtered(root, f"{EXP}/experimental-ligand-instances.csv", lambda r: (r["accession"], r["full_inchi_key"]) in contacts)
    identity = filtered(
        root,
        f"{EXP}/pose-identity-check.csv.gz",
        lambda r: (r["accession"], r["declared_ccd_key"]) in contacts,
    )
    observed = [r for r in identity if r["identity_status"] == "full_key_match"]
    for path, subset in (
        ("experimental-ligand-instances.sdf.gz", identity),
        ("experimental-ligand-instances-identity-verified.sdf.gz", observed),
    ):
        allowed_poses = {
            (r["accession"], r["declared_ccd_key"], r["pdb_id"], r["label_asym"]) for r in subset
        }
        n_poses = filter_sdf(
            root,
            f"{EXP}/{path}",
            (
                b"SP_BENCH_UNIPROT_ACCESSION",
                b"SP_BENCH_FULL_INCHI_KEY",
                b"SP_BENCH_PDB_ID",
                b"SP_BENCH_LIGAND_LABEL_ASYM",
            ),
            allowed_poses,
        )
        assert len(allowed_poses) == n_poses

    id_summary = read_json(root, f"{EXP}/observed-identity-summary.json")
    id_summary.update(
        downloaded_pairs=len(identity),
        unique_compounds=len({r["declared_ccd_key"] for r in identity}),
        identity_classes=dict(Counter(r["identity_status"] for r in identity)),
        verified_distinct_compounds=len({r["declared_ccd_key"] for r in observed}),
    )
    write_json(root, f"{EXP}/observed-identity-summary.json", id_summary)

    accessions = Counter(r["accession"] for r in series)
    entry_summary = read_json(root, f"{EXP}/summary.json")
    entry_summary.update(
        candidate_accessions=len(accessions),
        matching_accessions=len({r["uniprot_accession"] for r in entry}),
        matching_full_inchi_keys=len({r["full_inchi_key"] for r in entry}),
        matching_accession_ligand_pairs=len({(r["uniprot_accession"], r["full_inchi_key"]) for r in entry}),
        matching_xray_entries=len({r["pdb_id"] for r in entry}),
        rows=len(entry),
        matching_experimental_series=sum(bool(observed_by_series[r["series_id"]]) for r in series),
    )
    write_json(root, f"{EXP}/summary.json", entry_summary)

    contact_summary = read_json(root, f"{EXP}/contact-summary.json")
    contact_summary.update(
        entry_candidates_checked=entry_summary["matching_xray_entries"],
        within_5A_matching_accessions=len({acc for acc, _ in contacts}),
        within_5A_matching_full_keys=len({key for _, key in contacts}),
        within_5A_matching_target_ligand_pairs=len(contacts),
        within_5A_matching_pdb_entries=len({r["pdb_id"] for r in contact}),
        target_chain_ligand_instances=len(contact),
        matched_series=entry_summary["matching_experimental_series"],
    )
    write_json(root, f"{EXP}/contact-summary.json", contact_summary)

    # Structures (target-level witnesses for active accessions)
    witness_name = "structures/target-witnesses.csv"
    w_fields, all_witnesses = csv_rows(root, witness_name)
    witnesses = [dict(r) for r in all_witnesses if r["accession"] in accessions]
    witness_pdb = {r["pdb_id"] for r in witnesses}
    for r in witnesses:
        key = (r["accession"], r["pdb_id"], r["target_author_chain"])
        r["n_experimental_series"] = str(accessions[r["accession"]])
        r["matching_measured_keys_within_5A_of_witness_chain"] = "|".join(sorted(witness_keys[key]))
    write_csv(root, witness_name, w_fields, witnesses, bom=True)
    filtered(root, "structures/coordinate-sha256.csv", lambda r: r["id"] in witness_pdb, bom=True)

    mmcif_dir = root / "structures/mmcif"
    rec_dir = root / "structures/download-receipts"
    for p in list(mmcif_dir.glob("*.cif.gz")):
        pdb = p.name.split(".")[0].upper()
        if pdb not in witness_pdb:
            p.unlink(missing_ok=True)
            (rec_dir / f"{pdb}.json").unlink(missing_ok=True)
    for rf in list(rec_dir.glob("*.json")):
        if rf.stem.upper() not in witness_pdb:
            rf.unlink(missing_ok=True)
    assert {p.name.split(".")[0].upper() for p in mmcif_dir.glob("*.cif.gz")} == witness_pdb
    assert {p.stem.upper() for p in rec_dir.glob("*.json")} == witness_pdb

    # Laboratory provenance tables & summaries
    metadata = filtered(root, f"{LAB}/native-chembl-assay-documents.csv.gz", lambda r: r["series_id"] in active)
    lab_fields, all_labs = csv_rows(root, f"{LAB}/assay-laboratory-evidence.csv.gz")
    active_n_by_sid = {r["series_id"]: r["n"] for r in series}
    labs = [{**r, "ligands": active_n_by_sid[r["series_id"]]} for r in all_labs if r["series_id"] in active]
    write_csv(root, f"{LAB}/assay-laboratory-evidence.csv.gz", lab_fields, labs)
    joint = filtered(root, f"{LAB}/assigned-group-and-crystal.csv.gz", lambda r: r["series_id"] in active)
    assert len(metadata) == len(labs) == len(series)

    joint_direct = [r for r in joint if r["attribution_tier"] == "direct_measurement_evidence"]
    write_json(
        root,
        f"{LAB}/joint-summary.json",
        {
            "all_attributed_with_crystal_contact": {
                **coverage(joint),
                "distinct_institutions_or_groups": len({r["lab_or_institution"] for r in joint}),
            },
            "direct_measurement_evidence_with_crystal_contact": {
                **coverage(joint_direct),
                "named_groups": sorted({r["lab_or_institution"] for r in joint_direct}),
            },
        },
    )

    per_series: Dict[str, Set[str]] = defaultdict(set)
    for sid, key in actual_pairs:
        per_series[sid].add(key)
    tier_ligs: Dict[str, Set[str]] = defaultdict(set)
    ev_ligs: Dict[str, Set[str]] = defaultdict(set)
    for r in labs:
        tier_ligs[r["attribution_tier"]].update(per_series[r["series_id"]])
        ev_ligs[r["evidence"]].update(per_series[r["series_id"]])
    tiers = Counter(r["attribution_tier"] for r in labs)
    groups = Counter(r["laboratory"] for r in labs)
    write_json(
        root,
        f"{LAB}/summary.json",
        {
            "series": len(series),
            "series_attributed": len(labs),
            "series_unassigned": groups.get("", 0),
            "unique_institutions_or_groups": len(groups),
            "unique_ligands_attributed": len(keys),
            "tiers": {
                name: {"series": tiers[name], "distinct_ligands": len(tier_ligs[name])}
                for name in ("direct_measurement_evidence", "source_institution_evidence")
            },
            "evidence_classes": {
                name: {"series": n, "distinct_ligands": len(ev_ligs[name])}
                for name, n in Counter(r["evidence"] for r in labs).most_common()
            },
            "top_25_institutions_or_groups": [{"name": name, "series": n} for name, n in groups.most_common(25)],
        },
    )

    # Update provenance/build.json and provenance/verification-audit.json
    smiles_sha, obs_sha = compute_canonical_hashes(ligands, affinity)
    build = read_json(root, "provenance/build.json")
    metrics = dict(
        series=len(series),
        ligands=len(keys),
        pairs=len(actual_pairs),
        measurements=len(measures),
        accessions=len(accessions),
        prediction_template_rows=len(actual_pairs),
    )
    direct = tiers["direct_measurement_evidence"]
    congeneric = [r for r in series if r["congeneric"] == "1"]
    congener = dict(
        series=len(congeneric),
        pairs=sum(int(r["n"]) for r in congeneric),
        ligands=len(htl),
    )
    build["counts"].update(
        metrics,
        congeneric=congener,
        hit_to_lead=congener,
        direct_measurement_evidence_series=direct,
        experimental_3d_contact_series=contact_summary["matched_series"],
        doi_blanks=sum(not r["doi"] for r in series),
        doi_present=sum(bool(r["doi"]) for r in series),
        endpoints={
            name: dict(sorted(Counter(r["endpoint"] for r in table).items()))
            for name, table in (("series", series), ("pairs", affinity))
        },
        small_descriptive_series=sum(r["small_descriptive"] == "1" for r in series),
        spans_100_fold_series=sum(r["spans_100_fold"] == "1" for r in series),
        url_populated={k: sum(bool(r[k]) for r in series) for k in build["counts"]["url_populated"]},
    )
    for path, key in (
        (SERIES, "series"),
        (AFFINITIES, "pairs"),
        ("data/measurements.csv.gz", "measurements"),
        ("data/ligands.csv.gz", "ligands"),
        ("prediction-template.csv", "pairs"),
    ):
        build["outputs"][path]["rows"] = metrics[key]
    build["xray_witness"].update(
        unique_pdb_chains=len({(r["pdb_id"], r["target_author_chain"]) for r in witnesses}),
        unique_pdbs=len(witness_pdb),
        condition_status_counts={
            k: dict(sorted(Counter(r[k] for r in series).items()))
            for k in ("binding_site_domain_status", "physical_measurement_site_status")
        },
    )
    write_json(root, "provenance/build.json", build)

    pats = {r["patent_id"].strip() for r in metadata if r["patent_id"].strip()}
    labs_by_sid = {r["series_id"]: r for r in labs}
    pats_attr = {
        r["patent_id"].strip()
        for r in metadata
        if r["patent_id"].strip() and labs_by_sid[r["series_id"]]["laboratory"]
    }
    audit = read_json(root, "provenance/verification-audit.json")
    audit["chemical_identity_audit"].update(
        unique_ligands=len(keys),
        series=len(series),
        uniprot_accessions=len(accessions),
        ligand_series_medians=len(actual_pairs),
        accepted_chembl_measurements=len(measures),
        assay_ids=len({r["source_assay"] for r in series}),
        source_documents=len({r["document"] for r in series}),
        published_2d_molfiles_matching_source_inchikey=len(keys),
        ligand_source_smiles_sha256=smiles_sha,
        observation_keys_values_sha256=obs_sha,
    )
    audit["structural_audit"].update(
        checked_witness_xray_mmcif_files=len(witness_pdb),
        witness_target_chains=build["xray_witness"]["unique_pdb_chains"],
        series_with_experimental_3d_ligand_contact=contact_summary["matched_series"],
        distinct_ligands_within_5A_of_target=contact_summary["within_5A_matching_full_keys"],
        verified_experimental_3d_ligand_pairs=len(observed),
        verified_experimental_3d_distinct_ligands=id_summary["verified_distinct_compounds"],
    )
    audit["laboratory_attribution_audit"].update(
        series_attributed=len(labs),
        series_unassigned=groups.get("", 0),
        unique_institutions_or_groups=len(groups),
        direct_measurement_evidence_series=direct,
        source_institution_evidence_series=tiers["source_institution_evidence"],
        patents_with_assignee=f"{len(pats_attr)}/{len(pats)}",
        excluded_series_total=len(excluded),
    )
    audit["scorer_audit"]["template_rows"] = len(actual_pairs)
    write_json(root, "provenance/verification-audit.json", audit)

    return {
        **metrics,
        "pair_mode": pair_mode,
        "retired_from_input": len(retired_series),
        "witness_pdbs": len(witness_pdb),
        "congeneric_series": len(congeneric),
        "spans_100_fold_series": sum(r["spans_100_fold"] == "1" for r in series),
        "small_descriptive_series": sum(r["small_descriptive"] == "1" for r in series),
        "exp3d_series": contact_summary["matched_series"],
        "direct_tier_series": direct,
        "source_tier_series": tiers["source_institution_evidence"],
        "unique_groups": len(groups),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Benchmark repository root.")
    parser.add_argument(
        "--pairs",
        type=Path,
        default=None,
        help=f"CSV/CSV.gz of active (series_id, inchi_key) pairs (default: {DEFAULT_PAIRS_MANIFEST} if present).",
    )
    parser.add_argument(
        "--series-only",
        action="store_true",
        help="Prune by active-scope-excluded-series.txt only, ignoring any pair manifest.",
    )
    parser.add_argument(
        "--tanimoto-json",
        type=Path,
        default=None,
        help="Optional precomputed JSON mapping series_id -> RDKit mean_morgan_tanimoto.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    result = prune_dataset(
        args.root.resolve(),
        pairs_path=args.pairs.resolve() if args.pairs is not None else None,
        series_only=args.series_only,
        tanimoto_json=args.tanimoto_json.resolve() if args.tanimoto_json is not None else None,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
