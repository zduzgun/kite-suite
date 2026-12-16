#!/usr/bin/env python3
"""Build reproducible, validated benchmark release artifacts from frozen filters and archive inputs.

Usage:
    python tools/build.py --filters <dir> --archive <zip> --exceptions <csv> --out <staging directory>

Requirements:
    - Python 3.9+ standard library only; no network calls.
    - Requires a clean staging directory with respect to this tool's own output paths;
      preexisting own output files are rejected and unrelated files/directories are never touched.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import statistics
import sys
from typing import Any, Iterable, Iterator, Mapping, Sequence
import zipfile

CSV_FIELD_LIMIT = 10 * 1024 * 1024
HASH_CHUNK_BYTES = 1024 * 1024
MEDIAN_PK_TOLERANCE = 1e-8
ALLOWED_ENDPOINTS = frozenset({"Ki", "Kd"})
INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

FROZEN_DIRECT_FILE = "v2-direct-ligand-series.csv.gz"
FROZEN_MANIFEST_FILE = "v2-assay-manifest.csv.gz"
FROZEN_H2L_FILE = "v2-hit-to-lead-ligands.csv.gz"
FROZEN_VERIFICATION_FILE = "verification.json"
REQUIRED_VERIFIED_FILES = (
    FROZEN_DIRECT_FILE,
    FROZEN_MANIFEST_FILE,
    FROZEN_H2L_FILE,
)

EXPECTED_TOTAL_LIGANDS = 74094
EXPECTED_TOTAL_SERIES = 7487
EXPECTED_TOTAL_ACCESSIONS = 830
EXPECTED_TOTAL_PAIRS = 128507
EXPECTED_CONGENERIC_LIGANDS = 63039
EXPECTED_CONGENERIC_SERIES = 4079
EXPECTED_CONGENERIC_PAIRS = 97412
EXPECTED_DOI_BLANKS = 315
REPORTED_XRAY_PDBS = 824
REPORTED_XRAY_PDB_CHAINS = 830

DIRECT_REQUIRED_COLUMNS = (
    "series_id",
    "inchi_key",
    "endpoint",
    "median_pK",
    "verified_source_smiles",
    "hit_to_lead",
)

MANIFEST_REQUIRED_COLUMNS = (
    "series_id",
    "source",
    "source_assay",
    "document",
    "doi",
    "protein",
    "accession",
    "species",
    "endpoint",
    "n",
    "levels",
    "log_sd",
    "pK_span",
    "numeric_optimization",
    "mean_morgan_tanimoto",
    "congeneric",
    "spans_100_fold",
    "source_reported_n",
    "source_reported_levels",
    "v2_direct",
    "xray_pdb",
    "author_chain",
    "witness_pdb_in_crossdocked_inventory",
    "witness_observed_residues",
    "witness_uniprot_intervals",
    "witness_taxon_count",
    "source_url",
    "assay_url",
)

PUBLIC_SERIES_MANIFEST_COLUMNS = (
    "series_id",
    "source",
    "source_assay",
    "document",
    "doi",
    "protein",
    "accession",
    "species",
    "endpoint",
    "n",
    "levels",
    "log_sd",
    "pK_span",
    "numeric_optimization",
    "mean_morgan_tanimoto",
    "congeneric",
    "spans_100_fold",
    "source_reported_n",
    "source_reported_levels",
    "xray_pdb",
    "author_chain",
    "witness_pdb_in_crossdocked_inventory",
    "witness_observed_residues",
    "witness_uniprot_intervals",
    "witness_taxon_count",
    "source_url",
    "assay_url",
)

ARCHIVE_SERIES_EXTRA_COLUMNS = (
    "tax_id",
    "pmid",
    "patent",
    "assay_type",
    "relationship_type",
    "confidence_score",
    "assay_label",
    "xray_method",
    "resolution_A",
    "n_accessions_on_witness_chain",
    "n_candidate_xray_chains",
    "pdb_url",
    "binding_site_domain_status",
    "physical_measurement_site_status",
)

CONDITION_STATUS_COLUMNS = (
    "binding_site_domain_status",
    "physical_measurement_site_status",
)

ARCHIVE_MEASUREMENT_REQUIRED_COLUMNS = (
    "series_id",
    "source",
    "activity_id",
    "source_ligand_id",
    "inchi_key",
    "smiles",
    "endpoint",
    "activity_nM",
    "pK",
    "source_value_nM",
    "relation",
    "original_curation_source",
    "source_pchembl",
)

OUTPUT_REL_PATHS = (
    PurePosixPath("data/ligands.csv.gz"),
    PurePosixPath("data/affinities.csv.gz"),
    PurePosixPath("data/series.csv.gz"),
    PurePosixPath("data/measurements.csv.gz"),
    PurePosixPath("prediction-template.csv"),
    PurePosixPath("provenance/build.json"),
)


class BuildError(RuntimeError):
    """Raised when input verification, data integrity, or staging constraints fail."""


@dataclass(frozen=True)
class PairRecord:
    series_id: str
    inchi_key: str
    endpoint: str
    median_pK_raw: str
    median_pK_float: float
    verified_source_smiles: str
    hit_to_lead_raw: str
    hit_to_lead_bool: bool


def sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def sha256_zip_member(zf: zipfile.ZipFile, member: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with zf.open(member, "r") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def normalize_basename(raw_name: str) -> str:
    parts = [p for p in raw_name.replace("\\", "/").split("/") if p]
    return parts[-1] if parts else ""


def parse_bool_flag(raw: str, label: str) -> bool:
    text = raw.strip().lower()
    if text in ("1", "1.0", "true", "yes"):
        return True
    if text in ("0", "0.0", "false", "no"):
        return False
    raise BuildError(f"{label} must be a boolean/0-1 flag, got {raw!r}")


def parse_strict_int(raw: str, label: str) -> int:
    text = raw.strip()
    if not text:
        raise BuildError(f"{label} is blank")
    try:
        return int(text)
    except ValueError:
        try:
            fval = float(text)
        except ValueError as exc:
            raise BuildError(f"{label} is not an integer: {raw!r}") from exc
        if not math.isfinite(fval) or not fval.is_integer():
            raise BuildError(f"{label} is not an integer: {raw!r}")
        return int(fval)


def parse_finite_float(raw: str, label: str) -> float:
    text = raw.strip()
    if not text:
        raise BuildError(f"{label} is blank")
    try:
        val = float(text)
    except ValueError as exc:
        raise BuildError(f"{label} is not a valid float: {raw!r}") from exc
    if not math.isfinite(val):
        raise BuildError(f"{label} must be finite, got {raw!r}")
    return val


def parse_finite_positive_float(raw: str, label: str) -> float:
    val = parse_finite_float(raw, label)
    if val <= 0.0:
        raise BuildError(f"{label} must be > 0, got {raw!r}")
    return val


def validate_inchikey(key: str, context: str) -> None:
    if not INCHIKEY_RE.fullmatch(key):
        raise BuildError(
            f"Invalid full stereochemical InChIKey in {context}: {key!r}"
        )


def require_columns(
    header: Sequence[str],
    required: Sequence[str],
    source_name: str,
) -> dict[str, int]:
    if len(set(header)) != len(header):
        dups = [col for col, cnt in Counter(header).items() if cnt > 1]
        raise BuildError(f"Duplicate columns in {source_name}: {dups}")
    idx_map = {col: idx for idx, col in enumerate(header)}
    missing = [col for col in required if col not in idx_map]
    if missing:
        raise BuildError(
            f"Missing required columns in {source_name}: {missing}; found {list(header)}"
        )
    return idx_map


def resolve_column(
    header: Sequence[str],
    candidates: Sequence[str],
    purpose: str,
    source_name: str,
) -> int:
    exact = {col: idx for idx, col in enumerate(header)}
    for cand in candidates:
        if cand in exact:
            return exact[cand]
    lower_map: dict[str, list[int]] = defaultdict(list)
    for idx, col in enumerate(header):
        lower_map[col.strip().lower()].append(idx)
    for cand in candidates:
        matches = lower_map.get(cand.lower(), [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise BuildError(
                f"Ambiguous {purpose} column match for {cand!r} in {source_name}: {list(header)}"
            )
    raise BuildError(
        f"Could not find {purpose} column (tried {list(candidates)}) in {source_name}; "
        f"found {list(header)}"
    )


def iter_csv_rows(
    text_fh: io.TextIOBase,
    source_name: str,
) -> tuple[list[str], Iterator[tuple[int, list[str]]]]:
    reader = csv.reader(text_fh)
    try:
        header = next(reader)
    except StopIteration as exc:
        raise BuildError(f"CSV file {source_name} is empty (missing header)") from exc
    expected_len = len(header)

    def _rows() -> Iterator[tuple[int, list[str]]]:
        for line_no, row in enumerate(reader, start=2):
            if len(row) != expected_len:
                raise BuildError(
                    f"Malformed row in {source_name} at row {line_no}: "
                    f"expected {expected_len} columns, got {len(row)}"
                )
            yield line_no, row

    return header, _rows()


def open_csv_text(path: Path) -> io.TextIOBase:
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def check_staging_dir(out_dir: Path) -> None:
    if out_dir.exists() and not out_dir.is_dir():
        raise BuildError("Staging --out path exists and is not a directory")
    for subdir_name in ("data", "provenance"):
        subdir = out_dir / subdir_name
        if subdir.exists() and not subdir.is_dir():
            raise BuildError(
                f"Staging path '{subdir_name}' exists and is not a directory"
            )
    existing = [
        rel.as_posix()
        for rel in OUTPUT_REL_PATHS
        if (out_dir / Path(*rel.parts)).exists() or (out_dir / Path(*rel.parts)).is_symlink()
    ]
    if existing:
        raise BuildError(
            "Preexisting build output files found in staging directory "
            f"(clean staging directory required): {existing}"
        )


def _record_digest(
    found: dict[str, str],
    basename: str,
    digest_raw: str,
) -> None:
    digest = digest_raw.lower()
    prev = found.get(basename)
    if prev is not None and prev != digest:
        raise BuildError(
            f"Conflicting sha256 digests in {FROZEN_VERIFICATION_FILE} for {basename}: "
            f"{prev} vs {digest}"
        )
    found[basename] = digest


def _collect_verification_digests(
    node: Any,
    targets: frozenset[str],
    found: dict[str, str],
) -> None:
    if isinstance(node, dict):
        sha_candidate = node.get("sha256") or node.get("sha256_hex")
        if isinstance(sha_candidate, str) and SHA256_RE.fullmatch(sha_candidate):
            for name_key in ("basename", "filename", "file", "name", "path"):
                raw_name = node.get(name_key)
                if isinstance(raw_name, str):
                    bname = normalize_basename(raw_name)
                    if bname in targets:
                        _record_digest(found, bname, sha_candidate)
                        break
        for key, value in node.items():
            if isinstance(key, str):
                bname = normalize_basename(key)
                if bname in targets:
                    if isinstance(value, str) and SHA256_RE.fullmatch(value):
                        _record_digest(found, bname, value)
                    elif isinstance(value, dict):
                        nested_sha = value.get("sha256") or value.get("sha256_hex")
                        if isinstance(nested_sha, str) and SHA256_RE.fullmatch(nested_sha):
                            _record_digest(found, bname, nested_sha)
            if isinstance(value, (dict, list)):
                _collect_verification_digests(value, targets, found)
    elif isinstance(node, list):
        for item in node:
            if isinstance(item, (dict, list)):
                _collect_verification_digests(item, targets, found)


def verify_frozen_inputs(filters_dir: Path) -> dict[str, dict[str, Any]]:
    verification_path = filters_dir / FROZEN_VERIFICATION_FILE
    if not verification_path.is_file():
        raise BuildError(f"Missing frozen verification file: {FROZEN_VERIFICATION_FILE}")
    ver_sha, ver_size = sha256_file(verification_path)
    try:
        with verification_path.open("r", encoding="utf-8-sig") as fh:
            verification_doc = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise BuildError(
            f"Failed to parse {FROZEN_VERIFICATION_FILE}: {exc}"
        ) from exc

    expected_digests: dict[str, str] = {}
    _collect_verification_digests(
        verification_doc,
        frozenset(REQUIRED_VERIFIED_FILES),
        expected_digests,
    )
    missing_entries = [
        name for name in REQUIRED_VERIFIED_FILES if name not in expected_digests
    ]
    if missing_entries:
        raise BuildError(
            f"{FROZEN_VERIFICATION_FILE} is missing sha256 entries for: {missing_entries}"
        )

    fingerprints: dict[str, dict[str, Any]] = {
        FROZEN_VERIFICATION_FILE: {
            "basename": FROZEN_VERIFICATION_FILE,
            "sha256": ver_sha,
            "bytes": ver_size,
        }
    }
    for basename in REQUIRED_VERIFIED_FILES:
        fpath = filters_dir / basename
        if not fpath.is_file():
            raise BuildError(f"Missing frozen filter file: {basename}")
        actual_sha, fsize = sha256_file(fpath)
        expected_sha = expected_digests[basename]
        if actual_sha != expected_sha:
            raise BuildError(
                f"SHA-256 mismatch for {basename}: expected {expected_sha}, got {actual_sha}"
            )
        fingerprints[basename] = {
            "basename": basename,
            "sha256": actual_sha,
            "bytes": fsize,
        }
    return fingerprints


def load_direct_pairs(
    path: Path,
) -> tuple[
    list[PairRecord],
    dict[tuple[str, str], PairRecord],
    dict[str, str],
    dict[str, list[PairRecord]],
    dict[str, str],
]:
    pairs: list[PairRecord] = []
    pair_by_key: dict[tuple[str, str], PairRecord] = {}
    smiles_by_key: dict[str, str] = {}
    pairs_by_series: dict[str, list[PairRecord]] = defaultdict(list)
    h2l_from_series: dict[str, str] = {}

    with open_csv_text(path) as fh:
        header, rows = iter_csv_rows(fh, FROZEN_DIRECT_FILE)
        idx = require_columns(header, DIRECT_REQUIRED_COLUMNS, FROZEN_DIRECT_FILE)
        i_series = idx["series_id"]
        i_key = idx["inchi_key"]
        i_endpoint = idx["endpoint"]
        i_median = idx["median_pK"]
        i_smiles = idx["verified_source_smiles"]
        i_h2l = idx["hit_to_lead"]

        for line_no, row in rows:
            series_id = row[i_series]
            inchi_key = row[i_key]
            endpoint = row[i_endpoint]
            median_raw = row[i_median]
            smiles = row[i_smiles]
            h2l_raw = row[i_h2l]

            if not series_id.strip():
                raise BuildError(f"Blank series_id in {FROZEN_DIRECT_FILE} row {line_no}")
            validate_inchikey(inchi_key, f"{FROZEN_DIRECT_FILE} row {line_no}")
            if endpoint not in ALLOWED_ENDPOINTS:
                raise BuildError(
                    f"Invalid endpoint in {FROZEN_DIRECT_FILE} row {line_no}: {endpoint!r}"
                )
            if not smiles.strip():
                raise BuildError(
                    f"Blank verified_source_smiles in {FROZEN_DIRECT_FILE} row {line_no}"
                )
            median_val = parse_finite_float(
                median_raw, f"{FROZEN_DIRECT_FILE} row {line_no} median_pK"
            )
            h2l_bool = parse_bool_flag(
                h2l_raw, f"{FROZEN_DIRECT_FILE} row {line_no} hit_to_lead"
            )

            pair_key = (series_id, inchi_key)
            if pair_key in pair_by_key:
                raise BuildError(
                    f"Duplicate (series_id, inchi_key) in {FROZEN_DIRECT_FILE}: {pair_key}"
                )

            prev_smiles = smiles_by_key.get(inchi_key)
            if prev_smiles is None:
                smiles_by_key[inchi_key] = smiles
            elif prev_smiles != smiles:
                raise BuildError(
                    f"Inconsistent verified_source_smiles for repeated InChIKey {inchi_key}: "
                    f"{prev_smiles!r} vs {smiles!r}"
                )

            rec = PairRecord(
                series_id=series_id,
                inchi_key=inchi_key,
                endpoint=endpoint,
                median_pK_raw=median_raw,
                median_pK_float=median_val,
                verified_source_smiles=smiles,
                hit_to_lead_raw=h2l_raw,
                hit_to_lead_bool=h2l_bool,
            )
            pairs.append(rec)
            pair_by_key[pair_key] = rec
            pairs_by_series[series_id].append(rec)
            if h2l_bool:
                h2l_from_series[inchi_key] = smiles

    if len(pairs) != EXPECTED_TOTAL_PAIRS:
        raise BuildError(
            f"Expected {EXPECTED_TOTAL_PAIRS} pairs in {FROZEN_DIRECT_FILE}, got {len(pairs)}"
        )
    if len(smiles_by_key) != EXPECTED_TOTAL_LIGANDS:
        raise BuildError(
            f"Expected {EXPECTED_TOTAL_LIGANDS} unique InChIKeys in {FROZEN_DIRECT_FILE}, "
            f"got {len(smiles_by_key)}"
        )
    if len(pairs_by_series) != EXPECTED_TOTAL_SERIES:
        raise BuildError(
            f"Expected {EXPECTED_TOTAL_SERIES} unique series in {FROZEN_DIRECT_FILE}, "
            f"got {len(pairs_by_series)}"
        )

    return pairs, pair_by_key, smiles_by_key, pairs_by_series, h2l_from_series


def load_hit_to_lead_ligands(path: Path) -> dict[str, str]:
    ligands: dict[str, str] = {}
    with open_csv_text(path) as fh:
        header, rows = iter_csv_rows(fh, FROZEN_H2L_FILE)
        i_key = resolve_column(
            header,
            ("inchi_key", "inchikey", "source_inchi_key"),
            "InChIKey",
            FROZEN_H2L_FILE,
        )
        i_smiles = resolve_column(
            header,
            ("verified_source_smiles", "smiles", "source_smiles", "canonical_smiles"),
            "SMILES",
            FROZEN_H2L_FILE,
        )
        for line_no, row in rows:
            inchi_key = row[i_key]
            smiles = row[i_smiles]
            validate_inchikey(inchi_key, f"{FROZEN_H2L_FILE} row {line_no}")
            if not smiles.strip():
                raise BuildError(f"Blank SMILES in {FROZEN_H2L_FILE} row {line_no}")
            if inchi_key in ligands:
                raise BuildError(
                    f"Duplicate InChIKey in {FROZEN_H2L_FILE} row {line_no}: {inchi_key}"
                )
            ligands[inchi_key] = smiles
    return ligands


def compare_hit_to_lead_subset(
    from_series: Mapping[str, str],
    from_file: Mapping[str, str],
) -> None:
    keys_series = set(from_series)
    keys_file = set(from_file)
    missing_in_file = sorted(keys_series - keys_file)
    extra_in_file = sorted(keys_file - keys_series)
    smiles_diffs = [
        k for k in sorted(keys_series & keys_file) if from_series[k] != from_file[k]
    ]
    if missing_in_file or extra_in_file or smiles_diffs:
        raise BuildError(
            f"Hit-to-lead ligand subset mismatch against {FROZEN_H2L_FILE}: "
            f"missing_in_file={len(missing_in_file)} (sample {missing_in_file[:5]}), "
            f"extra_in_file={len(extra_in_file)} (sample {extra_in_file[:5]}), "
            f"smiles_mismatches={len(smiles_diffs)} (sample {smiles_diffs[:5]})"
        )


def load_and_validate_manifest(
    path: Path,
    pairs_by_series: Mapping[str, Sequence[PairRecord]],
) -> tuple[list[str], dict[str, dict[str, str]], dict[str, Any]]:
    selected_ids = set(pairs_by_series)
    selected_rows: dict[str, dict[str, str]] = {}
    seen_all_ids: set[str] = set()
    v2_direct_manifest_ids: set[str] = set()
    total_manifest_rows = 0

    with open_csv_text(path) as fh:
        header, rows = iter_csv_rows(fh, FROZEN_MANIFEST_FILE)
        idx = require_columns(header, MANIFEST_REQUIRED_COLUMNS, FROZEN_MANIFEST_FILE)
        i_series = idx["series_id"]
        i_v2_direct = idx["v2_direct"]

        for line_no, row in rows:
            total_manifest_rows += 1
            sid = row[i_series]
            if not sid.strip():
                raise BuildError(f"Blank series_id in {FROZEN_MANIFEST_FILE} row {line_no}")
            if sid in seen_all_ids:
                raise BuildError(f"Duplicate series_id in {FROZEN_MANIFEST_FILE}: {sid}")
            seen_all_ids.add(sid)

            v2_flag = parse_bool_flag(
                row[i_v2_direct], f"{FROZEN_MANIFEST_FILE} row {line_no} v2_direct"
            )
            if v2_flag:
                v2_direct_manifest_ids.add(sid)

            if sid in selected_ids:
                selected_rows[sid] = dict(zip(header, row))

    missing_series = sorted(selected_ids - set(selected_rows))
    if missing_series:
        raise BuildError(
            f"Selected series missing from {FROZEN_MANIFEST_FILE}: "
            f"{len(missing_series)} (sample {missing_series[:5]})"
        )
    if v2_direct_manifest_ids != selected_ids:
        only_manifest = sorted(v2_direct_manifest_ids - selected_ids)
        only_direct = sorted(selected_ids - v2_direct_manifest_ids)
        raise BuildError(
            f"Manifest v2_direct=1 set does not match {FROZEN_DIRECT_FILE} series set: "
            f"only_in_manifest={len(only_manifest)} (sample {only_manifest[:5]}), "
            f"only_in_direct={len(only_direct)} (sample {only_direct[:5]})"
        )

    accessions: set[str] = set()
    congeneric_series_ids: set[str] = set()
    xray_pdbs: set[str] = set()
    xray_pdb_chains: set[tuple[str, str]] = set()
    doi_blanks = 0
    url_counts = Counter()
    endpoint_series_counts = Counter()

    for sid, mrow in selected_rows.items():
        if mrow["source"] != "chembl37":
            raise BuildError(
                f"Manifest series {sid} has source={mrow['source']!r}, expected 'chembl37'"
            )
        if not parse_bool_flag(mrow["v2_direct"], f"manifest {sid} v2_direct"):
            raise BuildError(f"Manifest series {sid} does not have v2_direct=1")

        endpoint = mrow["endpoint"]
        if endpoint not in ALLOWED_ENDPOINTS:
            raise BuildError(f"Manifest series {sid} has invalid endpoint={endpoint!r}")
        endpoint_series_counts[endpoint] += 1

        acc = mrow["accession"].strip()
        if not acc:
            raise BuildError(f"Manifest series {sid} has blank accession")
        accessions.add(acc)

        if not mrow["document"].strip():
            raise BuildError(f"Manifest series {sid} has blank document")
        if not mrow["assay_url"].strip():
            raise BuildError(f"Manifest series {sid} has blank assay_url")
        url_counts["document"] += 1
        url_counts["assay_url"] += 1
        if mrow["source_url"].strip():
            url_counts["source_url"] += 1
        if mrow["doi"].strip() == "":
            doi_blanks += 1

        if mrow["xray_pdb"].strip():
            xray_pdbs.add(mrow["xray_pdb"].strip())
            if mrow["author_chain"].strip():
                xray_pdb_chains.add((mrow["xray_pdb"].strip(), mrow["author_chain"].strip()))

        series_pairs = pairs_by_series[sid]
        for pair in series_pairs:
            if pair.endpoint != endpoint:
                raise BuildError(
                    f"Endpoint mismatch for series {sid}, key {pair.inchi_key}: "
                    f"direct={pair.endpoint!r}, manifest={endpoint!r}"
                )

        manifest_n = parse_strict_int(mrow["n"], f"manifest {sid} n")
        if manifest_n != len(series_pairs):
            raise BuildError(
                f"Series {sid} n mismatch: manifest n={manifest_n}, "
                f"direct pairs={len(series_pairs)}"
            )

        manifest_levels = parse_strict_int(mrow["levels"], f"manifest {sid} levels")
        distinct_pks = len({p.median_pK_float for p in series_pairs})
        if manifest_levels < 3 or distinct_pks < 3:
            raise BuildError(
                f"Series {sid} violates >=3 distinct values requirement: "
                f"manifest levels={manifest_levels}, distinct median_pK={distinct_pks}"
            )
        if manifest_levels != distinct_pks:
            raise BuildError(
                f"Series {sid} levels mismatch: manifest levels={manifest_levels}, "
                f"distinct median_pK={distinct_pks}"
            )

        if parse_bool_flag(mrow["congeneric"], f"manifest {sid} congeneric"):
            congeneric_series_ids.add(sid)

    if len(accessions) != EXPECTED_TOTAL_ACCESSIONS:
        raise BuildError(
            f"Expected {EXPECTED_TOTAL_ACCESSIONS} unique UniProt accessions, "
            f"got {len(accessions)}"
        )
    if doi_blanks != EXPECTED_DOI_BLANKS:
        raise BuildError(
            f"Expected {EXPECTED_DOI_BLANKS} blank DOI rows in selected manifest, "
            f"got {doi_blanks}"
        )

    congeneric_pairs = 0
    congeneric_ligands: set[str] = set()
    for sid in congeneric_series_ids:
        spairs = pairs_by_series[sid]
        congeneric_pairs += len(spairs)
        for pair in spairs:
            congeneric_ligands.add(pair.inchi_key)

    if len(congeneric_series_ids) != EXPECTED_CONGENERIC_SERIES:
        raise BuildError(
            f"Expected {EXPECTED_CONGENERIC_SERIES} congeneric series, "
            f"got {len(congeneric_series_ids)}"
        )
    if congeneric_pairs != EXPECTED_CONGENERIC_PAIRS:
        raise BuildError(
            f"Expected {EXPECTED_CONGENERIC_PAIRS} congeneric pairs, "
            f"got {congeneric_pairs}"
        )
    if len(congeneric_ligands) != EXPECTED_CONGENERIC_LIGANDS:
        raise BuildError(
            f"Expected {EXPECTED_CONGENERIC_LIGANDS} congeneric unique InChIKeys, "
            f"got {len(congeneric_ligands)}"
        )

    manifest_stats = {
        "total_manifest_rows_read": total_manifest_rows,
        "selected_series": len(selected_rows),
        "unique_accessions": len(accessions),
        "doi_blanks": doi_blanks,
        "doi_present": len(selected_rows) - doi_blanks,
        "url_populated_counts": dict(url_counts),
        "endpoint_series_counts": dict(endpoint_series_counts),
        "congeneric": {
            "series": len(congeneric_series_ids),
            "pairs": congeneric_pairs,
            "ligands": len(congeneric_ligands),
        },
        "xray_unique_pdbs": len(xray_pdbs),
        "xray_unique_pdb_chains": len(xray_pdb_chains),
    }
    return header, selected_rows, manifest_stats


def load_exceptions(path: Path) -> tuple[set[tuple[str, str]], int]:
    excluded: set[tuple[str, str]] = set()
    rows_read = 0
    with open_csv_text(path) as fh:
        header, rows = iter_csv_rows(fh, path.name)
        i_key = resolve_column(
            header,
            ("source_inchi_key", "inchi_key", "inchikey"),
            "source_inchi_key",
            path.name,
        )
        i_smiles = resolve_column(
            header,
            ("source_smiles", "smiles", "verified_source_smiles"),
            "source_smiles",
            path.name,
        )
        for line_no, row in rows:
            rows_read += 1
            key = row[i_key]
            smiles = row[i_smiles]
            if not key.strip() and not smiles.strip():
                raise BuildError(
                    f"Empty exclusion entry in {path.name} row {line_no}"
                )
            excluded.add((key, smiles))
    return excluded, rows_read


def find_zip_member(zf: zipfile.ZipFile, target_basename: str) -> str:
    candidates: list[str] = []
    gz_candidates: list[str] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        posix = info.filename.replace("\\", "/")
        parts = [p for p in posix.split("/") if p]
        if not parts or "__MACOSX" in parts:
            continue
        bname = parts[-1]
        if bname == target_basename:
            candidates.append(info.filename)
        elif bname == f"{target_basename}.gz":
            gz_candidates.append(info.filename)
    matches = candidates if candidates else gz_candidates
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise BuildError(f"Archive is missing required member {target_basename!r}")
    raise BuildError(
        f"Archive has multiple ambiguous members for {target_basename!r}: {matches}"
    )


def open_zip_csv_text(zf: zipfile.ZipFile, member: str) -> io.TextIOBase:
    raw = zf.open(member, "r")
    if member.lower().endswith(".gz"):
        gz = gzip.GzipFile(fileobj=raw, mode="rb")
        return io.TextIOWrapper(gz, encoding="utf-8-sig", newline="")
    return io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")


def load_archive_series(
    zf: zipfile.ZipFile,
    member: str,
    selected_manifest: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    selected_ids = set(selected_manifest)
    archive_rows: dict[str, dict[str, str]] = {}
    status_counts: dict[str, Counter[str]] = {
        col: Counter() for col in CONDITION_STATUS_COLUMNS
    }
    filled_unreviewed: Counter[str] = Counter()
    pdb_url_populated = 0

    with open_zip_csv_text(zf, member) as fh:
        header, rows = iter_csv_rows(fh, normalize_basename(member))
        required = ("series_id",) + ARCHIVE_SERIES_EXTRA_COLUMNS
        idx = require_columns(header, required, normalize_basename(member))
        i_series = idx["series_id"]
        i_source = idx.get("source")
        i_endpoint = idx.get("endpoint")
        extra_indices = [(col, idx[col]) for col in ARCHIVE_SERIES_EXTRA_COLUMNS]

        for line_no, row in rows:
            sid = row[i_series]
            if sid not in selected_ids:
                continue
            if sid in archive_rows:
                raise BuildError(
                    f"Duplicate selected series_id {sid} in archive {normalize_basename(member)} "
                    f"(row {line_no})"
                )

            manifest_row = selected_manifest[sid]
            if i_source is not None and row[i_source] != "chembl37":
                raise BuildError(
                    f"Archive series {sid} has source={row[i_source]!r}, expected 'chembl37'"
                )
            if i_endpoint is not None and row[i_endpoint] != manifest_row["endpoint"]:
                raise BuildError(
                    f"Archive series {sid} endpoint={row[i_endpoint]!r} does not match "
                    f"manifest endpoint={manifest_row['endpoint']!r}"
                )

            extracted = {col: row[col_idx] for col, col_idx in extra_indices}
            if extracted["assay_type"] != "B":
                raise BuildError(
                    f"Archive series {sid} has assay_type={extracted['assay_type']!r}, expected 'B'"
                )
            if extracted["relationship_type"] != "D":
                raise BuildError(
                    f"Archive series {sid} has relationship_type="
                    f"{extracted['relationship_type']!r}, expected 'D'"
                )
            conf = parse_strict_int(
                extracted["confidence_score"], f"archive series {sid} confidence_score"
            )
            if conf != 9:
                raise BuildError(
                    f"Archive series {sid} has confidence_score={extracted['confidence_score']!r}, "
                    "expected 9"
                )

            if extracted["pdb_url"].strip():
                pdb_url_populated += 1

            for status_col in CONDITION_STATUS_COLUMNS:
                if extracted[status_col].strip() == "":
                    extracted[status_col] = "unreviewed"
                    filled_unreviewed[status_col] += 1
                status_counts[status_col][extracted[status_col]] += 1

            archive_rows[sid] = extracted

    missing = sorted(selected_ids - set(archive_rows))
    if missing:
        raise BuildError(
            f"Selected series missing from archive {normalize_basename(member)}: "
            f"{len(missing)} (sample {missing[:5]})"
        )

    stats = {
        "pdb_url_populated": pdb_url_populated,
        "status_counts": {col: dict(cnt) for col, cnt in status_counts.items()},
        "filled_unreviewed_counts": {
            col: int(filled_unreviewed[col]) for col in CONDITION_STATUS_COLUMNS
        },
    }
    return archive_rows, stats


def load_and_verify_measurements(
    zf: zipfile.ZipFile,
    member: str,
    pair_by_key: Mapping[tuple[str, str], PairRecord],
    excluded_pairs: set[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, ...]], dict[str, Any]]:
    member_name = normalize_basename(member)
    valid_rows: list[tuple[str, ...]] = []
    pks_by_pair: dict[tuple[str, str], list[float]] = defaultdict(list)

    scanned = 0
    skipped_non_chembl37 = 0
    skipped_unselected = 0
    excluded_by_exceptions = 0

    with open_zip_csv_text(zf, member) as fh:
        header, rows = iter_csv_rows(fh, member_name)
        idx = require_columns(header, ARCHIVE_MEASUREMENT_REQUIRED_COLUMNS, member_name)
        i_series = idx["series_id"]
        i_source = idx["source"]
        i_activity = idx["activity_id"]
        i_key = idx["inchi_key"]
        i_smiles = idx["smiles"]
        i_endpoint = idx["endpoint"]
        i_source_nm = idx["source_value_nM"]
        i_relation = idx["relation"]

        for line_no, row in rows:
            scanned += 1
            if row[i_source] != "chembl37":
                skipped_non_chembl37 += 1
                continue

            pair_key = (row[i_series], row[i_key])
            pair = pair_by_key.get(pair_key)
            if pair is None:
                skipped_unselected += 1
                continue

            smiles = row[i_smiles]
            if (row[i_key], smiles) in excluded_pairs:
                excluded_by_exceptions += 1
                continue

            if not smiles.strip():
                raise BuildError(
                    f"Blank smiles in archive {member_name} row {line_no} for selected "
                    f"chembl37 pair {pair_key} (activity_id={row[i_activity]!r})"
                )

            relation = row[i_relation]
            if relation != "=":
                raise BuildError(
                    f"Archive {member_name} row {line_no} for selected chembl37 pair "
                    f"{pair_key} (activity_id={row[i_activity]!r}) has non-equality "
                    f"relation={relation!r}; only exact '=' is accepted (blank or "
                    "non-'=' relations are rejected)"
                )

            endpoint = row[i_endpoint]
            if endpoint != pair.endpoint:
                raise BuildError(
                    f"Endpoint mismatch in archive {member_name} row {line_no} for pair "
                    f"{pair_key} (activity_id={row[i_activity]!r}): measurement "
                    f"endpoint={endpoint!r}, expected {pair.endpoint!r}"
                )

            source_nm = parse_finite_positive_float(
                row[i_source_nm],
                f"archive {member_name} row {line_no} pair {pair_key} "
                f"(activity_id={row[i_activity]!r}) source_value_nM",
            )
            pks_by_pair[pair_key].append(9.0 - math.log10(source_nm))
            valid_rows.append(tuple(row))

    missing_pairs: list[tuple[str, str]] = []
    median_failures: list[str] = []
    max_abs_diff = 0.0

    for pair_key, pair in pair_by_key.items():
        pks = pks_by_pair.get(pair_key)
        if not pks:
            missing_pairs.append(pair_key)
            continue
        computed_median = statistics.median(pks)
        diff = abs(computed_median - pair.median_pK_float)
        if diff > max_abs_diff:
            max_abs_diff = diff
        if diff > MEDIAN_PK_TOLERANCE:
            if len(median_failures) < 5:
                median_failures.append(
                    f"{pair_key}: supplied={pair.median_pK_raw}, "
                    f"computed={computed_median:.12g}, diff={diff:.3e}, n={len(pks)}"
                )
            else:
                median_failures.append("")

    if missing_pairs:
        raise BuildError(
            f"{len(missing_pairs)} selected (series_id, inchi_key) pairs have no valid "
            f"chembl37 raw measurements (sample {missing_pairs[:5]})"
        )
    if median_failures:
        samples = [msg for msg in median_failures if msg]
        raise BuildError(
            f"{len(median_failures)} pairs failed median(9-log10(source_value_nM)) check "
            f"within {MEDIAN_PK_TOLERANCE:g}; samples: {'; '.join(samples)}"
        )

    valid_rows.sort(key=lambda r: (r[i_series], r[i_key], r[i_activity], r))

    stats = {
        "archive_measurement_rows_scanned": scanned,
        "archive_measurement_rows_non_chembl37_skipped": skipped_non_chembl37,
        "archive_measurement_rows_unselected_skipped": skipped_unselected,
        "archive_measurement_rows_excluded_by_exceptions": excluded_by_exceptions,
        "archive_measurement_rows_retained": len(valid_rows),
        "max_abs_median_pk_diff": max_abs_diff,
    }
    return header, valid_rows, stats


def write_reproducible_gzip_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Sequence[str]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("xb") as raw_fh:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_fh,
            compresslevel=9,
            mtime=0,
        ) as gz_fh:
            with io.TextIOWrapper(gz_fh, encoding="utf-8", newline="") as text_fh:
                writer = csv.writer(text_fh, lineterminator="\n")
                writer.writerow(fieldnames)
                for row in rows:
                    writer.writerow(row)
                    count += 1
    return count


def write_plain_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Sequence[str]],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(fieldnames)
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def write_json_file(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with path.open("xb") as fh:
        fh.write(content.encode("utf-8"))


def build_dataset(
    filters_dir: Path,
    archive_path: Path,
    exceptions_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    if not filters_dir.is_dir():
        raise BuildError("Provided --filters path is not an existing directory")
    if not archive_path.is_file():
        raise BuildError("Provided --archive path is not an existing file")
    if not exceptions_path.is_file():
        raise BuildError("Provided --exceptions path is not an existing file")

    check_staging_dir(out_dir)

    input_fingerprints = verify_frozen_inputs(filters_dir)

    archive_sha, archive_bytes = sha256_file(archive_path)
    exceptions_sha, exceptions_bytes = sha256_file(exceptions_path)

    pairs, pair_by_key, smiles_by_key, pairs_by_series, h2l_from_series = (
        load_direct_pairs(filters_dir / FROZEN_DIRECT_FILE)
    )
    h2l_from_file = load_hit_to_lead_ligands(filters_dir / FROZEN_H2L_FILE)
    compare_hit_to_lead_subset(h2l_from_series, h2l_from_file)

    manifest_header, selected_manifest, manifest_stats = load_and_validate_manifest(
        filters_dir / FROZEN_MANIFEST_FILE,
        pairs_by_series,
    )

    excluded_pairs, exclusion_rows_read = load_exceptions(exceptions_path)
    excluded_verified = [
        k for k, smi in smiles_by_key.items() if (k, smi) in excluded_pairs
    ]
    if excluded_verified:
        raise BuildError(
            f"{len(excluded_verified)} verified (inchi_key, verified_source_smiles) pairs "
            f"appear in exceptions CSV (sample {excluded_verified[:5]})"
        )

    try:
        zf_ctx = zipfile.ZipFile(archive_path, "r")
    except zipfile.BadZipFile as exc:
        raise BuildError(f"Invalid ZIP archive {archive_path.name}: {exc}") from exc

    with zf_ctx as zf:
        series_member = find_zip_member(zf, "series.csv")
        meas_member = find_zip_member(zf, "measurements.csv")
        series_member_sha, series_member_bytes = sha256_zip_member(zf, series_member)
        meas_member_sha, meas_member_bytes = sha256_zip_member(zf, meas_member)

        archive_series_extras, archive_series_stats = load_archive_series(
            zf, series_member, selected_manifest
        )
        meas_header, valid_measurements, meas_stats = load_and_verify_measurements(
            zf, meas_member, pair_by_key, excluded_pairs
        )

    # Assemble deterministic output tables in memory-efficient iterables.
    sorted_keys = sorted(smiles_by_key)
    h2l_key_set = set(h2l_from_file)
    ligand_rows = (
        (key, smiles_by_key[key], "1" if key in h2l_key_set else "0")
        for key in sorted_keys
    )

    sorted_pairs = sorted(pairs, key=lambda p: (p.series_id, p.inchi_key))
    affinity_rows = (
        (p.series_id, p.inchi_key, p.endpoint, p.median_pK_raw, p.hit_to_lead_raw)
        for p in sorted_pairs
    )
    template_rows = ((p.series_id, p.inchi_key, "") for p in sorted_pairs)

    extra_cols_to_append = [
        col for col in ARCHIVE_SERIES_EXTRA_COLUMNS if col not in manifest_header
    ]
    overlap_cols = [
        col for col in ARCHIVE_SERIES_EXTRA_COLUMNS if col in manifest_header
    ]
    for sid in selected_manifest:
        for col in overlap_cols:
            if selected_manifest[sid][col] != archive_series_extras[sid][col]:
                raise BuildError(
                    f"Overlapping series column {col!r} disagrees for {sid}: "
                    f"manifest={selected_manifest[sid][col]!r} vs "
                    f"archive={archive_series_extras[sid][col]!r}"
                )
    public_manifest_cols = [
        col for col in PUBLIC_SERIES_MANIFEST_COLUMNS if col in manifest_header
    ]
    series_out_header = []
    for col in public_manifest_cols:
        series_out_header.append(col)
        if col == "spans_100_fold":
            series_out_header.append("small_descriptive")
    series_out_header.extend(extra_cols_to_append)
    sorted_series_ids = sorted(selected_manifest)

    def _build_series_row(sid: str) -> tuple[str, ...]:
        m_row = selected_manifest[sid]
        a_row = archive_series_extras[sid]
        n_val = int(m_row["n"])
        small_flag = "1" if 5 <= n_val <= 9 else "0"
        out: list[str] = []
        for col in series_out_header:
            if col == "small_descriptive":
                out.append(small_flag)
            elif col in m_row:
                out.append(m_row[col])
            else:
                out.append(a_row[col])
        return tuple(out)

    series_rows = (_build_series_row(sid) for sid in sorted_series_ids)

    meas_keep_idx = [
        meas_header.index(col)
        for col in ARCHIVE_MEASUREMENT_REQUIRED_COLUMNS
        if col in meas_header
    ]
    meas_out_header = [meas_header[i] for i in meas_keep_idx]
    meas_out_rows = (
        tuple(row[i] for i in meas_keep_idx) for row in valid_measurements
    )

    # Write staged outputs only after all validations pass.
    out_dir.mkdir(parents=True, exist_ok=True)
    n_ligands = write_reproducible_gzip_csv(
        out_dir / "data" / "ligands.csv.gz",
        ("inchi_key", "smiles", "in_hit_to_lead"),
        ligand_rows,
    )
    n_affinities = write_reproducible_gzip_csv(
        out_dir / "data" / "affinities.csv.gz",
        ("series_id", "inchi_key", "endpoint", "median_pK", "hit_to_lead"),
        affinity_rows,
    )
    n_series = write_reproducible_gzip_csv(
        out_dir / "data" / "series.csv.gz",
        series_out_header,
        series_rows,
    )
    n_measurements = write_reproducible_gzip_csv(
        out_dir / "data" / "measurements.csv.gz",
        meas_out_header,
        meas_out_rows,
    )
    n_template = write_plain_csv(
        out_dir / "prediction-template.csv",
        ("series_id", "inchi_key", "score"),
        template_rows,
    )

    endpoint_pair_counts = Counter(p.endpoint for p in sorted_pairs)
    h2l_pair_rows = [p for p in sorted_pairs if p.hit_to_lead_bool]
    h2l_series_ids = {p.series_id for p in h2l_pair_rows}

    provenance: dict[str, Any] = {
        "inputs": {
            "filters": input_fingerprints,
            "archive": {
                "basename": archive_path.name,
                "sha256": archive_sha,
                "bytes": archive_bytes,
                "members": {
                    "series": {
                        "basename": normalize_basename(series_member),
                        "sha256": series_member_sha,
                        "bytes": series_member_bytes,
                    },
                    "measurements": {
                        "basename": normalize_basename(meas_member),
                        "sha256": meas_member_sha,
                        "bytes": meas_member_bytes,
                    },
                },
            },
            "exceptions": {
                "basename": exceptions_path.name,
                "sha256": exceptions_sha,
                "bytes": exceptions_bytes,
            },
        },
        "outputs": {
            "data/ligands.csv.gz": {"rows": n_ligands},
            "data/affinities.csv.gz": {"rows": n_affinities},
            "data/series.csv.gz": {"rows": n_series},
            "data/measurements.csv.gz": {"rows": n_measurements},
            "prediction-template.csv": {"rows": n_template},
        },
        "counts": {
            "ligands": n_ligands,
            "series": n_series,
            "accessions": manifest_stats["unique_accessions"],
            "pairs": n_affinities,
            "measurements": n_measurements,
            "prediction_template_rows": n_template,
            "congeneric": manifest_stats["congeneric"],
            "hit_to_lead": {
                "ligands": len(h2l_key_set),
                "series": len(h2l_series_ids),
                "pairs": len(h2l_pair_rows),
            },
            "endpoints": {
                "series": manifest_stats["endpoint_series_counts"],
                "pairs": dict(endpoint_pair_counts),
            },
            "doi_blanks": manifest_stats["doi_blanks"],
            "doi_present": manifest_stats["doi_present"],
            "url_populated": {
                **manifest_stats["url_populated_counts"],
                "pdb_url": archive_series_stats["pdb_url_populated"],
            },
            "manifest_rows_read": manifest_stats["total_manifest_rows_read"],
            "exceptions": {
                "rows_read": exclusion_rows_read,
                "unique_pairs": len(excluded_pairs),
            },
            "measurements_filter": {
                "scanned": meas_stats["archive_measurement_rows_scanned"],
                "skipped_non_chembl37": meas_stats[
                    "archive_measurement_rows_non_chembl37_skipped"
                ],
                "skipped_unselected": meas_stats[
                    "archive_measurement_rows_unselected_skipped"
                ],
                "excluded_by_exceptions": meas_stats[
                    "archive_measurement_rows_excluded_by_exceptions"
                ],
                "retained": meas_stats["archive_measurement_rows_retained"],
            },
        },
        "xray_witness": {
            "accepted_as_reported": True,
            "structural_readiness_verified": False,
            "unique_pdbs": manifest_stats["xray_unique_pdbs"],
            "unique_pdb_chains": manifest_stats["xray_unique_pdb_chains"],
            "reported_reference_unique_pdbs": REPORTED_XRAY_PDBS,
            "reported_reference_unique_pdb_chains": REPORTED_XRAY_PDB_CHAINS,
            "pdb_counts_enforced": False,
            "condition_status_counts": archive_series_stats["status_counts"],
            "condition_blank_marked_unreviewed": archive_series_stats[
                "filled_unreviewed_counts"
            ],
        },
        "verification": {
            "frozen_sha256_checked": list(REQUIRED_VERIFIED_FILES),
            "hit_to_lead_subset_exact_match": True,
            "all_series_chembl37_v2_direct_BD9": True,
            "all_series_n_and_levels_ge_3_matched": True,
            "unambiguous_series_inchi_key_pairs": True,
            "repeated_inchi_key_identical_smiles": True,
            "manifest_archive_measurement_endpoints_matched": True,
            "strict_relation_required": "=",
            "median_pk_tolerance": MEDIAN_PK_TOLERANCE,
            "max_abs_median_pk_diff": meas_stats["max_abs_median_pk_diff"],
        },
    }

    write_json_file(out_dir / "provenance" / "build.json", provenance)
    return provenance


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build reproducible gzip UTF-8 CSV benchmark tables and provenance from "
            "frozen filter outputs, raw archive ZIP, and exceptions CSV into a clean "
            "staging directory."
        )
    )
    parser.add_argument(
        "--filters",
        type=Path,
        required=True,
        help="Directory containing verification.json and frozen v2-*.csv.gz files.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="ZIP archive containing series.csv and measurements.csv.",
    )
    parser.add_argument(
        "--exceptions",
        type=Path,
        required=True,
        help="CSV listing invalid (source_inchi_key, source_smiles) pairs to exclude.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Clean staging output directory (preexisting own output files are rejected).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    csv.field_size_limit(CSV_FIELD_LIMIT)
    args = parse_args(argv)
    try:
        provenance = build_dataset(
            filters_dir=args.filters,
            archive_path=args.archive,
            exceptions_path=args.exceptions,
            out_dir=args.out,
        )
    except BuildError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    counts = provenance["counts"]
    print(
        "Build succeeded: "
        f"ligands={counts['ligands']}, "
        f"series={counts['series']}, "
        f"accessions={counts['accessions']}, "
        f"pairs={counts['pairs']}, "
        f"measurements={counts['measurements']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
