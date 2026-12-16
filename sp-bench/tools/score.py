#!/usr/bin/env python3
"""Offline stdlib-only affinity ranking scorer for SP_Bench.

Evaluates within-series Pearson r, tie-adjusted midrank Spearman rho, and
tie-adjusted Kendall tau-b against frozen benchmark reference tables
(default: <repo_root>/data/affinities.csv.gz and optional data/series.csv.gz).
Python >= 3.9 standard library only; no external dependencies or calibration.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
import statistics
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, TextIO, Tuple

SCHEMA_VERSION = "1.1"
DEFAULT_REFERENCE = (
    Path(__file__).resolve().parents[1] / "data" / "affinities.csv.gz"
)
DEFAULT_SERIES_METADATA = (
    Path(__file__).resolve().parents[1] / "data" / "series.csv.gz"
)
REQUIRED_REFERENCE_COLUMNS: Tuple[str, ...] = (
    "series_id",
    "inchi_key",
    "endpoint",
    "median_pK",
    "hit_to_lead",
)
EXPECTED_PREDICTION_HEADER: List[str] = ["series_id", "inchi_key", "score"]
SERIES_CSV_COLUMNS: List[str] = [
    "series_id",
    "accession",
    "endpoint",
    "hit_to_lead",
    "spans_100_fold",
    "small_descriptive",
    "experimental_3d_ligand_count",
    "attribution_tier",
    "laboratory",
    "n_expected",
    "n_scored",
    "coverage",
    "complete",
    "evaluable",
    "status",
    "pearson",
    "spearman",
    "kendall_tau_b",
]


class ScoreError(Exception):
    """Raised when input files, schemas, values, or output paths are invalid."""


@dataclass(frozen=True)
class SeriesMetadata:
    accession: str
    spans_100_fold: Optional[int]
    small_descriptive: Optional[int]
    experimental_3d_ligand_count: Optional[int]
    attribution_tier: Optional[str] = None
    laboratory: Optional[str] = None


@dataclass(frozen=True)
class ReferenceSeries:
    series_id: str
    endpoint: str
    hit_to_lead: int
    ligands: Tuple[Tuple[str, float], ...]
    accession: Optional[str] = None
    spans_100_fold: Optional[int] = None
    small_descriptive: int = 0
    experimental_3d_ligand_count: Optional[int] = None
    attribution_tier: Optional[str] = None
    laboratory: Optional[str] = None


@dataclass(frozen=True)
class PredictionData:
    scores: Dict[Tuple[str, str], float]
    n_rows_read: int
    n_rows_scored: int
    n_rows_blank: int


@dataclass(frozen=True)
class SeriesResult:
    series_id: str
    accession: Optional[str]
    endpoint: str
    hit_to_lead: int
    spans_100_fold: Optional[int]
    small_descriptive: int
    experimental_3d_ligand_count: Optional[int]
    attribution_tier: Optional[str]
    laboratory: Optional[str]
    n_expected: int
    n_scored: int
    coverage: float
    complete: bool
    evaluable: bool
    status: str
    pearson: Optional[float]
    spearman: Optional[float]
    kendall_tau_b: Optional[float]


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
        return True
    except ValueError:
        return False


def open_text_maybe_gzip(path: Path) -> TextIO:
    """Open plain UTF-8 or gzipped UTF-8 CSV, transparently stripping UTF-8 BOM."""
    if not path.exists():
        raise ScoreError(f"File not found: {path}")
    if not path.is_file():
        raise ScoreError(f"Path is not a regular file: {path}")

    try:
        with path.open("rb") as raw_fh:
            magic = raw_fh.read(2)
    except OSError as exc:
        raise ScoreError(f"Unable to read file {path}: {exc}") from exc

    use_gzip = (magic == b"\x1f\x8b") or (path.suffix.lower() == ".gz")
    if use_gzip:
        if magic != b"\x1f\x8b":
            raise ScoreError(f"File has .gz extension but is not valid gzip: {path}")
        try:
            return gzip.open(path, mode="rt", encoding="utf-8-sig", newline="")
        except (OSError, EOFError, zlib.error) as exc:
            raise ScoreError(f"Unable to open gzip file {path}: {exc}") from exc

    try:
        return path.open(mode="r", encoding="utf-8-sig", newline="")
    except OSError as exc:
        raise ScoreError(f"Unable to open file {path}: {exc}") from exc


def parse_finite_float(raw: str, context: str) -> float:
    """Parse a strict finite float, rejecting blanks, underscores, NaN, and Inf."""
    text = raw.strip()
    if not text or "_" in text:
        raise ScoreError(f"{context}: invalid numeric value {raw!r}")
    try:
        value = float(text)
    except ValueError as exc:
        raise ScoreError(f"{context}: non-numeric value {raw!r}") from exc
    if not math.isfinite(value):
        raise ScoreError(f"{context}: non-finite numeric value {raw!r}")
    return _normalize_zero(value)


def _parse_optional_flag(raw: Optional[str], context: str) -> Optional[int]:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    if text not in ("0", "1"):
        raise ScoreError(f"{context}: flag must be 0 or 1, got {raw!r}")
    return int(text)


def _parse_optional_nonneg_int(raw: Optional[str], context: str) -> Optional[int]:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise ScoreError(f"{context}: invalid integer {raw!r}") from exc
    if value < 0:
        raise ScoreError(f"{context}: negative integer {raw!r}")
    return value


def load_series_metadata(path: Path) -> Dict[str, SeriesMetadata]:
    """Load optional per-series metadata for target-balanced and stratified summaries."""
    metadata: Dict[str, SeriesMetadata] = {}
    try:
        with open_text_maybe_gzip(path) as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ScoreError(f"Series metadata file {path} is empty (missing header)")
            if "series_id" not in reader.fieldnames or "accession" not in reader.fieldnames:
                raise ScoreError(
                    f"Series metadata file {path}:1: requires 'series_id' and 'accession' columns"
                )
            for line_no, row in enumerate(reader, start=2):
                sid = (row.get("series_id") or "").strip()
                acc = (row.get("accession") or "").strip()
                if not sid or not acc:
                    raise ScoreError(
                        f"Series metadata file {path}:{line_no}: empty series_id or accession"
                    )
                if sid in metadata:
                    raise ScoreError(
                        f"Series metadata file {path}:{line_no}: duplicate series_id {sid!r}"
                    )
                metadata[sid] = SeriesMetadata(
                    accession=acc,
                    spans_100_fold=_parse_optional_flag(
                        row.get("spans_100_fold"),
                        f"Series metadata {path}:{line_no} spans_100_fold",
                    ),
                    small_descriptive=_parse_optional_flag(
                        row.get("small_descriptive"),
                        f"Series metadata {path}:{line_no} small_descriptive",
                    ),
                    experimental_3d_ligand_count=_parse_optional_nonneg_int(
                        row.get("experimental_3d_ligand_count"),
                        f"Series metadata {path}:{line_no} experimental_3d_ligand_count",
                    ),
                    attribution_tier=(row.get("attribution_tier") or "").strip() or None,
                    laboratory=(row.get("laboratory") or "").strip() or None,
                )
    except (OSError, EOFError, zlib.error, UnicodeDecodeError, csv.Error) as exc:
        raise ScoreError(f"Failed reading series metadata file {path}: {exc}") from exc
    return metadata


def load_reference(
    path: Path,
    series_metadata: Optional[Dict[str, SeriesMetadata]] = None,
) -> Tuple[List[ReferenceSeries], Set[Tuple[str, str]]]:
    """Load and validate frozen reference affinities sorted by series_id, inchi_key."""
    series_meta: Dict[str, Tuple[str, int]] = {}
    series_ligands: Dict[str, List[Tuple[str, float]]] = {}
    seen_pairs: Dict[Tuple[str, str], int] = {}

    try:
        with open_text_maybe_gzip(path) as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                raise ScoreError(f"Reference file {path} is empty (missing header)")
            if len(set(header)) != len(header):
                raise ScoreError(
                    f"Reference file {path}:1: duplicate column names in header {header!r}"
                )
            missing_cols = [
                col for col in REQUIRED_REFERENCE_COLUMNS if col not in header
            ]
            if missing_cols:
                raise ScoreError(
                    f"Reference file {path}:1: missing required columns {missing_cols!r}; "
                    f"found {header!r}"
                )

            idx_series = header.index("series_id")
            idx_inchi = header.index("inchi_key")
            idx_endpoint = header.index("endpoint")
            idx_pk = header.index("median_pK")
            idx_htl = header.index("hit_to_lead")
            expected_len = len(header)

            for line_no, row in enumerate(reader, start=2):
                if len(row) != expected_len:
                    raise ScoreError(
                        f"Reference file {path}:{line_no}: expected {expected_len} columns, "
                        f"got {len(row)}"
                    )
                series_id = row[idx_series]
                inchi_key = row[idx_inchi]
                endpoint = row[idx_endpoint].strip()
                pk_raw = row[idx_pk]
                htl_raw = row[idx_htl].strip()

                if not series_id or not inchi_key:
                    raise ScoreError(
                        f"Reference file {path}:{line_no}: empty series_id or inchi_key"
                    )
                if not endpoint:
                    raise ScoreError(
                        f"Reference file {path}:{line_no}: empty endpoint for "
                        f"series_id={series_id!r}"
                    )
                if htl_raw not in ("0", "1"):
                    raise ScoreError(
                        f"Reference file {path}:{line_no}: hit_to_lead must be 0 or 1, "
                        f"got {row[idx_htl]!r} for pair ({series_id!r}, {inchi_key!r})"
                    )
                hit_to_lead = int(htl_raw)
                median_pk = parse_finite_float(
                    pk_raw,
                    f"Reference file {path}:{line_no} pair=({series_id!r}, {inchi_key!r})",
                )

                pair = (series_id, inchi_key)
                if pair in seen_pairs:
                    raise ScoreError(
                        f"Reference file {path}:{line_no}: duplicate pair "
                        f"({series_id!r}, {inchi_key!r}), previously at line {seen_pairs[pair]}"
                    )
                seen_pairs[pair] = line_no

                if series_id in series_meta:
                    prev_endpoint, prev_htl = series_meta[series_id]
                    if prev_endpoint != endpoint or prev_htl != hit_to_lead:
                        raise ScoreError(
                            f"Reference file {path}:{line_no}: inconsistent metadata for "
                            f"series_id={series_id!r} (expected endpoint={prev_endpoint!r}, "
                            f"hit_to_lead={prev_htl}; got endpoint={endpoint!r}, "
                            f"hit_to_lead={hit_to_lead})"
                        )
                else:
                    series_meta[series_id] = (endpoint, hit_to_lead)
                    series_ligands[series_id] = []

                series_ligands[series_id].append((inchi_key, median_pk))
    except (OSError, EOFError, zlib.error, UnicodeDecodeError, csv.Error) as exc:
        raise ScoreError(f"Failed reading reference file {path}: {exc}") from exc

    if not seen_pairs:
        raise ScoreError(f"Reference file {path} contains no affinity rows")

    ordered_series: List[ReferenceSeries] = []
    for series_id in sorted(series_ligands):
        endpoint, hit_to_lead = series_meta[series_id]
        ligands_sorted = tuple(sorted(series_ligands[series_id], key=lambda item: item[0]))
        n_ligs = len(ligands_sorted)
        meta = series_metadata.get(series_id) if series_metadata is not None else None
        if series_metadata is not None and meta is None:
            raise ScoreError(
                f"Series metadata is missing series_id={series_id!r} present in reference {path}"
            )
        small_desc = (
            meta.small_descriptive
            if (meta is not None and meta.small_descriptive is not None)
            else (1 if 5 <= n_ligs <= 9 else 0)
        )
        ordered_series.append(
            ReferenceSeries(
                series_id=series_id,
                endpoint=endpoint,
                hit_to_lead=hit_to_lead,
                ligands=ligands_sorted,
                accession=meta.accession if meta is not None else None,
                spans_100_fold=meta.spans_100_fold if meta is not None else None,
                small_descriptive=small_desc,
                experimental_3d_ligand_count=(
                    meta.experimental_3d_ligand_count if meta is not None else None
                ),
                attribution_tier=meta.attribution_tier if meta is not None else None,
                laboratory=meta.laboratory if meta is not None else None,
            )
        )

    return ordered_series, set(seen_pairs.keys())


def load_scope_exclusions(root: Path) -> Set[str]:
    """Load retired series listed in the bundled cohort policy and exclusion manifest."""
    provenance = root / "provenance"
    excluded: Set[str] = set()
    manifest_file = provenance / "active-scope-excluded-series.txt"
    if manifest_file.is_file():
        excluded.update(
            line.strip()
            for line in manifest_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    policy_path = provenance / "source-policy.json"
    if policy_path.is_file():
        policy = json.loads(policy_path.read_bytes())
        for rule in policy.get("scope_exclusions", []) + policy.get("active_scope_exclusions", []):
            rel = rule.get("series_manifest")
            if rel and (provenance / rel).is_file():
                excluded.update(
                    line.strip()
                    for line in (provenance / rel).read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
    return excluded


def load_predictions(
    path: Path,
    valid_pairs: Set[Tuple[str, str]],
    excluded_series: Optional[Set[str]] = None,
) -> PredictionData:
    """Load and strictly validate predictions CSV (series_id,inchi_key,score)."""
    scores: Dict[Tuple[str, str], float] = {}
    seen_lines: Dict[Tuple[str, str], int] = {}
    n_rows_read = 0
    n_rows_scored = 0
    n_rows_blank = 0

    try:
        with open_text_maybe_gzip(path) as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                raise ScoreError(f"Predictions file {path} is empty (missing header)")
            if header != EXPECTED_PREDICTION_HEADER:
                raise ScoreError(
                    f"Predictions file {path}:1: malformed header {header!r}; "
                    f"expected exact columns {EXPECTED_PREDICTION_HEADER!r}"
                )

            for line_no, row in enumerate(reader, start=2):
                if len(row) != 3:
                    raise ScoreError(
                        f"Predictions file {path}:{line_no}: expected 3 columns, got {len(row)}"
                    )
                series_id, inchi_key, raw_score = row[0], row[1], row[2]
                if not series_id or not inchi_key:
                    raise ScoreError(
                        f"Predictions file {path}:{line_no}: empty series_id or inchi_key "
                        f"({series_id!r}, {inchi_key!r})"
                    )
                pair = (series_id, inchi_key)
                if excluded_series is not None and series_id in excluded_series:
                    continue
                if pair not in valid_pairs:
                    raise ScoreError(
                        f"Predictions file {path}:{line_no}: unknown (series_id, inchi_key) "
                        f"pair ({series_id!r}, {inchi_key!r})"
                    )
                if pair in seen_lines:
                    raise ScoreError(
                        f"Predictions file {path}:{line_no}: duplicate pair "
                        f"({series_id!r}, {inchi_key!r}), previously at line {seen_lines[pair]}"
                    )
                seen_lines[pair] = line_no
                n_rows_read += 1

                if raw_score.strip() == "":
                    n_rows_blank += 1
                    continue

                score_val = parse_finite_float(
                    raw_score,
                    f"Predictions file {path}:{line_no} pair=({series_id!r}, {inchi_key!r})",
                )
                scores[pair] = score_val
                n_rows_scored += 1
    except (OSError, EOFError, zlib.error, UnicodeDecodeError, csv.Error) as exc:
        raise ScoreError(f"Failed reading predictions file {path}: {exc}") from exc

    return PredictionData(
        scores=scores,
        n_rows_read=n_rows_read,
        n_rows_scored=n_rows_scored,
        n_rows_blank=n_rows_blank,
    )


def _scale_and_center(values: Sequence[float]) -> Optional[List[float]]:
    """Shift by overflow-safe midpoint, rescale to [-1, 1], and center with fsum."""
    n = len(values)
    if n < 2:
        return None
    vmin = min(values)
    vmax = max(values)
    if vmin == vmax:
        return None

    mid = 0.5 * vmin + 0.5 * vmax
    deltas = [v - mid for v in values]
    scale = max(abs(d) for d in deltas)
    if scale == 0.0 or not math.isfinite(scale):
        halved = [0.5 * v for v in values]
        hmin = min(halved)
        hmax = max(halved)
        if hmin == hmax:
            return None
        hmid = 0.5 * hmin + 0.5 * hmax
        deltas = [v - hmid for v in halved]
        scale = max(abs(d) for d in deltas)
        if scale == 0.0 or not math.isfinite(scale):
            return None

    scaled = [d / scale for d in deltas]
    mean_s = math.fsum(scaled) / n
    centered = [s - mean_s for s in scaled]
    return centered


def robust_pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Compute overflow/underflow-safe Pearson r on >=3 finite paired values."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    cx = _scale_and_center(xs)
    cy = _scale_and_center(ys)
    if cx is None or cy is None:
        return None

    ss_x = math.fsum(a * a for a in cx)
    ss_y = math.fsum(b * b for b in cy)
    if ss_x <= 0.0 or ss_y <= 0.0 or not (math.isfinite(ss_x) and math.isfinite(ss_y)):
        return None

    denom = math.sqrt(ss_x) * math.sqrt(ss_y)
    if denom <= 0.0 or not math.isfinite(denom):
        return None

    r = math.fsum(a * b for a, b in zip(cx, cy)) / denom
    if not math.isfinite(r):
        return None
    return _normalize_zero(max(-1.0, min(1.0, r)))


def average_midranks(values: Sequence[float]) -> List[float]:
    """Assign exact 1-based average midranks with tie handling."""
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        vi = values[order[i]]
        while j < n and values[order[j]] == vi:
            j += 1
        midrank = 0.5 * (i + j + 1)
        for k in range(i, j):
            ranks[order[k]] = midrank
        i = j
    return ranks


def robust_spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Compute tie-adjusted Spearman rho as Pearson r on average midranks."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    if min(xs) == max(xs) or min(ys) == max(ys):
        return None
    return robust_pearson(average_midranks(xs), average_midranks(ys))


def robust_kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Compute exact O(n log n) tie-adjusted Kendall tau-b on >=3 finite paired values."""
    n = len(xs)
    if n != len(ys) or n < 3:
        return None
    if min(xs) == max(xs) or min(ys) == max(ys):
        return None

    unique_y = sorted(set(ys))
    m = len(unique_y)
    if m < 2:
        return None
    y_to_rank = {val: idx + 1 for idx, val in enumerate(unique_y)}

    pairs = sorted(zip(xs, ys), key=lambda p: (p[0], p[1]))

    # Fenwick tree (1-indexed) over compressed y ranks [1..m].
    bit = [0] * (m + 1)

    def bit_add(idx: int) -> None:
        while idx <= m:
            bit[idx] += 1
            idx += idx & -idx

    def bit_sum(idx: int) -> int:
        total = 0
        while idx > 0:
            total += bit[idx]
            idx -= idx & -idx
        return total

    concordant = 0
    discordant = 0
    ties_x = 0
    total_prev = 0

    i = 0
    while i < n:
        j = i + 1
        x_val = pairs[i][0]
        while j < n and pairs[j][0] == x_val:
            j += 1
        block_len = j - i
        if block_len > 1:
            ties_x += block_len * (block_len - 1) // 2

        for k in range(i, j):
            ry = y_to_rank[pairs[k][1]]
            less = bit_sum(ry - 1)
            le = bit_sum(ry)
            concordant += less
            discordant += total_prev - le

        for k in range(i, j):
            bit_add(y_to_rank[pairs[k][1]])
        total_prev += block_len
        i = j

    y_counts = Counter(ys)
    ties_y = sum(c * (c - 1) // 2 for c in y_counts.values() if c > 1)
    n0 = n * (n - 1) // 2
    d1 = n0 - ties_x
    d2 = n0 - ties_y
    if d1 <= 0 or d2 <= 0:
        return None

    denom = math.sqrt(d1) * math.sqrt(d2)
    if denom <= 0.0 or not math.isfinite(denom):
        return None

    tau = (concordant - discordant) / denom
    if not math.isfinite(tau):
        return None
    return _normalize_zero(max(-1.0, min(1.0, tau)))


def evaluate_series(
    series: ReferenceSeries,
    pred_scores: Dict[Tuple[str, str], float],
    direction: str,
) -> SeriesResult:
    """Evaluate a single reference series against oriented finite predictions."""
    n_expected = len(series.ligands)
    xs: List[float] = []
    ys: List[float] = []

    for inchi_key, median_pk in series.ligands:
        key = (series.series_id, inchi_key)
        if key in pred_scores:
            raw_val = pred_scores[key]
            oriented = raw_val if direction == "higher" else -raw_val
            xs.append(_normalize_zero(oriented))
            ys.append(median_pk)

    n_scored = len(xs)
    coverage = (n_scored / n_expected) if n_expected > 0 else 0.0
    complete = n_expected > 0 and n_scored == n_expected
    cov_prefix = "complete" if complete else ("empty" if n_scored == 0 else "partial")

    pearson: Optional[float] = None
    spearman: Optional[float] = None
    kendall_tau_b: Optional[float] = None

    if n_scored == 0:
        status = "empty"
    elif n_scored < 3:
        status = f"{cov_prefix}_n_lt_3"
    else:
        const_pred = min(xs) == max(xs)
        const_obs = min(ys) == max(ys)
        if const_pred and const_obs:
            status = f"{cov_prefix}_constant_both"
        elif const_pred:
            status = f"{cov_prefix}_constant_prediction"
        elif const_obs:
            status = f"{cov_prefix}_constant_observed"
        else:
            pearson = robust_pearson(xs, ys)
            spearman = robust_spearman(xs, ys)
            kendall_tau_b = robust_kendall_tau_b(xs, ys)
            if pearson is not None and not math.isfinite(pearson):
                pearson = None
            if spearman is not None and not math.isfinite(spearman):
                spearman = None
            if kendall_tau_b is not None and not math.isfinite(kendall_tau_b):
                kendall_tau_b = None
            if pearson is None or spearman is None or kendall_tau_b is None:
                status = f"{cov_prefix}_undefined"
            else:
                status = cov_prefix

    evaluable = (
        (pearson is not None)
        and (spearman is not None)
        and (kendall_tau_b is not None)
    )
    return SeriesResult(
        series_id=series.series_id,
        accession=series.accession,
        endpoint=series.endpoint,
        hit_to_lead=series.hit_to_lead,
        spans_100_fold=series.spans_100_fold,
        small_descriptive=series.small_descriptive,
        experimental_3d_ligand_count=series.experimental_3d_ligand_count,
        attribution_tier=series.attribution_tier,
        laboratory=series.laboratory,
        n_expected=n_expected,
        n_scored=n_scored,
        coverage=coverage,
        complete=complete,
        evaluable=evaluable,
        status=status,
        pearson=pearson,
        spearman=spearman,
        kendall_tau_b=kendall_tau_b,
    )


def _safe_median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    med = float(statistics.median(values))
    if not math.isfinite(med):
        return None
    return _normalize_zero(med)


def _safe_weighted_mean(weighted_values: Sequence[Tuple[int, float]]) -> Optional[float]:
    if not weighted_values:
        return None
    total_w = math.fsum(w for w, _ in weighted_values)
    if total_w <= 0.0 or not math.isfinite(total_w):
        return None
    mean_val = math.fsum(w * v for w, v in weighted_values) / total_w
    if not math.isfinite(mean_val):
        return None
    return _normalize_zero(max(-1.0, min(1.0, mean_val)))


def _per_target_median(
    rows: Sequence[SeriesResult],
    attr: str,
) -> Optional[float]:
    """Equal-target median: first median across series within each UniProt target, then across targets."""
    by_target: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        if not r.accession:
            return None
        val = getattr(r, attr)
        if val is not None:
            by_target[r.accession].append(val)
    if not by_target:
        return None
    target_medians: List[float] = []
    for acc in sorted(by_target):
        med = _safe_median(by_target[acc])
        if med is not None:
            target_medians.append(med)
    return _safe_median(target_medians)


def summarize_group(rows: Sequence[SeriesResult]) -> Dict[str, Any]:
    """Compute honest aggregates distinguishing complete, partial, evaluable, and per-target summaries."""
    n_series_expected = len(rows)
    complete_rows = [r for r in rows if r.complete]
    partial_rows = [r for r in rows if 0 < r.n_scored < r.n_expected]
    empty_rows = [r for r in rows if r.n_scored == 0]

    eval_complete = [r for r in complete_rows if r.evaluable]
    eval_partial = [r for r in partial_rows if r.evaluable]
    eval_any = [r for r in rows if r.evaluable]
    undef_rows = [r for r in rows if not r.evaluable]
    undef_complete = [r for r in complete_rows if not r.evaluable]
    undef_partial = [r for r in partial_rows if not r.evaluable]

    has_accessions = bool(rows) and all(r.accession is not None for r in rows)
    n_targets_expected: Optional[int] = (
        len({r.accession for r in rows if r.accession}) if has_accessions else None
    )
    n_targets_evaluable_complete: Optional[int] = (
        len({r.accession for r in eval_complete if r.accession}) if has_accessions else None
    )
    n_targets_evaluable_any: Optional[int] = (
        len({r.accession for r in eval_any if r.accession}) if has_accessions else None
    )

    n_ligands_expected = sum(r.n_expected for r in rows)
    n_ligands_scored = sum(r.n_scored for r in rows)
    ligand_coverage: Optional[float] = (
        _normalize_zero(n_ligands_scored / n_ligands_expected)
        if n_ligands_expected > 0
        else None
    )
    complete_series_fraction: Optional[float] = (
        _normalize_zero(len(complete_rows) / n_series_expected)
        if n_series_expected > 0
        else None
    )
    evaluable_complete_series_fraction: Optional[float] = (
        _normalize_zero(len(eval_complete) / n_series_expected)
        if n_series_expected > 0
        else None
    )

    status_counts: Dict[str, int] = {}
    for r in rows:
        status_counts[r.status] = status_counts.get(r.status, 0) + 1

    complete_spearmans = [r.spearman for r in eval_complete if r.spearman is not None]
    complete_pearsons = [r.pearson for r in eval_complete if r.pearson is not None]
    complete_kendalls = [r.kendall_tau_b for r in eval_complete if r.kendall_tau_b is not None]
    partial_spearmans = [r.spearman for r in eval_partial if r.spearman is not None]
    any_spearmans = [r.spearman for r in eval_any if r.spearman is not None]
    any_kendalls = [r.kendall_tau_b for r in eval_any if r.kendall_tau_b is not None]

    complete_weighted_pearsons = [
        (r.n_scored, r.pearson) for r in eval_complete if r.pearson is not None
    ]
    complete_weighted_spearmans = [
        (r.n_scored, r.spearman) for r in eval_complete if r.spearman is not None
    ]
    complete_weighted_kendalls = [
        (r.n_scored, r.kendall_tau_b) for r in eval_complete if r.kendall_tau_b is not None
    ]
    any_weighted_pearsons = [
        (r.n_scored, r.pearson) for r in eval_any if r.pearson is not None
    ]

    return {
        "counts": {
            "n_series_expected": n_series_expected,
            "n_series_scored_any": len(complete_rows) + len(partial_rows),
            "n_series_complete": len(complete_rows),
            "n_series_partial": len(partial_rows),
            "n_series_empty": len(empty_rows),
            "n_series_evaluable_complete": len(eval_complete),
            "n_series_evaluable_partial": len(eval_partial),
            "n_series_evaluable_any": len(eval_any),
            "n_series_undefined": len(undef_rows),
            "n_series_undefined_complete": len(undef_complete),
            "n_series_undefined_partial": len(undef_partial),
            "n_series_complete_positive_spearman": sum(
                1 for val in complete_spearmans if val > 0.0
            ),
            "n_targets_expected": n_targets_expected,
            "n_targets_evaluable_complete": n_targets_evaluable_complete,
            "n_targets_evaluable_any": n_targets_evaluable_any,
            "n_ligands_expected": n_ligands_expected,
            "n_ligands_scored": n_ligands_scored,
            "ligand_coverage": ligand_coverage,
            "complete_series_fraction": complete_series_fraction,
            "evaluable_complete_series_fraction": evaluable_complete_series_fraction,
            "status_counts": dict(sorted(status_counts.items())),
        },
        "metrics": {
            "primary_complete_equal_weight_median_spearman": _safe_median(
                complete_spearmans
            ),
            "complete_equal_weight_median_kendall_tau_b": _safe_median(
                complete_kendalls
            ),
            "complete_equal_weight_median_pearson": _safe_median(complete_pearsons),
            "complete_per_target_median_spearman": (
                _per_target_median(eval_complete, "spearman") if has_accessions else None
            ),
            "complete_per_target_median_kendall_tau_b": (
                _per_target_median(eval_complete, "kendall_tau_b")
                if has_accessions
                else None
            ),
            "complete_per_target_median_pearson": (
                _per_target_median(eval_complete, "pearson") if has_accessions else None
            ),
            "complete_n_weighted_spearman": _safe_weighted_mean(
                complete_weighted_spearmans
            ),
            "complete_n_weighted_kendall_tau_b": _safe_weighted_mean(
                complete_weighted_kendalls
            ),
            "complete_n_weighted_pearson": _safe_weighted_mean(
                complete_weighted_pearsons
            ),
            "partial_coverage_equal_weight_median_spearman": _safe_median(
                partial_spearmans
            ),
            "all_evaluable_equal_weight_median_spearman": _safe_median(any_spearmans),
            "all_evaluable_equal_weight_median_kendall_tau_b": _safe_median(
                any_kendalls
            ),
            "all_evaluable_per_target_median_spearman": (
                _per_target_median(eval_any, "spearman") if has_accessions else None
            ),
            "all_evaluable_n_weighted_pearson": _safe_weighted_mean(
                any_weighted_pearsons
            ),
        },
    }


def validate_output_paths(
    out_dir: Path,
    predictions_path: Path,
    reference_path: Path,
    series_metadata_path: Optional[Path] = None,
) -> Tuple[Path, Path, Path]:
    """Ensure outputs cannot overwrite inputs, the scorer script, or package data."""
    if out_dir.exists() and not out_dir.is_dir():
        raise ScoreError(f"--out path exists and is not a directory: {out_dir}")

    resolved_out = out_dir.resolve()
    series_out = (resolved_out / "series_metrics.csv").resolve()
    summary_out = (resolved_out / "summary.json").resolve()
    resolved_pred = predictions_path.resolve()
    resolved_ref = reference_path.resolve()
    script_path = Path(__file__).resolve()
    pkg_data_dir = (script_path.parents[1] / "data").resolve()

    protected_files = [
        ("predictions input", resolved_pred),
        ("reference data", resolved_ref),
        ("scorer script", script_path),
    ]
    if series_metadata_path is not None:
        protected_files.append(("series metadata", series_metadata_path.resolve()))

    for candidate in (resolved_out, series_out, summary_out):
        for label, protected in protected_files:
            if candidate == protected:
                raise ScoreError(
                    f"Refusing to overwrite {label} ({protected}) using --out {out_dir}"
                )
        if _is_within(candidate, pkg_data_dir):
            raise ScoreError(
                f"Refusing to write outputs inside package data directory "
                f"({pkg_data_dir}): {candidate}"
            )

    return resolved_out, series_out, summary_out


def _format_metric(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{_normalize_zero(value):.12f}"


def _format_opt_int(value: Optional[int]) -> str:
    return "" if value is None else str(value)


def write_series_csv(path: Path, results: Sequence[SeriesResult]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(SERIES_CSV_COLUMNS)
        for r in results:
            writer.writerow(
                [
                    r.series_id,
                    r.accession or "",
                    r.endpoint,
                    r.hit_to_lead,
                    _format_opt_int(r.spans_100_fold),
                    r.small_descriptive,
                    _format_opt_int(r.experimental_3d_ligand_count),
                    r.attribution_tier or "",
                    r.laboratory or "",
                    r.n_expected,
                    r.n_scored,
                    f"{_normalize_zero(r.coverage):.12f}",
                    "true" if r.complete else "false",
                    "true" if r.evaluable else "false",
                    r.status,
                    _format_metric(r.pearson),
                    _format_metric(r.spearman),
                    _format_metric(r.kendall_tau_b),
                ]
            )


def build_summary(
    results: Sequence[SeriesResult],
    pred_data: PredictionData,
    direction: str,
    reference_path: Path,
    predictions_path: Path,
    series_metadata_path: Optional[Path] = None,
) -> Dict[str, Any]:
    groups: Dict[str, Any] = {
        "all": summarize_group(results),
        "Ki": summarize_group([r for r in results if r.endpoint == "Ki"]),
        "Kd": summarize_group([r for r in results if r.endpoint == "Kd"]),
        "hit_to_lead": summarize_group([r for r in results if r.hit_to_lead == 1]),
        "small_descriptive": summarize_group(
            [r for r in results if r.small_descriptive == 1]
        ),
        "n_ge_10": summarize_group([r for r in results if r.n_expected >= 10]),
    }

    if any(r.spans_100_fold is not None for r in results):
        groups["spans_100_fold"] = summarize_group(
            [r for r in results if r.spans_100_fold == 1]
        )
        groups["hit_to_lead_and_100_fold"] = summarize_group(
            [r for r in results if r.hit_to_lead == 1 and r.spans_100_fold == 1]
        )
    if any(r.experimental_3d_ligand_count is not None for r in results):
        groups["experimental_3d_contact"] = summarize_group(
            [
                r
                for r in results
                if r.experimental_3d_ligand_count is not None
                and r.experimental_3d_ligand_count > 0
            ]
        )
    if any(r.attribution_tier is not None for r in results):
        groups["direct_measurement_evidence"] = summarize_group(
            [
                r
                for r in results
                if r.attribution_tier == "direct_measurement_evidence"
            ]
        )

    extra_endpoints = sorted(
        {r.endpoint for r in results if r.endpoint not in ("Ki", "Kd")}
    )
    for ep in extra_endpoints:
        groups[ep] = summarize_group([r for r in results if r.endpoint == ep])

    all_complete = bool(results) and all(r.complete for r in results)
    all_evaluable = bool(results) and all(r.evaluable for r in results)

    return {
        "schema_version": SCHEMA_VERSION,
        "direction": direction,
        "reference_path": str(reference_path.resolve()),
        "series_metadata_path": (
            str(series_metadata_path.resolve())
            if series_metadata_path is not None
            else None
        ),
        "predictions_path": str(predictions_path.resolve()),
        "prediction_rows": {
            "n_read": pred_data.n_rows_read,
            "n_scored": pred_data.n_rows_scored,
            "n_blank": pred_data.n_rows_blank,
        },
        "all_series_complete": all_complete,
        "all_series_evaluable": all_evaluable,
        "groups": groups,
    }


def write_summary_json(path: Path, summary: Dict[str, Any]) -> None:
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8")


def _resolve_series_metadata_path(
    reference_path: Path,
    metadata_arg: Optional[Path],
    disable_metadata: bool,
) -> Optional[Path]:
    if disable_metadata:
        return None
    if metadata_arg is not None:
        return metadata_arg
    sibling = reference_path.resolve().parent / "series.csv.gz"
    if sibling.is_file():
        return sibling
    if reference_path.resolve() == DEFAULT_REFERENCE.resolve() and DEFAULT_SERIES_METADATA.is_file():
        return DEFAULT_SERIES_METADATA
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate within-series affinity ranking metrics (Pearson r, "
            "midrank Spearman rho, and tie-adjusted Kendall tau-b) against "
            "a frozen SP_Bench reference dataset."
        )
    )
    parser.add_argument(
        "predictions",
        type=Path,
        help="Predictions CSV or .csv.gz with exact header: series_id,inchi_key,score",
    )
    parser.add_argument(
        "--direction",
        choices=("higher", "lower"),
        default="higher",
        help="Score direction indicating stronger binding (default: higher).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory where series_metrics.csv and summary.json will be written.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
        help=(
            "Reference affinities CSV or .csv.gz "
            f"(default: {DEFAULT_REFERENCE})."
        ),
    )
    parser.add_argument(
        "--series-metadata",
        type=Path,
        default=None,
        help=(
            "Optional series metadata CSV or .csv.gz (defaults to sibling "
            "series.csv.gz when present alongside --reference) for per-target "
            "and stratified summaries."
        ),
    )
    parser.add_argument(
        "--no-series-metadata",
        action="store_true",
        help="Disable automatic loading of sibling series.csv.gz metadata.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        metadata_path = _resolve_series_metadata_path(
            args.reference,
            args.series_metadata,
            args.no_series_metadata,
        )
        out_dir, series_out, summary_out = validate_output_paths(
            args.out, args.predictions, args.reference, metadata_path
        )
        series_metadata = (
            load_series_metadata(metadata_path) if metadata_path is not None else None
        )
        reference_series, valid_pairs = load_reference(args.reference, series_metadata)
        excluded = (
            load_scope_exclusions(DEFAULT_REFERENCE.parent.parent)
            if args.reference.resolve() == DEFAULT_REFERENCE.resolve()
            else set()
        )
        reference_series = [series for series in reference_series if series.series_id not in excluded]
        pred_data = load_predictions(args.predictions, valid_pairs, excluded)

        results = [
            evaluate_series(series, pred_data.scores, args.direction)
            for series in reference_series
        ]
        summary = build_summary(
            results=results,
            pred_data=pred_data,
            direction=args.direction,
            reference_path=args.reference,
            predictions_path=args.predictions,
            series_metadata_path=metadata_path,
        )
        summary["scope_excluded_series"] = len(excluded)

        out_dir.mkdir(parents=True, exist_ok=True)
        write_series_csv(series_out, results)
        write_summary_json(summary_out, summary)
    except ScoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"error: I/O failure: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
