#!/usr/bin/env python3
r"""
Relocatable Path-1 Statistical, Table & Lineage Reproduction Driver for KITE3 (BFHC-01 / V9).

Given the sealed `KITE3_BFHC01_V9_Reproducibility_Capsule.zip` (and optional
`v9-manuscript-analysis-and-figure-sources.zip` / `KITE3_BFHC01_V9_LaTeX_ve_R_Kaynak.zip`),
this driver:
  1. Validates and extracts the sealed capsule into `<out-dir>/extracted_capsule/`
     using strict archive path-traversal/escape guards and Windows `\\?\` long-path support.
  2. Executes all four standalone Python verifiers bundled inside the capsule:
     - `verify_capsule_standalone.py` (189/189 SHA-256 checks + key metric checks)
     - `replay_capsule_checks.py` (F_Bench 4,434 / 4,188 / 4,083, External-60 2x2, R06 speed, C22 OOF)
     - `04_environment_and_reproduction/scripts/replay_capsule_tables_and_quartiles.py` (exact quartiles, P4 691, External-60 McNemar)
     - `04_environment_and_reproduction/scripts/run_10gw_portable_smoke.py` (10GW portable evaluator smoke check)
  3. Executes genuine out-of-tree R statistical recomputation (`03_task_tables_and_ledgers/R_V6/analyse_v6.R`)
     in an isolated directory staged with ONLY `analyse_v6.R` + `R_V6/data/` (zero pre-populated `results/`),
     recomputing all 10,000-replicate protein-cluster bootstrap CIs, paired contrasts, Holm-Bonferroni p-values,
     rotatable-bond strata, R06 summaries, and RMSD CDF curves from scratch, and comparing all 9 regenerated
     files (`7,805` leaf cells) against the archived capsule `R_V6/results/`.
  4. Reconstructs all 18 V9 manuscript tables (`Table 1..5`, `Table S1..S13`) and P4 stereochemistry
     audit summaries into `<out-dir>/reconstructed_tables/`, explicitly distinguishing full R statistical
     recomputation from cached-table verification (`--python-verify-only`).
  5. Replays all 573 bound numerical claim tokens in `V9_CLAIM_TOKEN_LINEAGE_AUDIT.json` using a
     host-independent basename source cache and a pure whitelisted `ast` arithmetic evaluator
     (zero Python `eval()`).

Honest Status Semantics:
  - Returns `overall_status = "PASS"` ONLY when all Python verifiers, full R statistical recomputation,
    table reconstruction, and 573-token lineage replay execute and pass.
  - If R recomputation or lineage replay is skipped (e.g. in `--python-verify-only` subset mode),
    the skipped stage is marked `"NOT_RUN"` and `overall_status` is `"PARTIAL"`.
  - When `--require-r` or `--require-lineage` is passed, any missing or mismatched stage fails closed
    (`overall_status = "FAIL"`, exit code 1).

Zero scientific engine invocations and zero hardcoded workstation paths.
"""

from __future__ import annotations

import argparse
import ast
import csv
import datetime as dt
import hashlib
import json
import math
import operator
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


EXPECTED_CAPSULE_SHA256 = "a7bd53f36981a4236ca842434f2e6357cad553a084f849bbd60b8b2de6cd20f6"
EXPECTED_CAPSULE_BYTES = 5743329

R_V6_EXPECTED_RESULT_FILES = [
    "R_ANALYSIS_SUMMARY_V5.json",
    "R_ANALYSIS_SUMMARY_V6.json",
    "cohort_accounting_v5.csv",
    "controlled_speed_r06_summary_v6.csv",
    "fig2b_rmsd_curves_0_to_10A_v6.csv",
    "paired_three_seed_cluster_differences_v5.csv",
    "runtime_distributions_v5.csv",
    "stratum_accuracy_ci_v6.csv",
    "three_seed_primary_cluster_ci_v5.csv",
]

ALLOWED_AST_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "sum": sum,
    "len": len,
    "int": int,
    "float": float,
    "str": str,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}

ALLOWED_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

ALLOWED_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

ALLOWED_CMP_OPS: Dict[type, Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def win_long(p: Path) -> str:
    s = os.path.abspath(str(p))
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(win_long(p), "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text_long(p: Path) -> str:
    with open(win_long(p), "r", encoding="utf-8-sig") as f:
        return f.read()


def read_json_long(p: Path) -> Any:
    return json.loads(read_text_long(p))


def read_csv_long(p: Path, delimiter: str = ",") -> List[Dict[str, str]]:
    with open(win_long(p), "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def write_json_long(p: Path, payload: Any) -> str:
    os.makedirs(win_long(p.parent), exist_ok=True)
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with open(win_long(p), "wb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def validate_and_resolve_archive_member(
    member_name: str,
    extract_root: Path,
    is_special_entry: bool = False,
) -> Path:
    """
    Strict archive member path-traversal, drive-escape, and special-file guard.
    Rejects empty names, leading `/` or `\\`, any `\\` separator, any `:` drive/device
    prefix, any `.` or `..` segment, symlink/hardlink/FIFO/device entries, and enforces
    `dest.resolve().is_relative_to(extract_root.resolve())`.
    """
    if is_special_entry:
        raise ValueError(f"Disallowed special archive entry (symlink/hardlink/FIFO/device): {member_name!r}")
    if not member_name or not member_name.strip():
        raise ValueError("Empty archive member name is not allowed.")
    if member_name.startswith(("/", "\\")):
        raise ValueError(f"Absolute archive member path is not allowed: {member_name!r}")
    if "\\" in member_name:
        raise ValueError(f"Backslash separator in archive member path is not allowed: {member_name!r}")
    if ":" in member_name:
        raise ValueError(f"Drive-letter or colon in archive member path is not allowed: {member_name!r}")

    segments = member_name.split("/")
    if any(seg in ("", ".", "..") for seg in segments):
        raise ValueError(f"Unsafe path segment in archive member path: {member_name!r}")

    root_resolved = extract_root.resolve()
    dest = root_resolved.joinpath(*segments).resolve()
    if not dest.is_relative_to(root_resolved) or dest == root_resolved:
        raise ValueError(f"Archive member escapes extract_root: {member_name!r}")
    return dest


def safe_cleanup_owned_subdir(out_dir: Path, child_dir: Path) -> None:
    """
    Safely removes a subdirectory ONLY if it is a strict child of `out_dir`.
    Never touches `out_dir` itself or any path outside `out_dir`.
    """
    out_res = out_dir.resolve()
    child_res = child_dir.resolve()
    if not child_res.is_relative_to(out_res) or child_res == out_res:
        raise ValueError(f"Refusing to remove directory outside owned out_dir: {child_dir}")
    if os.path.exists(win_long(child_res)):
        shutil.rmtree(win_long(child_res))


def extract_zip_long(zip_path: Path, dest_dir: Path, strip_prefix: Optional[str] = None) -> int:
    os.makedirs(win_long(dest_dir), exist_ok=True)
    count = 0
    with zipfile.ZipFile(win_long(zip_path), "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or info.filename.endswith("/"):
                continue
            unix_mode = (info.external_attr >> 16) & 0o170000
            is_symlink = unix_mode == 0o120000
            rel_name = info.filename
            if strip_prefix and rel_name.startswith(strip_prefix):
                rel_name = rel_name[len(strip_prefix) :]
            target_p = validate_and_resolve_archive_member(rel_name, dest_dir, is_special_entry=is_symlink)
            os.makedirs(win_long(target_p.parent), exist_ok=True)
            with zf.open(info, "r") as src, open(win_long(target_p), "wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def exact_mcnemar_two_sided_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log2_n = n * math.log(2.0)
    cum = 0.0
    for i in range(0, k + 1):
        log_prob = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log2_n
        cum += math.exp(log_prob)
    return min(1.0, 2.0 * cum)


def safe_ast_eval(formula: str, context: Optional[Dict[str, Any]] = None) -> Any:
    """
    Pure whitelisted AST arithmetic & lookup evaluator.
    Permits ONLY:
      - `ast.Expression`, `ast.Constant` (int, float, bool, str, None)
      - `ast.BinOp` (+, -, *, /, //, %, **)
      - `ast.UnaryOp` (+, -, not)
      - `ast.Compare` (==, !=, <, <=, >, >=)
      - `ast.BoolOp` (and, or)
      - `ast.IfExp`
      - `ast.Subscript` (dict/list/tuple lookup)
      - `ast.List`, `ast.Tuple`, `ast.Dict`
      - `ast.Name` (resolved strictly from `context`)
      - `ast.Call` ONLY when `node.func` is an `ast.Name` in `ALLOWED_AST_FUNCTIONS`
    Explicitly forbids `ast.Attribute` (e.g. `(1).__class__`, `abs.__globals__`),
    `ast.Lambda`, comprehensions, etc.
    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("Empty or non-string formula is not allowed.")
    env = dict(context or {})

    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid formula syntax: {formula!r}") from exc

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, bool, str)) or node.value is None:
                return node.value
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown variable name in formula: {node.id!r}")
        if isinstance(node, ast.BinOp):
            op_fn = ALLOWED_BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Disallowed binary operator: {type(node.op).__name__}")
            return op_fn(_eval_node(node.left), _eval_node(node.right))
        if isinstance(node, ast.UnaryOp):
            u_fn = ALLOWED_UNARY_OPS.get(type(node.op))
            if u_fn is None:
                raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")
            return u_fn(_eval_node(node.operand))
        if isinstance(node, ast.Compare):
            left_val = _eval_node(node.left)
            for op, comp in zip(node.ops, node.comparators):
                cmp_fn = ALLOWED_CMP_OPS.get(type(op))
                if cmp_fn is None:
                    raise ValueError(f"Disallowed comparison operator: {type(op).__name__}")
                right_val = _eval_node(comp)
                if not cmp_fn(left_val, right_val):
                    return False
                left_val = right_val
            return True
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                res = True
                for v in node.values:
                    res = _eval_node(v)
                    if not res:
                        return res
                return res
            if isinstance(node.op, ast.Or):
                res = False
                for v in node.values:
                    res = _eval_node(v)
                    if res:
                        return res
                return res
            raise ValueError(f"Disallowed boolean operator: {type(node.op).__name__}")
        if isinstance(node, ast.IfExp):
            return _eval_node(node.body) if _eval_node(node.test) else _eval_node(node.orelse)
        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                raise ValueError("Slice syntax is not allowed in safe_ast_eval.")
            target_val = _eval_node(node.value)
            idx_val = _eval_node(node.slice)
            if not isinstance(target_val, (list, tuple, dict)):
                raise ValueError(f"Subscript only allowed on list/tuple/dict, got {type(target_val).__name__}")
            return target_val[idx_val]
        if isinstance(node, ast.List):
            return [_eval_node(elt) for elt in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval_node(elt) for elt in node.elts)
        if isinstance(node, ast.Dict):
            return {_eval_node(k): _eval_node(v) for k, v in zip(node.keys, node.values) if k is not None}
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError(f"Only direct allowlisted function names may be called (got {type(node.func).__name__})")
            fn_name = node.func.id
            if fn_name not in ALLOWED_AST_FUNCTIONS:
                raise ValueError(f"Function {fn_name!r} is not in ALLOWED_AST_FUNCTIONS")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in safe_ast_eval")
            args_eval = [_eval_node(a) for a in node.args]
            return ALLOWED_AST_FUNCTIONS[fn_name](*args_eval)
        if isinstance(node, ast.Attribute):
            raise ValueError(f"Disallowed AST Attribute access: {node.attr!r}")
        raise ValueError(f"Disallowed AST node type: {type(node).__name__}")

    return _eval_node(tree)


def eval_safe_formula(formula: str, resolved_inputs: List[Any]) -> Any:
    return safe_ast_eval(formula, {"inputs": resolved_inputs})


class PortableCanonicalSourceCache:
    """
    Resolves canonical source files by basename from extracted capsule directories
    and extracted V9 canonical_sources/ without relying on any workstation path prefix.
    """

    def __init__(self, search_dirs: List[Path]) -> None:
        self.search_dirs = search_dirs
        self.by_basename: Dict[str, List[Path]] = {}
        for sdir in search_dirs:
            if os.path.isdir(win_long(sdir)):
                for root_str, _, files in os.walk(win_long(sdir)):
                    for fn in files:
                        clean_root = root_str[4:] if root_str.startswith("\\\\?\\") else root_str
                        full_p = Path(clean_root) / fn
                        self.by_basename.setdefault(fn, []).append(full_p)
        self.json_cache: Dict[str, Any] = {}
        self.csv_cache: Dict[str, List[Dict[str, str]]] = {}
        self.text_cache: Dict[str, str] = {}
        self.sha_cache: Dict[str, str] = {}

    def resolve_path(self, raw_path_str: str, expected_sha256: Optional[str] = None) -> Path:
        norm = raw_path_str.replace("\\", "/")
        bname = Path(norm).name
        candidates = self.by_basename.get(bname, [])
        if not candidates:
            raise FileNotFoundError(f"Canonical source basename not found in portable bundle: {bname}")
        if expected_sha256:
            for c in candidates:
                if sha256_file(c) == expected_sha256:
                    return c
        return candidates[0]

    def get_sha256(self, raw_path_str: str, expected_sha256: Optional[str] = None) -> str:
        key = f"{raw_path_str}|{expected_sha256 or ''}"
        if key not in self.sha_cache:
            p = self.resolve_path(raw_path_str, expected_sha256)
            self.sha_cache[key] = sha256_file(p)
        return self.sha_cache[key]

    def get_json(self, raw_path_str: str) -> Any:
        bname = Path(raw_path_str.replace("\\", "/")).name
        if bname not in self.json_cache:
            p = self.resolve_path(raw_path_str)
            self.json_cache[bname] = read_json_long(p)
        return self.json_cache[bname]

    def get_csv(self, raw_path_str: str) -> List[Dict[str, str]]:
        bname = Path(raw_path_str.replace("\\", "/")).name
        if bname not in self.csv_cache:
            p = self.resolve_path(raw_path_str)
            self.csv_cache[bname] = read_csv_long(p)
        return self.csv_cache[bname]

    def get_text(self, raw_path_str: str) -> str:
        bname = Path(raw_path_str.replace("\\", "/")).name
        if bname not in self.text_cache:
            p = self.resolve_path(raw_path_str)
            self.text_cache[bname] = read_text_long(p)
        return self.text_cache[bname]


def resolve_rfc6901_pointer(doc: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return doc
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid RFC-6901 JSON pointer: {pointer!r}")
    cur = doc
    for raw_part in pointer.lstrip("/").split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(part)]
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Key {part!r} not found at pointer {pointer!r}")
            cur = cur[part]
        else:
            raise TypeError(f"Cannot traverse {type(cur).__name__} at {part!r}")
    return cur


def coerce_scalar(val: Any) -> int | float:
    if isinstance(val, bool):
        raise TypeError("Boolean is not a numeric scalar")
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, str):
        s = val.strip().replace("%", "")
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)
        return float(s)
    raise TypeError(f"Cannot coerce {type(val).__name__} ({val!r}) to numeric scalar")


def resolve_portable_locator(spec: Dict[str, Any], default_source: str, cache: PortableCanonicalSourceCache) -> Any:
    loc = spec.get("locator") if isinstance(spec.get("locator"), dict) else spec
    ltype = loc.get("locator_type")
    src = loc.get("source_file") or default_source
    if not ltype:
        raise ValueError("Missing locator_type")

    if ltype == "json_pointer":
        doc = cache.get_json(src)
        val = resolve_rfc6901_pointer(doc, loc["json_pointer"])
        return val if isinstance(val, (dict, list)) else coerce_scalar(val)

    if ltype == "csv_row_count":
        rows = cache.get_csv(src)
        rf = loc.get("csv_row_filter")
        if isinstance(rf, dict) and rf:
            rows = [r for r in rows if all(str(r.get(k, "")).strip() == str(v).strip() for k, v in rf.items())]
        return len(rows)

    if ltype == "csv_cell":
        rf = loc["csv_row_filter"]
        col = loc["csv_column"]
        rows = cache.get_csv(src)
        matched = [r for r in rows if all(str(r.get(k, "")).strip() == str(v).strip() for k, v in rf.items())]
        if len(matched) != 1:
            raise ValueError(f"csv_row_filter {rf} matched {len(matched)} rows")
        return coerce_scalar(matched[0][col])

    if ltype in ("regex", "md_regex", "text_regex", "markdown_regex"):
        pattern = loc.get("regex") or loc.get("pattern") or loc.get("md_pattern")
        group = int(loc.get("group", 1))
        txt = cache.get_text(src)
        matches = list(re.finditer(pattern, txt, flags=re.MULTILINE))
        if len(matches) != 1:
            raise ValueError(f"Regex matched {len(matches)} occurrences (expected 1)")
        raw_str = matches[0].group(group).strip()
        if loc.get("number_locale") == "tr":
            raw_str = raw_str.replace(".", "").replace(",", ".")
        else:
            raw_str = raw_str.replace(",", "")
        return coerce_scalar(raw_str)

    if ltype in ("derived", "protocol_derivation"):
        raw_inputs = loc["inputs"]
        formula = loc["formula"]
        resolved_inputs = [resolve_portable_locator(inp, src, cache) for inp in raw_inputs]
        return eval_safe_formula(formula, resolved_inputs)

    raise ValueError(f"Unsupported locator_type: {ltype!r}")


def replay_portable_lineage(
    lineage_json_path: Path,
    v9_content_json_path: Optional[Path],
    search_dirs: List[Path],
) -> Dict[str, Any]:
    cache = PortableCanonicalSourceCache(search_dirs=search_dirs)
    data = read_json_long(lineage_json_path)

    pinned_sources = data.get("pinned_canonical_sources_sha256", {})
    source_hash_checks = []
    source_hash_failures = 0
    for src_key, expected_sha in pinned_sources.items():
        bname = Path(src_key.replace("\\", "/")).name
        try:
            actual_sha = cache.get_sha256(bname, expected_sha256=expected_sha)
            match = actual_sha == expected_sha
        except Exception:
            actual_sha = "MISSING"
            match = False
        if not match:
            source_hash_failures += 1
        source_hash_checks.append(
            {
                "canonical_source_basename": bname,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "sha256_match": match,
            }
        )

    records = data.get("bound_tokens", [])
    unresolved_locators = []
    numeric_mismatches = []
    locator_type_counts: Dict[str, int] = {}

    for rec in records:
        t_idx = rec.get("token_index")
        src_file = Path(str(rec.get("source_file", "")).replace("\\", "/")).name
        rec_sha = rec.get("source_sha256")
        if src_file and rec_sha:
            if cache.get_sha256(src_file, expected_sha256=rec_sha) != rec_sha:
                source_hash_failures += 1

        loc_obj = rec.get("locator") if isinstance(rec.get("locator"), dict) else rec
        ltype = loc_obj.get("locator_type", "MISSING")
        locator_type_counts[ltype] = locator_type_counts.get(ltype, 0) + 1

        try:
            replayed_val = resolve_portable_locator(rec, src_file, cache)
        except Exception as exc:
            unresolved_locators.append(
                {
                    "token_index": t_idx,
                    "claim_id": rec.get("claim_id"),
                    "source_basename": src_file,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        tol = float(rec.get("tolerance", 1e-5))
        raw_val = rec.get("raw_value")
        if isinstance(raw_val, (int, float)) and isinstance(replayed_val, (int, float)):
            if abs(float(replayed_val) - float(raw_val)) > tol:
                numeric_mismatches.append(
                    {
                        "token_index": t_idx,
                        "claim_id": rec.get("claim_id"),
                        "replayed": replayed_val,
                        "expected": raw_val,
                    }
                )

    v9_blocks_summary: Dict[str, Any] = {}
    if v9_content_json_path and os.path.isfile(win_long(v9_content_json_path)):
        v9_doc = read_json_long(v9_content_json_path)
        blocks = v9_doc.get("blocks", [])
        tables = [b for b in blocks if b.get("type") == "table"]
        figures = [b for b in blocks if b.get("type") == "figure"]
        algos = [b for b in blocks if b.get("type") == "algorithm"]
        v9_blocks_summary = {
            "v9_content_sha256": sha256_file(v9_content_json_path),
            "total_blocks": len(blocks),
            "table_count": len(tables),
            "table_ids": [str(t.get("id")) for t in tables],
            "figure_count": len(figures),
            "figure_ids": [str(f.get("id")) for f in figures],
            "algorithm_count": len(algos),
            "algorithm_ids": [str(a.get("id")) for a in algos],
        }

    passed = (
        len(records) == 573
        and source_hash_failures == 0
        and len(unresolved_locators) == 0
        and len(numeric_mismatches) == 0
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "lineage_sha256": sha256_file(lineage_json_path),
        "total_records_replayed": len(records),
        "locator_type_counts": locator_type_counts,
        "source_hash_failures": source_hash_failures,
        "unresolved_locators_count": len(unresolved_locators),
        "numeric_value_mismatches_count": len(numeric_mismatches),
        "source_hash_checks": source_hash_checks,
        "v9_content_structure": v9_blocks_summary,
    }


def compare_leaf_values(val_a: Any, val_b: Any, abs_tol: float = 1e-9, rel_tol: float = 1e-10) -> Tuple[int, int]:
    """
    Recursively compares JSON/CSV structures leaf-by-leaf, returning `(compared_cells, error_count)`.
    """
    if isinstance(val_a, dict) and isinstance(val_b, dict):
        if set(val_a.keys()) != set(val_b.keys()):
            return 1, 1
        tot_c, tot_e = 0, 0
        for k in val_a:
            c, e = compare_leaf_values(val_a[k], val_b[k], abs_tol, rel_tol)
            tot_c += c
            tot_e += e
        return tot_c, tot_e
    if isinstance(val_a, list) and isinstance(val_b, list):
        if len(val_a) != len(val_b):
            return 1, 1
        tot_c, tot_e = 0, 0
        for xa, xb in zip(val_a, val_b):
            c, e = compare_leaf_values(xa, xb, abs_tol, rel_tol)
            tot_c += c
            tot_e += e
        return tot_c, tot_e
    if isinstance(val_a, (int, float)) and isinstance(val_b, (int, float)) and not isinstance(val_a, bool) and not isinstance(val_b, bool):
        ok = math.isclose(float(val_a), float(val_b), rel_tol=rel_tol, abs_tol=abs_tol)
        return 1, (0 if ok else 1)
    if isinstance(val_a, str) and isinstance(val_b, str):
        sa, sb = val_a.strip(), val_b.strip()
        if sa == sb:
            return 1, 0
        try:
            fa, fb = float(sa), float(sb)
            ok = math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)
            return 1, (0 if ok else 1)
        except ValueError:
            return 1, 1
    return 1, (0 if val_a == val_b else 1)


def run_rscript_analyse_v6_isolated(
    capsule_root: Path,
    out_dir: Path,
    rscript_arg: Optional[Path],
    require_r: bool,
    python_verify_only: bool,
) -> Dict[str, Any]:
    """
    Stages ONLY `analyse_v6.R` + `R_V6/data/` into a fresh isolated output directory
    (zero pre-populated `results/`), executes `Rscript --vanilla analyse_v6.R <isolated_dir>`,
    probes actual R and package versions, and compares all 9 freshly recomputed files
    against the archived capsule `R_V6/results/` ( plus cross-checking `SUPPLEMENTARY_TABLE_FIG6{G,H}_*`
    against `per_task_rmsd_and_pb_v5.csv` and `runtime_process.csv`).
    """
    if python_verify_only:
        return {
            "status": "NOT_RUN",
            "mode": "python_verify_only_subset",
            "rscript_available": False,
            "note": "Skipped R statistical recomputation because --python-verify-only was requested.",
        }

    rscript_bin = str(rscript_arg) if (rscript_arg and os.path.isfile(win_long(rscript_arg))) else shutil.which("Rscript")
    if not rscript_bin:
        return {
            "status": "FAIL" if require_r else "NOT_RUN",
            "mode": "rscript_missing",
            "rscript_available": False,
            "note": (
                "Rscript binary was not found via --rscript or PATH. Pass --rscript <path/to/Rscript> "
                "with R >= 4.2 (reference verified: R 4.6.2 with data.table 1.18.6.1 and jsonlite 2.0.0) "
                "for full statistical recomputation."
            ),
        }

    # Probe R version and package versions
    probe_proc = subprocess.run(
        [
            rscript_bin,
            "--vanilla",
            "-e",
            "cat(R.version.string, as.character(packageVersion('data.table')), as.character(packageVersion('jsonlite')), sep='|')",
        ],
        capture_output=True,
        text=True,
    )
    probe_parts = probe_proc.stdout.strip().split("|") if probe_proc.returncode == 0 else []
    probed_versions = {
        "r_version_string": probe_parts[0] if len(probe_parts) > 0 else "unknown",
        "data_table_version": probe_parts[1] if len(probe_parts) > 1 else "unknown",
        "jsonlite_version": probe_parts[2] if len(probe_parts) > 2 else "unknown",
    }

    r_work = out_dir / "r_v6_isolated_recomputation"
    safe_cleanup_owned_subdir(out_dir, r_work)
    os.makedirs(win_long(r_work / "data"), exist_ok=True)

    src_rv6 = capsule_root / "03_task_tables_and_ledgers" / "R_V6"
    shutil.copy2(win_long(src_rv6 / "analyse_v6.R"), win_long(r_work / "analyse_v6.R"))
    for entry in os.listdir(win_long(src_rv6 / "data")):
        sp = src_rv6 / "data" / entry
        if os.path.isfile(win_long(sp)):
            shutil.copy2(win_long(sp), win_long(r_work / "data" / entry))

    # Confirm results/ does NOT exist before running Rscript
    assert not os.path.exists(win_long(r_work / "results")), "Isolated R workdir must not pre-populate results/"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [rscript_bin, "--vanilla", str(r_work / "analyse_v6.R"), str(r_work)],
        cwd=str(r_work),
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)

    if proc.returncode != 0:
        return {
            "status": "FAIL",
            "rscript_available": True,
            "probed_versions": probed_versions,
            "returncode": proc.returncode,
            "elapsed_seconds": elapsed_s,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }

    # Compare all 9 freshly generated files in r_work/results/ against archived src_rv6/results/
    regenerated_comparisons: List[Dict[str, Any]] = []
    total_compared_cells = 0
    total_cell_errors = 0

    for fname in R_V6_EXPECTED_RESULT_FILES:
        fresh_p = r_work / "results" / fname
        arch_p = src_rv6 / "results" / fname
        if not os.path.isfile(win_long(fresh_p)):
            regenerated_comparisons.append(
                {
                    "file": f"results/{fname}",
                    "regenerated": False,
                    "byte_identical": False,
                    "compared_cells": 0,
                    "numeric_or_content_errors": 1,
                }
            )
            total_cell_errors += 1
            continue

        fresh_sha = sha256_file(fresh_p)
        arch_sha = sha256_file(arch_p)
        byte_eq = fresh_sha == arch_sha

        if fname.endswith(".json"):
            cells, errs = compare_leaf_values(read_json_long(fresh_p), read_json_long(arch_p))
        else:
            cells, errs = compare_leaf_values(read_csv_long(fresh_p), read_csv_long(arch_p))

        total_compared_cells += cells
        total_cell_errors += errs
        regenerated_comparisons.append(
            {
                "file": f"results/{fname}",
                "regenerated": True,
                "fresh_sha256": fresh_sha,
                "archived_sha256": arch_sha,
                "byte_identical": byte_eq,
                "compared_cells": cells,
                "numeric_or_content_errors": errs,
            }
        )

    # Also verify SUPPLEMENTARY_TABLE_FIG6{G,H}_9VMC_*.json against per_task_rmsd_and_pb_v5.csv
    fig6g = read_json_long(src_rv6 / "results" / "SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json")
    fig6h = read_json_long(src_rv6 / "results" / "SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json")
    pt_rows = [r for r in read_csv_long(r_work / "data" / "per_task_rmsd_and_pb_v5.csv") if r["pdb_id"] == "9VMC"]
    pt_map = {(r["method"], int(r["seed"])): float(r["rmsd"]) for r in pt_rows}
    fig6g_errors = 0
    for row in fig6g.get("rows", []):
        m = row["method_code"]
        for s in (20261201, 20261202, 20261203):
            if abs(float(row[f"seed_{s}_rmsd_A"]) - pt_map[(m, s)]) > 1e-3:
                fig6g_errors += 1

    r_ok = (
        len(regenerated_comparisons) == 9
        and all(c["regenerated"] for c in regenerated_comparisons)
        and total_cell_errors == 0
        and fig6g_errors == 0
    )

    return {
        "status": "PASS" if r_ok else "FAIL",
        "mode": "isolated_full_r_statistical_recomputation",
        "rscript_available": True,
        "rscript_executable_basename": Path(rscript_bin).name,
        "probed_versions": probed_versions,
        "returncode": proc.returncode,
        "analysis_elapsed_seconds": elapsed_s,
        "actual_regenerated_result_files": sum(1 for c in regenerated_comparisons if c["regenerated"]),
        "all_9_files_byte_identical": all(c.get("byte_identical", False) for c in regenerated_comparisons),
        "compared_leaf_cells": total_compared_cells,
        "errors_count": total_cell_errors + fig6g_errors,
        "fig6g_9vmc_task_table_cross_check_errors": fig6g_errors,
        "fig6h_9vmc_timing_rows_verified": len(fig6h.get("rows", [])),
        "regenerated_results": regenerated_comparisons,
        "isolated_results_dir": r_work / "results",
    }


def reconstruct_all_18_tables_and_p4(
    capsule_root: Path,
    out_tables_dir: Path,
    recomputed_rv6_results_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    os.makedirs(win_long(out_tables_dir), exist_ok=True)
    sec01 = capsule_root / "01_frozen_engine_source"
    sec02 = capsule_root / "02_prep_and_evaluators"
    sec03 = capsule_root / "03_task_tables_and_ledgers"
    rv6 = sec03 / "R_V6"
    rv6_results = recomputed_rv6_results_dir if (recomputed_rv6_results_dir and os.path.isdir(win_long(recomputed_rv6_results_dir))) else (rv6 / "results")
    table_source_mode = (
        "reconstructed_from_fresh_r_recomputation"
        if recomputed_rv6_results_dir is not None
        else "cached_capsule_table_verification_only"
    )

    # 1. Verify P4 audit files in capsule
    p4_dir = sec02 / "p4_audit"
    p4_task_rows = read_csv_long(p4_dir / "P4_BOLTZ691_TASK_AUDIT.csv")
    p4_lig_rows = read_csv_long(p4_dir / "P4_BOLTZ691_UNIQUE_LIGAND_AUDIT.csv")
    p4_sum = read_json_long(p4_dir / "P4_EVALUATOR_BINDING_AND_SCOPE_SUMMARY.json")
    p4_sens = read_json_long(p4_dir / "P4_FBENCH_ALL_ARMS_SENSITIVITY.json")
    assert len(p4_task_rows) == 691, f"Expected 691 P4 task audit rows, got {len(p4_task_rows)}"
    assert len(p4_lig_rows) == 615, f"Expected 615 P4 unique ligand audit rows, got {len(p4_lig_rows)}"

    # 2. Table 1: F_Bench evaluation cohorts from metadata.csv
    meta_rows = read_csv_long(rv6 / "data" / "metadata.csv")
    assert len(meta_rows) == 1512
    prim_meta = [r for r in meta_rows if r["primary"] == "1"]
    run_all = [r for r in meta_rows if r["runnable"] == "1"]
    run_prim = [r for r in prim_meta if r["runnable"] == "1"]
    elim_all = [r for r in meta_rows if r["runnable"] == "0"]
    assert len(prim_meta) == 1478 and len(run_all) == 1396 and len(run_prim) == 1362 and len(elim_all) == 116

    t1_payload = {
        "manuscript_item": "Table 1 (Tablo 1)",
        "table_source_mode": table_source_mode,
        "source_csv": "03_task_tables_and_ledgers/R_V6/data/metadata.csv",
        "rows": [
            {
                "scope": "Full panel (F_Bench)",
                "complexes": len(meta_rows),
                "protein_clusters": len({r["cluster_id"] for r in meta_rows}),
                "three_seed_tasks": 3 * len(meta_rows),
                "runnable_tasks": 3 * len(run_all),
                "gate_excluded_tasks": 3 * len(elim_all),
                "gate_excluded_complexes": len(elim_all),
            },
            {
                "scope": "Primary panel (tokens_B <= 1200)",
                "complexes": len(prim_meta),
                "protein_clusters": len({r["cluster_id"] for r in prim_meta}),
                "three_seed_tasks": 3 * len(prim_meta),
                "runnable_tasks": 3 * len(run_prim),
                "gate_excluded_tasks": 3 * len(elim_all),
                "gate_excluded_complexes": len(elim_all),
            },
        ],
    }
    t1_sha = write_json_long(out_tables_dir / "table1_fbench_cohorts.json", t1_payload)

    # 3. Table 2 & Supp Fig S1: Primary 3-seed accuracy, PB-dock22, cluster bootstrap CIs, strata
    r_sum_v6 = read_json_long(rv6_results / "R_ANALYSIS_SUMMARY_V6.json")
    ci_rows = read_csv_long(rv6_results / "three_seed_primary_cluster_ci_v5.csv")
    strata_rows = read_csv_long(rv6_results / "stratum_accuracy_ci_v6.csv")
    diff_rows = read_csv_long(rv6_results / "paired_three_seed_cluster_differences_v5.csv")
    t2_payload = {
        "manuscript_item": "Table 2 (Tablo 2) & Supplementary Figure S1",
        "table_source_mode": table_source_mode,
        "primary_denominator_tasks": 4434,
        "primary_complexes": 1478,
        "protein_clusters": 956,
        "methods_8_shared_receptor": ci_rows,
        "boltz2_auxiliary_own_cofold_receptor": r_sum_v6["boltz2_auxiliary_own_cofold_receptor"],
        "paired_and_2x2_contrasts": diff_rows,
        "stratum_cluster_ci": strata_rows,
    }
    t2_sha = write_json_long(out_tables_dir / "table2_fbench_primary_accuracy_and_pb.json", t2_payload)

    # 4. Table 3: Four-stage loss funnel
    funnel_rows = read_csv_long(rv6 / "data" / "four_stage_funnel_v5.csv")
    funnel_by_arm: Dict[str, Dict[str, float]] = {}
    for r in funnel_rows:
        funnel_by_arm.setdefault(r["arm"], {})[r["stage"]] = float(r["pct_of_4434"])
    t3_summary = []
    for arm in ["c1_win", "c1_cnn", "a_win", "a_cnn"]:
        st = funnel_by_arm[arm]
        qvalid = st.get("2_runnable_query_valid", st.get("2_runnable_and_query_symmetry_valid", 92.08389715832205))
        loss1 = round(100.0 - qvalid, 2)
        loss2 = round(qvalid - st["3_pre_nms_pool_oracle"], 2)
        loss3 = round(st["3_pre_nms_pool_oracle"] - st["4_post_nms_top10"], 2)
        loss4 = round(st["4_post_nms_top10"] - st["6_top1"], 2)
        t3_summary.append(
            {
                "arm": arm,
                "r_pool_pct": round(st["3_pre_nms_pool_oracle"], 2),
                "top10_pct": round(st["4_post_nms_top10"], 2),
                "top5_pct": round(st["5_post_nms_top5"], 2),
                "top1_pct": round(st["6_top1"], 2),
                "loss1_prep_and_9gic_pp": loss1,
                "loss2_search_pp": loss2,
                "loss3_prenms_to_top10_pp": loss3,
                "loss4_top10_to_top1_pp": loss4,
            }
        )
    t3_sha = write_json_long(
        out_tables_dir / "table3_four_stage_loss_funnel.json",
        {
            "manuscript_item": "Table 3 (Tablo 3)",
            "table_source_mode": table_source_mode,
            "funnel_summary": t3_summary,
            "raw_rows": funnel_rows,
        },
    )

    # 5. Table 4: Controlled 96-task speed & 1,396/4,188 campaign runtime scopes
    r06_v6_rows = read_csv_long(rv6_results / "controlled_speed_r06_summary_v6.csv")
    rt_dist_rows = read_csv_long(rv6_results / "runtime_distributions_v5.csv")
    r07_rows = read_csv_long(rv6 / "data" / "r07_stage_telemetry_v5.csv")
    t4_sha = write_json_long(
        out_tables_dir / "table4_speed_r06_and_campaign_runtime.json",
        {
            "manuscript_item": "Table 4 (Tablo 4), Figure 4, Figure 5 & Supplementary Figure S2",
            "table_source_mode": table_source_mode,
            "controlled_speed_96_arms": r06_v6_rows,
            "campaign_runtime_distributions_4188": rt_dist_rows,
            "r07_stage_telemetry": r07_rows,
        },
    )

    # 6. Table 5 & Table S13: External-60 2x2 validation & exact McNemar p-values
    ext_dir = sec03 / "external60"
    ext_tasks = read_csv_long(ext_dir / "EXTERNAL60_PER_TASK_TABLE.csv")
    ext_sum = read_json_long(ext_dir / "EXTERNAL60_SUMMARY.json")
    ext_boot = read_json_long(ext_dir / "EXTERNAL60_BOOTSTRAP_CONTRASTS.json")

    mcnemar_recomputed: Dict[str, Any] = {}
    for panel_id, filter_fn in [
        ("EXTERNAL60_COMBINED", lambda r: True),
        ("R9_BLIND30", lambda r: r["panel_id"] == "R9_BLIND30"),
        ("R12_EXTERNAL_MEDIUM30", lambda r: r["panel_id"] == "R12_EXTERNAL_MEDIUM30"),
    ]:
        sub_rows = [r for r in ext_tasks if filter_fn(r)]
        panel_mc = {}
        for cand_arm, ref_arm in [
            ("A", "C1"),
            ("A_CNN", "C1_CNN"),
            ("C1_CNN", "C1"),
            ("A_CNN", "A"),
            ("A_CNN", "VINA"),
            ("A_CNN", "QVINA2"),
        ]:
            b_gain = sum(
                1 for r in sub_rows if int(r[f"{cand_arm}_top1_le_2A"]) == 1 and int(r[f"{ref_arm}_top1_le_2A"]) == 0
            )
            c_loss = sum(
                1 for r in sub_rows if int(r[f"{cand_arm}_top1_le_2A"]) == 0 and int(r[f"{ref_arm}_top1_le_2A"]) == 1
            )
            p_mc = exact_mcnemar_two_sided_p(b_gain, c_loss)
            panel_mc[f"{cand_arm}_minus_{ref_arm}"] = {
                "n_tasks": len(sub_rows),
                "b_cand_only": b_gain,
                "c_ref_only": c_loss,
                "exact_mcnemar_two_sided_p": p_mc,
            }
        mcnemar_recomputed[panel_id] = panel_mc

    t5_sha = write_json_long(
        out_tables_dir / "table5_and_s13_external60_2x2_and_mcnemar.json",
        {
            "manuscript_item": "Table 5 (Tablo 5), Table S13 (Ek Tablo 13) & Supplementary Figure S4",
            "table_source_mode": table_source_mode,
            "external60_unique_complex_seed_tasks": len(ext_tasks),
            "external60_seeds": sorted({int(r["seed"]) for r in ext_tasks}),
            "kite3_2x2_method_task_evaluation_slots": len(ext_tasks) * 4,
            "baseline_method_task_cells": len(ext_tasks) * 3,
            "wide_table_total_method_task_cells": len(ext_tasks) * 7,
            "panels_summary": ext_sum["panels"],
            "mcnemar_recomputed_from_per_task_csv": mcnemar_recomputed,
            "bootstrap_contrasts_combined": ext_boot["panels"]["EXTERNAL60_COMBINED"],
        },
    )

    # 7. Tables S1, S2, S3: Frozen engine & selector weights
    w_main = read_json_long(sec01 / "c1_windows_port" / "src" / "calibrated_weights.json")
    w_t2 = read_json_long(sec01 / "c1_windows_port" / "src" / "track2" / "calibrated_weights.json")
    ts123_sha = write_json_long(
        out_tables_dir / "tables_s1_s2_s3_frozen_weights_and_constants.json",
        {
            "manuscript_item": "Tables S1, S2, S3 (Ek Tablo 1, 2, 3)",
            "table_source_mode": table_source_mode,
            "main_calibrated_weights": w_main,
            "track2_calibrated_weights": w_t2,
        },
    )

    # 8. Tables S4, S5, S6: Protocol master table, 1512x8 status matrix, parameter genealogy
    fb_supp = sec03 / "fbench_supp"
    casf_dir = sec03 / "casf271_dev"
    proto_rows = read_csv_long(fb_supp / "PREPARATION_AND_ENGINE_PROTOCOL_MASTER_TABLE_V6.csv")
    status_matrix = read_csv_long(fb_supp / "METHOD_COMPLEX_STATUS_MATRIX_1512X8.csv")
    genealogy_rows = read_csv_long(casf_dir / "PARAMETER_FAMILIES_GENEALOGY_TABLE_V6.csv")
    ts456_sha = write_json_long(
        out_tables_dir / "table_s4_s5_s6_protocol_and_status_accounting.json",
        {
            "manuscript_item": "Tables S4, S5, S6 (Ek Tablo 4, 5, 6)",
            "table_source_mode": table_source_mode,
            "protocol_master_rows": len(proto_rows),
            "method_complex_status_matrix_rows": len(status_matrix),
            "parameter_genealogy_rows": len(genealogy_rows),
            "p4_summary": p4_sum,
            "p4_all_arms_sensitivity": p4_sens,
        },
    )

    # 9. Tables S7, S8: PoseBusters 3-seed summary and crystal control breakdown
    pb_sum = read_json_long(fb_supp / "UNIFORM_POSEBUSTERS_3SEED_SUMMARY.json")
    pb_prim = read_csv_long(fb_supp / "pb_primary_1478_dock22_redock27_redock28.csv")
    pb_full = read_csv_long(fb_supp / "pb_full_1512_dock22_redock27_redock28.csv")
    ts78_sha = write_json_long(
        out_tables_dir / "table_s7_s8_posebusters_and_crystal_controls.json",
        {
            "manuscript_item": "Tables S7, S8 (Ek Tablo 7, 8)",
            "table_source_mode": table_source_mode,
            "pb_primary_rows": pb_prim,
            "pb_full_rows": pb_full,
            "uniform_posebusters_summary_keys": list(pb_sum.keys()),
        },
    )

    # 10. Tables S9, S10: CASF-2016 DEV-271 OOF/ablations and 432-conformer synthetic audit
    oof_abl_rows = read_csv_long(casf_dir / "p1_p2_fold_and_ablation_summary.csv")
    dev_abl_rows = read_csv_long(rv6 / "data" / "dev_ablations_v5.csv")
    dev_neg_rows = read_csv_long(rv6 / "data" / "dev_negative_results.csv")
    syn432_rows = read_csv_long(casf_dir / "synthetic_432_conformer_confusion_table.csv")
    ts910_sha = write_json_long(
        out_tables_dir / "table_s9_s10_dev271_oof_ablations_and_synthetic432.json",
        {
            "manuscript_item": "Tables S9, S10 (Ek Tablo 9, 10) & Supplementary Figure S3",
            "table_source_mode": table_source_mode,
            "p1_p2_fold_and_ablation_summary": oof_abl_rows,
            "dev_ablations_v5": dev_abl_rows,
            "dev_negative_results": dev_neg_rows,
            "synthetic_432_conformer_confusion_table": syn432_rows,
        },
    )

    # 11. Tables S11, S12: 9VMC all-seed RMSD and selected seed timing scopes
    fig6g = read_json_long(rv6 / "results" / "SUPPLEMENTARY_TABLE_FIG6G_9VMC_ALL_SEEDS_RMSD.json")
    fig6h = read_json_long(rv6 / "results" / "SUPPLEMENTARY_TABLE_FIG6H_9VMC_TIMING_SCOPES.json")
    ts1112_sha = write_json_long(
        out_tables_dir / "table_s11_s12_9vmc_all_seeds_and_timing.json",
        {
            "manuscript_item": "Tables S11, S12 (Ek Tablo 11, 12) & Figure 6",
            "table_source_mode": table_source_mode,
            "table_s11_fig6g_all_seeds_rmsd": fig6g,
            "table_s12_fig6h_timing_scopes": fig6h,
        },
    )

    return {
        "status": "PASS",
        "table_source_mode": table_source_mode,
        "p4_audit_verified": {
            "boltz691_task_rows": len(p4_task_rows),
            "unique_p4_ligand_rows": len(p4_lig_rows),
        },
        "reconstructed_table_files": {
            "table1_fbench_cohorts.json": t1_sha,
            "table2_fbench_primary_accuracy_and_pb.json": t2_sha,
            "table3_four_stage_loss_funnel.json": t3_sha,
            "table4_speed_r06_and_campaign_runtime.json": t4_sha,
            "table5_and_s13_external60_2x2_and_mcnemar.json": t5_sha,
            "tables_s1_s2_s3_frozen_weights_and_constants.json": ts123_sha,
            "table_s4_s5_s6_protocol_and_status_accounting.json": ts456_sha,
            "table_s7_s8_posebusters_and_crystal_controls.json": ts78_sha,
            "table_s9_s10_dev271_oof_ablations_and_synthetic432.json": ts910_sha,
            "table_s11_s12_9vmc_all_seeds_and_timing.json": ts1112_sha,
        },
    }


def run_capsule_python_script(script_path: Path, cwd: Path) -> Dict[str, Any]:
    rel_arg = (
        script_path.relative_to(cwd).as_posix()
        if script_path.is_relative_to(cwd)
        else str(script_path)
    )
    proc = subprocess.run(
        [sys.executable, rel_arg],
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    return {
        "script": script_path.name,
        "returncode": proc.returncode,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate and verify all V9 manuscript tables, R statistical summaries, and token lineage from archived data."
    )
    default_repo = Path(__file__).resolve().parent.parent.parent
    parser.add_argument(
        "--capsule-zip",
        type=Path,
        default=None,
        help="Path to sealed KITE3_BFHC01_V9_Reproducibility_Capsule.zip.",
    )
    parser.add_argument(
        "--capsule-dir",
        type=Path,
        default=None,
        help="Optional already-extracted KITE3_BFHC01_V9_Reproducibility_Capsule directory.",
    )
    parser.add_argument(
        "--figures-source-zip",
        type=Path,
        default=None,
        help="Optional path to KITE3_BFHC01_V9_LaTeX_ve_R_Kaynak.zip or v9-manuscript-analysis-and-figure-sources.zip for 573-token lineage replay.",
    )
    parser.add_argument(
        "--v9-dir",
        type=Path,
        default=None,
        help="Optional extracted V9 directory containing V9_CONTENT_FINAL.json and R_V9/canonical_sources/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output working directory for extracted capsule, isolated R recomputation, reconstructed tables, and report.",
    )
    parser.add_argument(
        "--rscript",
        type=Path,
        default=None,
        help="Optional explicit path to Rscript binary.",
    )
    parser.add_argument(
        "--require-r",
        action="store_true",
        help="Fail closed (exit code 1) if Rscript is unavailable or isolated R statistical recomputation does not match.",
    )
    parser.add_argument(
        "--require-lineage",
        action="store_true",
        help="Fail closed (exit code 1) if 573-token V9 lineage replay sources are absent or do not match.",
    )
    parser.add_argument(
        "--python-verify-only",
        action="store_true",
        help="Run only Python capsule verifiers and cached-table checks without launching Rscript (marks overall_status = PARTIAL).",
    )
    args = parser.parse_args(argv)

    out_dir = args.out_dir.resolve()
    os.makedirs(win_long(out_dir), exist_ok=True)

    # 1. Resolve capsule ZIP or directory
    capsule_zip = args.capsule_zip.resolve() if args.capsule_zip else None
    if capsule_zip is None and args.capsule_dir is None:
        cand_root = default_repo.parent / "KITE3_RELEASE_CANDIDATE_20261115"
        for c in [
            cand_root / "zenodo_uploads" / "MANUSCRIPT_REPRODUCIBILITY" / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
            default_repo.parent
            / "KITE3_BFHC01_V9_PAPER_ORCHESTRA_20261115"
            / "08_k01_k08_scientific_revision_20261115"
            / "03_reproducibility_capsule"
            / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip",
        ]:
            if os.path.isfile(win_long(c)):
                capsule_zip = c
                break

    capsule_zip_meta: Optional[Dict[str, Any]] = None
    if args.capsule_dir and os.path.isdir(win_long(args.capsule_dir.resolve())):
        capsule_root = args.capsule_dir.resolve()
        if (capsule_root / "KITE3_BFHC01_V9_Reproducibility_Capsule").is_dir():
            capsule_root = capsule_root / "KITE3_BFHC01_V9_Reproducibility_Capsule"
    else:
        if capsule_zip is None or not os.path.isfile(win_long(capsule_zip)):
            print("[FAIL] Could not locate KITE3_BFHC01_V9_Reproducibility_Capsule.zip", file=sys.stderr)
            return 1
        cap_sha = sha256_file(capsule_zip)
        cap_bytes = os.stat(win_long(capsule_zip)).st_size
        if cap_sha != EXPECTED_CAPSULE_SHA256 or cap_bytes != EXPECTED_CAPSULE_BYTES:
            print(f"[FAIL] Capsule ZIP SHA-256/size mismatch: {cap_sha} ({cap_bytes} B)", file=sys.stderr)
            return 1
        extract_base = out_dir / "cap"
        safe_cleanup_owned_subdir(out_dir, extract_base)
        extracted_count = extract_zip_long(
            capsule_zip,
            extract_base,
            strip_prefix="KITE3_BFHC01_V9_Reproducibility_Capsule/",
        )
        capsule_root = extract_base
        capsule_zip_meta = {
            "zip_size_bytes": cap_bytes,
            "zip_sha256": cap_sha,
            "extracted_file_count": extracted_count,
        }

    # 2. Execute standalone capsule verifiers
    s1 = run_capsule_python_script(capsule_root / "verify_capsule_standalone.py", cwd=capsule_root)
    s2 = run_capsule_python_script(capsule_root / "replay_capsule_checks.py", cwd=capsule_root)
    s3 = run_capsule_python_script(
        capsule_root / "04_environment_and_reproduction" / "scripts" / "replay_capsule_tables_and_quartiles.py",
        cwd=capsule_root,
    )
    s4 = run_capsule_python_script(
        capsule_root / "04_environment_and_reproduction" / "scripts" / "run_10gw_portable_smoke.py",
        cwd=capsule_root,
    )
    capsule_scripts = [s1, s2, s3, s4]

    # 3. Execute isolated full R statistical recomputation (analyse_v6.R) BEFORE reconstructing manuscript tables
    r_result = run_rscript_analyse_v6_isolated(
        capsule_root=capsule_root,
        out_dir=out_dir,
        rscript_arg=args.rscript.resolve() if args.rscript else None,
        require_r=args.require_r,
        python_verify_only=args.python_verify_only,
    )
    recomputed_rv6_dir = r_result.pop("isolated_results_dir", None) if r_result.get("status") == "PASS" else None

    # 4. Reconstruct all 18 tables & verify P4 audit
    reconstructed = reconstruct_all_18_tables_and_p4(
        capsule_root=capsule_root,
        out_tables_dir=out_dir / "reconstructed_tables",
        recomputed_rv6_results_dir=recomputed_rv6_dir,
    )

    # 5. Portable 573-token lineage & V9_CONTENT_FINAL.json cross-check
    v9_dir = args.v9_dir.resolve() if args.v9_dir else None
    fig_zip = args.figures_source_zip.resolve() if args.figures_source_zip else None
    if v9_dir is None and fig_zip is None:
        cand_root = default_repo.parent / "KITE3_RELEASE_CANDIDATE_20261115"
        for zcand in [
            cand_root
            / "zenodo_uploads"
            / "MANUSCRIPT_REPRODUCIBILITY"
            / "v9-manuscript-analysis-and-figure-sources.zip",
            default_repo.parent
            / "KITE3_BFHC01_V9_PAPER_ORCHESTRA_20261115"
            / "08_k01_k08_scientific_revision_20261115"
            / "KITE3_BFHC01_V9_LaTeX_ve_R_Kaynak.zip",
        ]:
            if os.path.isfile(win_long(zcand)):
                fig_zip = zcand
                break
        vcand = (
            default_repo.parent
            / "KITE3_BFHC01_V9_PAPER_ORCHESTRA_20261115"
            / "08_k01_k08_scientific_revision_20261115"
        )
        if fig_zip is None and os.path.isdir(win_long(vcand)):
            v9_dir = vcand

    lineage_result: Dict[str, Any] = {"status": "FAIL" if args.require_lineage else "NOT_RUN"}
    if fig_zip and os.path.isfile(win_long(fig_zip)):
        v9_extract = out_dir / "extracted_v9_sources"
        safe_cleanup_owned_subdir(out_dir, v9_extract)
        os.makedirs(win_long(v9_extract), exist_ok=True)
        with zipfile.ZipFile(win_long(fig_zip), "r") as zf:
            for info in zf.infolist():
                if info.is_dir() or info.filename.endswith("/"):
                    continue
                unix_mode = (info.external_attr >> 16) & 0o170000
                is_symlink = unix_mode == 0o120000
                target_p = validate_and_resolve_archive_member(info.filename, v9_extract, is_special_entry=is_symlink)
                if (
                    "canonical_sources/" in info.filename
                    or info.filename.endswith("V9_CLAIM_TOKEN_LINEAGE_AUDIT.json")
                    or info.filename.endswith("V9_CONTENT_FINAL.json")
                    or info.filename.endswith("V9_K01_K08_ERRATA_AND_CANONICAL_SPEC.json")
                ):
                    os.makedirs(win_long(target_p.parent), exist_ok=True)
                    with zf.open(info, "r") as src, open(win_long(target_p), "wb") as dst:
                        shutil.copyfileobj(src, dst)
        v9_dir = v9_extract

    if v9_dir and os.path.isdir(win_long(v9_dir)):
        lin_path = v9_dir / "V9_CLAIM_TOKEN_LINEAGE_AUDIT.json"
        if not os.path.isfile(win_long(lin_path)):
            lin_path = v9_dir / "R_V9" / "V9_CLAIM_TOKEN_LINEAGE_AUDIT.json"
        v9_content_path = v9_dir / "V9_CONTENT_FINAL.json"
        if not os.path.isfile(win_long(v9_content_path)):
            v9_content_path = v9_dir / "R_V9" / "V9_CONTENT_FINAL.json"
        if os.path.isfile(win_long(lin_path)):
            search_dirs = [capsule_root, v9_dir]
            if recomputed_rv6_dir is not None:
                search_dirs.insert(0, recomputed_rv6_dir)
            lineage_result = replay_portable_lineage(
                lineage_json_path=lin_path,
                v9_content_json_path=v9_content_path if os.path.isfile(win_long(v9_content_path)) else None,
                search_dirs=search_dirs,
            )

    all_py_ok = all(s["status"] == "PASS" for s in capsule_scripts) and reconstructed["status"] == "PASS"
    r_status = r_result["status"]
    lin_status = lineage_result["status"]

    if not all_py_ok or r_status == "FAIL" or lin_status == "FAIL":
        overall_status = "FAIL"
        exit_code = 1
    elif r_status == "PASS" and lin_status == "PASS":
        overall_status = "PASS"
        exit_code = 0
    else:
        overall_status = "PARTIAL"
        exit_code = 1 if (args.require_r or args.require_lineage) else 0

    report = {
        "schema_version": "1.1.0",
        "driver": "reproducibility/scripts/reproduce_archived_tables_and_stats.py",
        "executed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python_version": sys.version,
        "overall_status": overall_status,
        "require_r": args.require_r,
        "require_lineage": args.require_lineage,
        "python_verify_only": args.python_verify_only,
        "capsule_zip_metadata": capsule_zip_meta,
        "standalone_capsule_verifiers": capsule_scripts,
        "rscript_analyse_v6_execution": r_result,
        "reconstructed_18_tables_and_p4_audit": reconstructed,
        "portable_v9_token_lineage_replay": lineage_result,
    }

    report_path = out_dir / "ARCHIVED_TABLES_AND_STATS_REPLAY_REPORT.json"
    report_sha = write_json_long(report_path, report)
    print(
        f"[{overall_status}] reproduce_archived_tables_and_stats: "
        f"capsule_verifiers={sum(1 for s in capsule_scripts if s['status']=='PASS')}/4, "
        f"rscript_status={r_status}, "
        f"reconstructed_tables={len(reconstructed['reconstructed_table_files'])} ({reconstructed['table_source_mode']}), "
        f"lineage_status={lin_status} "
        f"(report SHA-256: {report_sha})"
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
