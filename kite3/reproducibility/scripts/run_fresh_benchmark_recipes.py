#!/usr/bin/env python3
"""
KITE3 v1.1.0-bfhc01 — Relocatable Path-2 Fresh Benchmark Recipe Generator & Validator.

Generates relocatable, parser-validated Path-2 execution plans and real KITE3 batch JSON
manifests (`generated_manifests/*.json`) for:
  1. `fbench`: 1,396 runnable tasks x 3 seeds (`20261201, 20261202, 20261203` = 4,188 jobs per arm)
     from `fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz` (`<PDB_ID>/{receptor.pdb, query.sdf, box.json}`).
  2. `external60`: 60 PDB-ID-disjoint complexes x 3 seeds (`42, 142, 242` = 180 jobs per arm)
     from `external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz`
     (`prepared_cases/<CASE_ID>/{receptor.pdb, query.sdf, box.json, receptor.pdbqt, ligand.pdbqt, pb22_receptor.pdb}`).
  3. `r06_speed96`: 96 stratified complexes (32 `similar` + 32 `known_target_new_ligand` + 32 `new_target`)
     at fixed seed `20261201` read from `SPEED_BENCHMARK_FROZEN_PLAN.json` inside
     `KITE3_BFHC01_V9_Reproducibility_Capsule.zip`, covering the 4 executable KITE3 arms
     (`CPU_1_KITE3_ARM_A_4X2`, `CPU_2_KITE3_C1_4X2`, `HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU`,
     `HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU`) and the 4 `recipe_only_manual` comparator arms.
  4. `dev271`: Bundled `1A30` smoke fixture (`fixtures/1a30/{receptor.pdb, query.sdf, box.json}`,
     `seed = 20261201`) plus the full 271-complex `CASF-2016` (`seeds = [2026, 2027, 2028]`)
     protocol labeled `recipe_only_requires_licensed_casf2016`.

Every emitted KITE3 command is validated in-process (`0` subprocesses) via
`launcher.kite3_cli.build_arg_parser().parse_args(...)` and `normalize_mode(...)`,
and every generated batch manifest JSON is validated via `launcher.kite3_cli.load_batch_manifest(...)`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import shlex
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

FALLBACK_R06_SPEED96_PDB_IDS: List[str] = [
    "10HA", "28UW", "30XM", "38LJ", "44SL", "7GUD", "7XX4", "7Y4G", "7YC7", "7ZIA",
    "8A0N", "8A12", "8AQ8", "8B5M", "8BAW", "8BAX", "8BDB", "8BJI", "8BV3", "8BXL",
    "8C0U", "8C8V", "8CGA", "8CNT", "8CP7", "8CPL", "8CRD", "8DML", "8DZM", "8E4A",
    "8E5H", "8EGZ", "10GW", "10KA", "10LR", "10RY", "11LJ", "12EZ", "13AH", "21LN",
    "21NJ", "21NL", "22MJ", "23FW", "24UH", "24WC", "27RA", "27RC", "28HS", "28IT",
    "28JN", "28WF", "29AH", "29LK", "29LM", "29LO", "29LR", "29LX", "29SJ", "29TM",
    "29TN", "31HP", "31WB", "32QO", "10QH", "10QV", "11AP", "11BM", "12AV", "12EM",
    "13LZ", "13SJ", "13SL", "13UN", "13UP", "13XS", "13YQ", "13YY", "21II", "21ZF",
    "22AP", "23KS", "24AO", "24AP", "24AQ", "24XI", "24YQ", "26DI", "27GY", "27JO",
    "29MQ", "29MV", "29ZM", "31GL", "35TM", "36CV",
]

FALLBACK_EXTERNAL60_CASE_IDS: List[str] = [
    "7ZGD_IUC", "8C8C_U1U", "8PNH_TSA", "8SIX_ZXP", "9HCQ_JHJ", "9RF5_8D5", "8A3A_KYR",
    "9EED_12C", "8G3C_YJN", "8T5K_YGI", "8OGC_VMZ", "8V17_Y4X", "9VOD_CC9", "7ZKX_IXQ",
    "7FU4_YMO", "8QVG_6N8", "9TSM_8VI", "8HO4_XUH", "8D24_3FD", "8BJE_WRL", "9T0H_H9F",
    "8TRY_QU0", "8CJU_UKU", "8C5Q_TL0", "7QVL_GZI", "7TX2_KNX", "8UWP_XRU", "8W4T_VZF",
    "8SVT_WU6", "7UBT_MIW", "8GZC_KQO", "7ZYM_6GY", "9TMX_FB8", "8P29_WJC", "8P08_WAZ",
    "8X2O_6IL", "8BJU_QT9", "8C6O_CZH", "8HE7_1WI", "9XZB_XM3", "8Q32_IW0", "8SZE_TOP",
    "8Q1Z_IKD", "8C25_JU9", "7UDQ_MVS", "8RQ8_QFC", "8IT5_QAI", "7UFY_N8I", "8F4Z_CLQ",
    "7VA1_5YP", "8TBA_ZMX", "8C7X_TXV", "8AAO_LN2", "7XMK_GO4", "8WTF_8CG", "8PFF_YJF",
    "8ILU_Q1L", "8E72_USL", "8V67_YH9", "8RW0_JQ9",
]

CANONICAL_MODES = ("C1", "A", "C1+CNN", "A+CNN")
FORBIDDEN_LEGACY_ENTRYPOINT = "kite3_" + "dock.py"
FORBIDDEN_LEGACY_FLAGS = ("--platform", "--box-json")
FORBIDDEN_LEGACY_MODES = ("c1_native", "a_native", "c1_cnn", "a_cnn")

EXPECTED_PRESETS = {
    "C1": "presets/c1.json",
    "A": "presets/a.json",
    "C1+CNN": "presets/c1_cnn.json",
    "A+CNN": "presets/a_cnn.json",
}

EXPECTED_WEIGHTS = {
    "main_calibrated_weights": (
        "weights/src/calibrated_weights.json",
        2608,
        "5c4df40f36528ada67d18efbd5a5d89c12bb1fdf5842f260ef96d2a136a7666c",
    ),
    "track2_calibrated_weights": (
        "weights/src/track2/calibrated_weights.json",
        2783,
        "ebc7e71a317bbc7359c4a562d6576fc21e8a9389101ddea420e97b5e2e92b69b",
    ),
}

COHORT_SEEDS = {
    "fbench": [20261201, 20261202, 20261203],
    "external60": [42, 142, 242],
    "dev271": [2026, 2027, 2028],
    "r06_speed96": [20261201],
    "smoke_1a30": [20261201],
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


def load_kite3_cli_module(repo_root: Path):
    cli_path = (repo_root / "launcher" / "kite3_cli.py").resolve()
    if not os.path.isfile(win_long(cli_path)):
        raise FileNotFoundError(f"Required portable CLI entrypoint not found: '{cli_path}'")
    repo_str = str(repo_root.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    spec = importlib.util.spec_from_file_location("kite3_cli_loaded", str(cli_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec from '{cli_path}'")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def format_posix_command(argv: Sequence[str]) -> str:
    return shlex.join([str(x) for x in argv])


def format_powershell_token(token: str) -> str:
    s = str(token)
    if s and all(c.isalnum() or c in "-_./:\\+" for c in s):
        return s
    escaped = s.replace("`", "``").replace('"', '`"').replace("$", "`$")
    return f'"{escaped}"'


def format_powershell_command(argv: Sequence[str]) -> str:
    tokens = [format_powershell_token(str(x)) for x in argv]
    if tokens and tokens[0].startswith('"'):
        return "& " + " ".join(tokens)
    return " ".join(tokens)


def validate_kite3_command_argv(
    cmd_argv: Sequence[str],
    parser: Optional[argparse.ArgumentParser] = None,
    normalize_mode_fn=None,
) -> Dict[str, Any]:
    """
    Validate a KITE3 command argv token list in-process (`0` subprocesses) using
    `launcher.kite3_cli.build_arg_parser().parse_args(...)` and `normalize_mode(...)`.
    Explicitly rejects legacy/invalid entrypoints, unsupported flags (`--platform`,
    `--box-json`), or non-canonical mode strings.
    """
    argv_list = [str(x) for x in cmd_argv]
    if len(argv_list) < 3:
        raise ValueError(f"KITE3 command argv too short: {argv_list!r}")

    for tok in argv_list:
        if FORBIDDEN_LEGACY_ENTRYPOINT in tok.lower():
            raise ValueError(f"Legacy invalid entrypoint '{FORBIDDEN_LEGACY_ENTRYPOINT}' is forbidden: {tok!r}")
        for bad_flag in FORBIDDEN_LEGACY_FLAGS:
            if tok == bad_flag or tok.startswith(bad_flag + "="):
                raise ValueError(f"Unsupported legacy flag '{bad_flag}' in KITE3 command: {tok!r}")

    script_name = Path(argv_list[1]).name
    if script_name != "kite3_cli.py":
        raise ValueError(
            f"KITE3 command must invoke 'launcher/kite3_cli.py', got script '{argv_list[1]}'"
        )

    if parser is None or normalize_mode_fn is None:
        default_repo = Path(__file__).resolve().parent.parent.parent
        mod = load_kite3_cli_module(default_repo)
        if parser is None:
            parser = mod.build_arg_parser()
        if normalize_mode_fn is None:
            normalize_mode_fn = mod.normalize_mode

    cli_args = argv_list[2:]
    # Reject raw legacy mode strings even before normalization
    for idx, tok in enumerate(cli_args):
        if tok in ("--mode", "-m") and idx + 1 < len(cli_args):
            raw_m = cli_args[idx + 1]
            if raw_m in FORBIDDEN_LEGACY_MODES or raw_m not in CANONICAL_MODES:
                raise ValueError(
                    f"KITE3 recipe --mode must be one of {CANONICAL_MODES}, got '{raw_m}'"
                )
        elif tok.startswith("--mode="):
            raw_m = tok.split("=", 1)[1]
            if raw_m in FORBIDDEN_LEGACY_MODES or raw_m not in CANONICAL_MODES:
                raise ValueError(
                    f"KITE3 recipe --mode must be one of {CANONICAL_MODES}, got '{raw_m}'"
                )

    err_buf = io.StringIO()
    old_stderr = sys.stderr
    try:
        sys.stderr = err_buf
        parsed = parser.parse_args(cli_args)
    except SystemExit as exc:
        raise ValueError(
            f"build_arg_parser().parse_args rejected command {cli_args!r}: {err_buf.getvalue().strip()}"
        ) from exc
    finally:
        sys.stderr = old_stderr

    norm_mode = normalize_mode_fn(parsed.mode)
    if norm_mode not in CANONICAL_MODES or parsed.mode not in CANONICAL_MODES:
        raise ValueError(f"Invalid mode '{parsed.mode}' (normalized='{norm_mode}')")

    sub = parsed.subcommand
    if sub == "doctor" or parsed.check_env:
        pass
    elif sub == "batch" or parsed.manifest:
        if not parsed.manifest or not str(parsed.manifest).strip():
            raise ValueError("Batch command is missing required --manifest")
        if not parsed.out_dir or not str(parsed.out_dir).strip():
            raise ValueError("Batch command is missing required --out-dir")
    elif sub == "run" or sub is None:
        if not (parsed.receptor and parsed.ligand and parsed.box):
            raise ValueError("Single-job 'run' command requires --receptor, --ligand, and --box")
        if not (parsed.out_dir or parsed.out):
            raise ValueError("Single-job 'run' command requires --out-dir or --out")
        lig_lower = Path(str(parsed.ligand)).name.lower()
        if "kristal_ligand" in lig_lower or "crystal_ligand" in lig_lower:
            raise ValueError(
                f"Runtime leakage guard: crystal ligand '{parsed.ligand}' must never be passed as --ligand"
            )
    else:
        raise ValueError(f"Unsupported subcommand: {sub!r}")

    return {
        "valid": True,
        "subcommand": sub or ("batch" if parsed.manifest else "run"),
        "mode": norm_mode,
        "seed": parsed.seed,
        "threads": parsed.threads,
        "workers": parsed.workers,
        "receptor": parsed.receptor,
        "ligand": parsed.ligand,
        "box": parsed.box,
        "manifest": parsed.manifest,
        "out_dir": parsed.out_dir,
        "reuse_stage1_dir": parsed.reuse_stage1_dir,
        "cpu_affinity": parsed.cpu_affinity,
    }


def make_kite3_command_entry(
    cmd_argv: Sequence[str],
    parser: argparse.ArgumentParser,
    normalize_mode_fn,
    description: str,
    execution_status_label: str = "executable_via_kite3_cli",
) -> Dict[str, Any]:
    argv_list = [str(x) for x in cmd_argv]
    parsed_meta = validate_kite3_command_argv(argv_list, parser=parser, normalize_mode_fn=normalize_mode_fn)
    return {
        "description": description,
        "execution_status_label": execution_status_label,
        "cmd_argv": argv_list,
        "posix_shell_command": format_posix_command(argv_list),
        "powershell_command": format_powershell_command(argv_list),
        "parser_validation": parsed_meta,
    }


def discover_archives(
    repo_root: Path,
    repro_root: Optional[Path],
    fbench_inputs_tar: Optional[Path],
    external60_inputs_tar: Optional[Path],
    capsule_zip: Optional[Path],
) -> Dict[str, Optional[Path]]:
    if repro_root is None:
        for p in (
            repo_root / "zenodo_uploads" / "MANUSCRIPT_REPRODUCIBILITY",
            repo_root / "MANUSCRIPT_REPRODUCIBILITY",
        ):
            if os.path.isdir(win_long(p)):
                repro_root = p
                break

    if fbench_inputs_tar is None and repro_root is not None:
        fb_cands = [
            repro_root / "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz",
            repro_root.parent / "fbench_dataset" / "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz",
        ]
        for c in fb_cands:
            if os.path.isfile(win_long(c)):
                fbench_inputs_tar = c
                break

    if external60_inputs_tar is None and repro_root is not None:
        ext_cand = repro_root / "external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz"
        if os.path.isfile(win_long(ext_cand)):
            external60_inputs_tar = ext_cand

    if capsule_zip is None and repro_root is not None:
        cap_cand = repro_root / "KITE3_BFHC01_V9_Reproducibility_Capsule.zip"
        if os.path.isfile(win_long(cap_cand)):
            capsule_zip = cap_cand

    return {
        "repro_root": repro_root,
        "fbench_inputs_tar": fbench_inputs_tar,
        "external60_inputs_tar": external60_inputs_tar,
        "capsule_zip": capsule_zip,
    }


def inspect_fbench_inputs_tar(tar_path: Optional[Path]) -> Dict[str, Any]:
    if tar_path is None or not os.path.isfile(win_long(tar_path)):
        return {
            "tar_supplied": False,
            "tar_name": "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz",
            "verified_complex_count": 0,
            "pdb_ids": [],
            "status": "MISSING_ARCHIVE",
        }
    with tarfile.open(win_long(tar_path), "r:gz") as tf:
        names = set(tf.getnames())
        if "PREPARED_INPUTS_1396_MANIFEST.json" not in names:
            raise ValueError(f"Missing PREPARED_INPUTS_1396_MANIFEST.json in '{tar_path.name}'")
        manifest_obj = json.loads(tf.extractfile("PREPARED_INPUTS_1396_MANIFEST.json").read().decode("utf-8"))
        complexes = manifest_obj.get("complexes_1396", [])
        pdb_ids: List[str] = []
        missing_members: List[str] = []
        for entry in complexes:
            pid = str(entry["pdb_id"]).strip()
            pdb_ids.append(pid)
            for req in (f"{pid}/receptor.pdb", f"{pid}/query.sdf", f"{pid}/box.json"):
                if req not in names:
                    missing_members.append(req)
        ok = (len(pdb_ids) == 1396) and not missing_members
        return {
            "tar_supplied": True,
            "tar_name": tar_path.name,
            "total_tar_members": len(names),
            "verified_complex_count": len(pdb_ids),
            "missing_required_runtime_members": missing_members,
            "pdb_ids": pdb_ids,
            "member_layout": "<PDB_ID>/{receptor.pdb, query.sdf, box.json, kristal_ligand.sdf} + PREPARED_INPUTS_1396_MANIFEST.json",
            "status": "PASS" if ok else "FAIL",
        }


def inspect_external60_inputs_tar(tar_path: Optional[Path]) -> Dict[str, Any]:
    if tar_path is None or not os.path.isfile(win_long(tar_path)):
        return {
            "tar_supplied": False,
            "tar_name": "external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz",
            "verified_case_count": 0,
            "case_ids": [],
            "status": "MISSING_ARCHIVE",
        }
    with tarfile.open(win_long(tar_path), "r:gz") as tf:
        names = set(tf.getnames())
        if "FROZEN_EXTERNAL60_2X2_MANIFEST_PORTABLE.json" not in names:
            raise ValueError(f"Missing FROZEN_EXTERNAL60_2X2_MANIFEST_PORTABLE.json in '{tar_path.name}'")
        manifest_obj = json.loads(
            tf.extractfile("FROZEN_EXTERNAL60_2X2_MANIFEST_PORTABLE.json").read().decode("utf-8")
        )
        complexes = manifest_obj.get("complexes_60", [])
        case_ids: List[str] = []
        missing_members: List[str] = []
        for entry in complexes:
            cid = str(entry["complex_id"]).strip()
            case_ids.append(cid)
            for fn in (
                "receptor.pdb",
                "query.sdf",
                "box.json",
                "receptor.pdbqt",
                "ligand.pdbqt",
                "pb22_receptor.pdb",
            ):
                req = f"prepared_cases/{cid}/{fn}"
                if req not in names:
                    missing_members.append(req)
        ok = (len(case_ids) == 60) and not missing_members and (manifest_obj.get("seeds") == [42, 142, 242])
        return {
            "tar_supplied": True,
            "tar_name": tar_path.name,
            "total_tar_members": len(names),
            "verified_case_count": len(case_ids),
            "seeds": manifest_obj.get("seeds"),
            "missing_required_members": missing_members,
            "case_ids": case_ids,
            "member_layout": "FROZEN_EXTERNAL60_2X2_MANIFEST_PORTABLE.json + prepared_cases/<CASE_ID>/{receptor.pdb, query.sdf, box.json, receptor.pdbqt, ligand.pdbqt, pb22_receptor.pdb}",
            "status": "PASS" if ok else "FAIL",
        }


def inspect_r06_speed96_plan(
    capsule_zip: Optional[Path],
    fbench_pdb_ids: Sequence[str],
) -> Dict[str, Any]:
    if capsule_zip is None or not os.path.isfile(win_long(capsule_zip)):
        return {
            "capsule_supplied": False,
            "plan_relpath": "03_task_tables_and_ledgers/fbench_supp/SPEED_BENCHMARK_FROZEN_PLAN.json",
            "verified_case_count": 0,
            "fixed_seed": 20261201,
            "all_96_present_in_fbench_1396": False,
            "pdb_ids": [],
            "status": "MISSING_ARCHIVE",
        }
    with zipfile.ZipFile(win_long(capsule_zip), "r") as zf:
        entry = (
            "KITE3_BFHC01_V9_Reproducibility_Capsule/"
            "03_task_tables_and_ledgers/fbench_supp/SPEED_BENCHMARK_FROZEN_PLAN.json"
        )
        sb = json.loads(zf.read(entry).decode("utf-8"))
        cases = sb.get("cases_96", [])
        pdb_ids = [str(c["pdb_id"]).strip() for c in cases]
        strata_counts: Dict[str, int] = {}
        for c in cases:
            st = str(c.get("stratum_primary_cov05", "unknown"))
            strata_counts[st] = strata_counts.get(st, 0) + 1
        fixed_seed = int(sb.get("selection_protocol", {}).get("fixed_seed", 20261201))
        fb_set = set(fbench_pdb_ids)
        in_fbench = bool(fb_set) and all(p in fb_set for p in pdb_ids)
        ok = (
            len(pdb_ids) == 96
            and fixed_seed == 20261201
            and strata_counts.get("similar") == 32
            and strata_counts.get("known_target_new_ligand") == 32
            and strata_counts.get("new_target") == 32
            and in_fbench
        )
        return {
            "capsule_supplied": True,
            "plan_relpath": "03_task_tables_and_ledgers/fbench_supp/SPEED_BENCHMARK_FROZEN_PLAN.json",
            "verified_case_count": len(pdb_ids),
            "fixed_seed": fixed_seed,
            "strata_counts": strata_counts,
            "all_96_present_in_fbench_1396": in_fbench,
            "hardware_and_isolation_contract": sb.get("hardware_and_isolation_contract", {}),
            "benchmark_arms": list(sb.get("benchmark_arms", {}).keys()),
            "pdb_ids": pdb_ids,
            "status": "PASS" if ok else "MISSING_FBENCH_INPUTS_ARCHIVE",
        }


def write_and_validate_batch_manifest(
    manifest_path: Path,
    payload: Dict[str, Any],
    default_out_root: Path,
    expected_job_count: int,
    load_batch_manifest_fn,
) -> Dict[str, Any]:
    os.makedirs(win_long(manifest_path.parent), exist_ok=True)
    with open(win_long(manifest_path), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    parsed_jobs = load_batch_manifest_fn(manifest_path, default_out_root=default_out_root)
    if len(parsed_jobs) != expected_job_count:
        raise ValueError(
            f"Manifest '{manifest_path.name}' parsed {len(parsed_jobs)} jobs, expected {expected_job_count}"
        )
    return {
        "manifest_filename": manifest_path.name,
        "manifest_relpath": f"generated_manifests/{manifest_path.name}",
        "bytes": os.stat(win_long(manifest_path)).st_size,
        "sha256": sha256_file(manifest_path),
        "parsed_job_count": len(parsed_jobs),
        "expected_job_count": expected_job_count,
        "first_job_id": parsed_jobs[0]["job_id"] if parsed_jobs else None,
        "last_job_id": parsed_jobs[-1]["job_id"] if parsed_jobs else None,
        "load_batch_manifest_status": "PASS",
    }


def generate_all_batch_manifests(
    manifests_dir: Path,
    repo_root: Path,
    fbench_inputs_root_rel: str,
    external60_inputs_root_rel: str,
    out_dir: Path,
    fbench_pdb_ids: Sequence[str],
    external60_case_ids: Sequence[str],
    r06_pdb_ids: Sequence[str],
    load_batch_manifest_fn,
) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}

    # 1-3. F_Bench (1,396 complexes x 3 seeds = 4,188 jobs) — ONLY written when real 1,396 IDs are verified!
    if len(fbench_pdb_ids) == 1396:
        fb_stage1_jobs: List[Dict[str, Any]] = []
        fb_c1_cnn_jobs: List[Dict[str, Any]] = []
        fb_a_cnn_jobs: List[Dict[str, Any]] = []
        for pid in fbench_pdb_ids:
            rec = f"{fbench_inputs_root_rel}/{pid}/receptor.pdb"
            lig = f"{fbench_inputs_root_rel}/{pid}/query.sdf"
            box = f"{fbench_inputs_root_rel}/{pid}/box.json"
            for s in COHORT_SEEDS["fbench"]:
                jid = f"{pid}_seed{s}"
                base_job = {
                    "job_id": jid,
                    "complex_id": pid,
                    "seed": s,
                    "receptor": rec,
                    "ligand": lig,
                    "box": box,
                }
                fb_stage1_jobs.append(base_job)
                fb_c1_cnn_jobs.append(
                    {
                        **base_job,
                        "reuse_stage1_dir": f"../fbench/C1/{jid}",
                    }
                )
                fb_a_cnn_jobs.append(
                    {
                        **base_job,
                        "reuse_stage1_dir": f"../fbench/A/{jid}",
                    }
                )

        results["fbench_stage1_4188_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "fbench_stage1_4188_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "fbench",
                "stage": "stage1_native",
                "seeds": COHORT_SEEDS["fbench"],
                "total_jobs": len(fb_stage1_jobs),
                "jobs": fb_stage1_jobs,
            },
            default_out_root=out_dir / "fbench" / "C1",
            expected_job_count=4188,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )
        results["fbench_c1_cnn_4188_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "fbench_c1_cnn_4188_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "fbench",
                "stage": "stage2_c1_cnn",
                "seeds": COHORT_SEEDS["fbench"],
                "total_jobs": len(fb_c1_cnn_jobs),
                "jobs": fb_c1_cnn_jobs,
            },
            default_out_root=out_dir / "fbench" / "C1_CNN",
            expected_job_count=4188,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )
        results["fbench_a_cnn_4188_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "fbench_a_cnn_4188_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "fbench",
                "stage": "stage2_a_cnn",
                "seeds": COHORT_SEEDS["fbench"],
                "total_jobs": len(fb_a_cnn_jobs),
                "jobs": fb_a_cnn_jobs,
            },
            default_out_root=out_dir / "fbench" / "A_CNN",
            expected_job_count=4188,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )

    # 4-6. External-60 (60 complexes x 3 seeds [42, 142, 242] = 180 jobs) — ONLY written when real 60 cases are verified!
    if len(external60_case_ids) == 60:
        ext_stage1_jobs: List[Dict[str, Any]] = []
        ext_c1_cnn_jobs: List[Dict[str, Any]] = []
        ext_a_cnn_jobs: List[Dict[str, Any]] = []
        for cid in external60_case_ids:
            rec = f"{external60_inputs_root_rel}/prepared_cases/{cid}/receptor.pdb"
            lig = f"{external60_inputs_root_rel}/prepared_cases/{cid}/query.sdf"
            box = f"{external60_inputs_root_rel}/prepared_cases/{cid}/box.json"
            for s in COHORT_SEEDS["external60"]:
                jid = f"{cid}_seed{s}"
                base_job = {
                    "job_id": jid,
                    "complex_id": cid,
                    "seed": s,
                    "receptor": rec,
                    "ligand": lig,
                    "box": box,
                }
                ext_stage1_jobs.append(base_job)
                ext_c1_cnn_jobs.append(
                    {
                        **base_job,
                        "reuse_stage1_dir": f"../external60/C1/{jid}",
                    }
                )
                ext_a_cnn_jobs.append(
                    {
                        **base_job,
                        "reuse_stage1_dir": f"../external60/A/{jid}",
                    }
                )

        results["external60_stage1_180_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "external60_stage1_180_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "external60",
                "stage": "stage1_native",
                "seeds": COHORT_SEEDS["external60"],
                "total_jobs": len(ext_stage1_jobs),
                "jobs": ext_stage1_jobs,
            },
            default_out_root=out_dir / "external60" / "C1",
            expected_job_count=180,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )
        results["external60_c1_cnn_180_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "external60_c1_cnn_180_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "external60",
                "stage": "stage2_c1_cnn",
                "seeds": COHORT_SEEDS["external60"],
                "total_jobs": len(ext_c1_cnn_jobs),
                "jobs": ext_c1_cnn_jobs,
            },
            default_out_root=out_dir / "external60" / "C1_CNN",
            expected_job_count=180,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )
        results["external60_a_cnn_180_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "external60_a_cnn_180_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "external60",
                "stage": "stage2_a_cnn",
                "seeds": COHORT_SEEDS["external60"],
                "total_jobs": len(ext_a_cnn_jobs),
                "jobs": ext_a_cnn_jobs,
            },
            default_out_root=out_dir / "external60" / "A_CNN",
            expected_job_count=180,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )

    # 7-9. R06 Speed Benchmark (96 stratified complexes at seed = 20261201) — ONLY written when real 96 + 1,396 are verified!
    if len(r06_pdb_ids) == 96 and len(fbench_pdb_ids) == 1396:
        r06_stage1_jobs: List[Dict[str, Any]] = []
        r06_c1_cnn_jobs: List[Dict[str, Any]] = []
        r06_a_cnn_jobs: List[Dict[str, Any]] = []
        s_r06 = 20261201
        for pid in r06_pdb_ids:
            rec = f"{fbench_inputs_root_rel}/{pid}/receptor.pdb"
            lig = f"{fbench_inputs_root_rel}/{pid}/query.sdf"
            box = f"{fbench_inputs_root_rel}/{pid}/box.json"
            jid = f"{pid}_seed{s_r06}"
            base_job = {
                "job_id": jid,
                "complex_id": pid,
                "seed": s_r06,
                "receptor": rec,
                "ligand": lig,
                "box": box,
            }
            r06_stage1_jobs.append(base_job)
            r06_c1_cnn_jobs.append(
                {
                    **base_job,
                    "reuse_stage1_dir": f"../r06_speed96/CPU_2_KITE3_C1_4X2/{jid}",
                }
            )
            r06_a_cnn_jobs.append(
                {
                    **base_job,
                    "reuse_stage1_dir": f"../r06_speed96/CPU_1_KITE3_ARM_A_4X2/{jid}",
                }
            )

        results["r06_speed96_seed20261201_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "r06_speed96_seed20261201_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "r06_speed96",
                "stage": "stage1_native",
                "seeds": [s_r06],
                "total_jobs": len(r06_stage1_jobs),
                "jobs": r06_stage1_jobs,
            },
            default_out_root=out_dir / "r06_speed96" / "CPU_2_KITE3_C1_4X2",
            expected_job_count=96,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )
        results["r06_speed96_c1_cnn_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "r06_speed96_c1_cnn_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "r06_speed96",
                "stage": "stage2_c1_cnn",
                "seeds": [s_r06],
                "total_jobs": len(r06_c1_cnn_jobs),
                "jobs": r06_c1_cnn_jobs,
            },
            default_out_root=out_dir / "r06_speed96" / "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
            expected_job_count=96,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )
        results["r06_speed96_a_cnn_jobs.json"] = write_and_validate_batch_manifest(
            manifests_dir / "r06_speed96_a_cnn_jobs.json",
            {
                "schema_version": "1.0.0",
                "suite": "r06_speed96",
                "stage": "stage2_a_cnn",
                "seeds": [s_r06],
                "total_jobs": len(r06_a_cnn_jobs),
                "jobs": r06_a_cnn_jobs,
            },
            default_out_root=out_dir / "r06_speed96" / "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
            expected_job_count=96,
            load_batch_manifest_fn=load_batch_manifest_fn,
        )

    # 10. DEV-271 bundled 1A30 smoke job
    fix_1a30 = repo_root / "fixtures" / "1a30"
    try:
        rel_fix = os.path.relpath(str(fix_1a30.resolve()), str(manifests_dir.resolve())).replace("\\", "/")
    except ValueError:
        rel_fix = "<REPO_ROOT>/fixtures/1a30"
    smoke_jobs = [
        {
            "job_id": "1A30_seed20261201",
            "complex_id": "1A30",
            "seed": 20261201,
            "receptor": f"{rel_fix}/receptor.pdb",
            "ligand": f"{rel_fix}/query.sdf",
            "box": f"{rel_fix}/box.json",
        }
    ]
    results["dev271_smoke_1a30_job.json"] = write_and_validate_batch_manifest(
        manifests_dir / "dev271_smoke_1a30_job.json",
        {
            "schema_version": "1.0.0",
            "suite": "dev271_smoke_1a30",
            "stage": "stage1_native",
            "seeds": [20261201],
            "total_jobs": 1,
            "jobs": smoke_jobs,
        },
        default_out_root=out_dir / "dev271_smoke_1a30" / "C1",
        expected_job_count=1,
        load_batch_manifest_fn=load_batch_manifest_fn,
    )

    return results


def build_suite_recipes(
    suite: str,
    cli_rel: str,
    fbench_inputs_root: str,
    external60_inputs_root: str,
    out_root_rel: str,
    gnina_bin_str: str,
    gnina_env_str: Optional[str],
    wsl_distro_str: Optional[str],
    parser: argparse.ArgumentParser,
    normalize_mode_fn,
) -> Dict[str, Any]:
    cnn_extra: List[str] = ["--gnina-bin", gnina_bin_str]
    if gnina_env_str:
        cnn_extra.extend(["--gnina-env-json", gnina_env_str])
    if wsl_distro_str:
        cnn_extra.extend(["--wsl-distro", wsl_distro_str])

    if suite == "fbench":
        sample_pid = "10GW"
        s0 = 20261201
        cmds = {
            "doctor_preflight": make_kite3_command_entry(
                ["python", cli_rel, "doctor", "--json-out", f"{out_root_rel}/fbench/doctor_preflight.json"],
                parser,
                normalize_mode_fn,
                "Non-docking environment, weights, and binary SHA-256 preflight check.",
            ),
            "single_job_c1": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "C1",
                    "--receptor", f"{fbench_inputs_root}/{sample_pid}/receptor.pdb",
                    "--ligand", f"{fbench_inputs_root}/{sample_pid}/query.sdf",
                    "--box", f"{fbench_inputs_root}/{sample_pid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--out-dir", f"{out_root_rel}/fbench/C1/{sample_pid}_seed{s0}",
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex KITE3 Stage-1 C1 native run on {sample_pid} (seed {s0}).",
            ),
            "single_job_a": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "A",
                    "--receptor", f"{fbench_inputs_root}/{sample_pid}/receptor.pdb",
                    "--ligand", f"{fbench_inputs_root}/{sample_pid}/query.sdf",
                    "--box", f"{fbench_inputs_root}/{sample_pid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--out-dir", f"{out_root_rel}/fbench/A/{sample_pid}_seed{s0}",
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex KITE3 Stage-1 Arm A native run on {sample_pid} (seed {s0}).",
            ),
            "single_job_c1_cnn": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "C1+CNN",
                    "--receptor", f"{fbench_inputs_root}/{sample_pid}/receptor.pdb",
                    "--ligand", f"{fbench_inputs_root}/{sample_pid}/query.sdf",
                    "--box", f"{fbench_inputs_root}/{sample_pid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--reuse-stage1-dir", f"{out_root_rel}/fbench/C1/{sample_pid}_seed{s0}",
                    "--out-dir", f"{out_root_rel}/fbench/C1_CNN/{sample_pid}_seed{s0}",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex KITE3 Stage-2 C1+CNN full pre-NMS pool --score_only rescoring on {sample_pid} (seed {s0}).",
            ),
            "single_job_a_cnn": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "A+CNN",
                    "--receptor", f"{fbench_inputs_root}/{sample_pid}/receptor.pdb",
                    "--ligand", f"{fbench_inputs_root}/{sample_pid}/query.sdf",
                    "--box", f"{fbench_inputs_root}/{sample_pid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--reuse-stage1-dir", f"{out_root_rel}/fbench/A/{sample_pid}_seed{s0}",
                    "--out-dir", f"{out_root_rel}/fbench/A_CNN/{sample_pid}_seed{s0}",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex KITE3 Stage-2 A+CNN full pre-NMS pool --score_only rescoring on {sample_pid} (seed {s0}).",
            ),
            "batch_c1_4188": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1",
                    "--manifest", f"{out_root_rel}/generated_manifests/fbench_stage1_4188_jobs.json",
                    "--out-dir", f"{out_root_rel}/fbench/C1",
                    "--threads", "2",
                    "--workers", "4",
                ],
                parser,
                normalize_mode_fn,
                "Full F_Bench 4,188-job (1,396 runnable tasks x 3 seeds) Stage-1 C1 batch campaign.",
            ),
            "batch_a_4188": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "A",
                    "--manifest", f"{out_root_rel}/generated_manifests/fbench_stage1_4188_jobs.json",
                    "--out-dir", f"{out_root_rel}/fbench/A",
                    "--threads", "2",
                    "--workers", "4",
                ],
                parser,
                normalize_mode_fn,
                "Full F_Bench 4,188-job (1,396 runnable tasks x 3 seeds) Stage-1 Arm A batch campaign.",
            ),
            "batch_c1_cnn_4188": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1+CNN",
                    "--manifest", f"{out_root_rel}/generated_manifests/fbench_c1_cnn_4188_jobs.json",
                    "--out-dir", f"{out_root_rel}/fbench/C1_CNN",
                    "--threads", "2",
                    "--workers", "4",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                "Full F_Bench 4,188-job Stage-2 C1+CNN batch campaign reusing Stage-1 C1 pools.",
            ),
            "batch_a_cnn_4188": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "A+CNN",
                    "--manifest", f"{out_root_rel}/generated_manifests/fbench_a_cnn_4188_jobs.json",
                    "--out-dir", f"{out_root_rel}/fbench/A_CNN",
                    "--threads", "2",
                    "--workers", "4",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                "Full F_Bench 4,188-job Stage-2 A+CNN batch campaign reusing Stage-1 Arm A pools.",
            ),
        }
        return {
            "suite": "fbench",
            "description": "F_Bench post-2023-06-01 benchmark (1,512 selected complexes in BFHC01_FROZEN_PANEL_MANIFEST_PORTABLE.json / 1,478 primary / 1,396 runnable x 3 seeds = 4,188 runs per arm; note that data/bench_f/{manifest.jsonl, selected.jsonl, selected_ids.txt} in fbench-v1.0.0-bfhc01-upstream-rcsb-raw-downloads.tar.gz contain 1,515 historical upstream selector rows/IDs prior to the final BFHC-01 1,512-complex freeze).",
            "supplied_input_archive": "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz",
            "member_layout": "<PDB_ID>/{receptor.pdb, query.sdf, box.json, kristal_ligand.sdf} + PREPARED_INPUTS_1396_MANIFEST.json",
            "seeds": COHORT_SEEDS["fbench"],
            "total_complexes": 1396,
            "total_jobs_per_arm": 4188,
            "generated_batch_manifests": [
                "generated_manifests/fbench_stage1_4188_jobs.json",
                "generated_manifests/fbench_c1_cnn_4188_jobs.json",
                "generated_manifests/fbench_a_cnn_4188_jobs.json",
            ],
            "kite3_commands": cmds,
            "comparator_protocols": {
                "autodock_vina_v1_2_7": {
                    "execution_status_label": "recipe_only_manual",
                    "version": "1.2.7",
                    "prep_requirement": "Meeko 0.8.0 ccd-rigid-zero-charge-v1 conversion from <PDB_ID>/{receptor.pdb, query.sdf} + box center/size from <PDB_ID>/box.json",
                    "cli_template": "vina --receptor <receptor.pdbqt> --ligand <query.pdbqt> --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1 --seed <SEED> --out <poses.pdbqt>",
                },
                "gnina_v1_3_3_standalone": {
                    "execution_status_label": "recipe_only_manual",
                    "version": "1.3.3 (gnina.cuda12.8.static, SHA-256 3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172)",
                    "cli_template_linux": "gnina -r <receptor.pdbqt> -l <query.sdf> --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 9 --seed <SEED> --cpu 1 -o <out.sdf> --log <gnina.log>",
                    "cli_template_windows_wsl2": "wsl.exe -d <distro> --exec <linux_gnina_bin> -r /mnt/<drive>/<rel_path>/receptor.pdbqt -l /mnt/<drive>/<rel_path>/query.sdf --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 9 --seed <SEED> --cpu 1 -o /mnt/<drive>/<rel_out>/out.sdf --log /mnt/<drive>/<rel_out>/gnina.log",
                    "flag_verification_note": "Verified across all 4,188 archived gnina.log headers: NO --cnn_scoring rescore flag is passed because GNINA 1.3.3 default built-in CNN ensemble runs automatically.",
                },
                "boltz_2_v2_2_1": {
                    "execution_status_label": "archived_harness_supplied_not_reexecuted_gpu",
                    "version": "2.2.1 (locked in boltz_2.2.1.lock)",
                    "supplied_bundles": [
                        "MANUSCRIPT_REPRODUCIBILITY/boltz_colab_package.tar.gz (SHA-256 9ce684d4a2f04dcfcb9b77b3be9e9321773425bdd060ccaf37b5182621d02763)",
                        "MANUSCRIPT_REPRODUCIBILITY/kite_benchf_msas.tar.gz (SHA-256 fcbe8e37a0c8b0cff78d6b86a92f68cc57a50a23cd8083e7916f41900afda523, 2,503 members / 1,251 unique sequences)",
                    ],
                    "harness_commands": [
                        "python boltz_package/boltz_runtime.py verify-msas --bundle <BOLTZ_PACKAGE_DIR> --msas <EXTRACTED_MSAS_DIR>",
                        "python boltz_package/boltz_runtime.py preflight --bundle <BOLTZ_PACKAGE_DIR> --msas <EXTRACTED_MSAS_DIR> --cache <BOLTZ_CACHE_DIR>",
                        "python boltz_package/boltz_runtime.py run --bundle <BOLTZ_PACKAGE_DIR> --msas <EXTRACTED_MSAS_DIR> --cache <BOLTZ_CACHE_DIR> --output <OUT_DIR> --gpu-class <LOCAL|L4|BIG>",
                    ],
                    "underlying_boltz_predict_cli": "boltz predict <case_dir> --cache <cache> --out_dir <raw_out> --seed <SEED> --no_kernels (binds msas/<sha1>.a3m referenced inside boltz_package/cases/<PDB_ID>.yaml across seeds = [20261201, 20261202, 20261203], recycling_steps=3, sampling_steps=200, diffusion_samples=1, rank 0)",
                },
            },
            "preprocessing_from_upstream_raw_downloads": {
                "upstream_raw_archive": "MANUSCRIPT_REPRODUCIBILITY/fbench-v1.0.0-bfhc01-upstream-rcsb-raw-downloads.tar.gz (3,793,776,930 B, SHA-256 8131fc5c82a0847e0dfb7c54847cd5a1e68ea8645447db91064bf6dfc8cc444c, 15,913 files: 15,520 data/bench_f/raw/*.cif.gz + 6 data/bench_f/*.jsonl/.txt where manifest.jsonl, selected.jsonl, and selected_ids.txt contain 1,515 historical upstream selector rows/IDs prior to the frozen BFHC-01 1,512-complex panel)",
                "curation_and_selector_archive": "fbench_dataset/fbench-v1.0.0-bfhc01-manifests-curation-and-reconstruction.zip (selector_final_frozen.py, protocol_freeze.json, and BFHC01_FROZEN_PANEL_MANIFEST_PORTABLE.json with 1,512 selected / 1,478 primary / 1,396 runnable complexes)",
                "relocatable_reconstruction_recipe": "Extract fbench-v1.0.0-bfhc01-upstream-rcsb-raw-downloads.tar.gz and fbench-v1.0.0-bfhc01-manifests-curation-and-reconstruction.zip into a working directory and run python <EXTRACTED_MANIFESTS_DIR>/reconstruct_crystal_references.py --raw-cif-dir <EXTRACTED_RAW_DIR>/data/bench_f/raw --prepared-inputs-dir <FBENCH_INPUTS_ROOT> --out-dir <RECONSTRUCTED_OUT_DIR>.",
            },
        }

    if suite == "external60":
        sample_cid = "7ZGD_IUC"
        s0 = 42
        cmds = {
            "single_job_c1": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "C1",
                    "--receptor", f"{external60_inputs_root}/prepared_cases/{sample_cid}/receptor.pdb",
                    "--ligand", f"{external60_inputs_root}/prepared_cases/{sample_cid}/query.sdf",
                    "--box", f"{external60_inputs_root}/prepared_cases/{sample_cid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--out-dir", f"{out_root_rel}/external60/C1/{sample_cid}_seed{s0}",
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex External-60 Stage-1 C1 run on {sample_cid} (seed {s0}).",
            ),
            "single_job_a": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "A",
                    "--receptor", f"{external60_inputs_root}/prepared_cases/{sample_cid}/receptor.pdb",
                    "--ligand", f"{external60_inputs_root}/prepared_cases/{sample_cid}/query.sdf",
                    "--box", f"{external60_inputs_root}/prepared_cases/{sample_cid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--out-dir", f"{out_root_rel}/external60/A/{sample_cid}_seed{s0}",
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex External-60 Stage-1 Arm A run on {sample_cid} (seed {s0}).",
            ),
            "single_job_c1_cnn": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "C1+CNN",
                    "--receptor", f"{external60_inputs_root}/prepared_cases/{sample_cid}/receptor.pdb",
                    "--ligand", f"{external60_inputs_root}/prepared_cases/{sample_cid}/query.sdf",
                    "--box", f"{external60_inputs_root}/prepared_cases/{sample_cid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--reuse-stage1-dir", f"{out_root_rel}/external60/C1/{sample_cid}_seed{s0}",
                    "--out-dir", f"{out_root_rel}/external60/C1_CNN/{sample_cid}_seed{s0}",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex External-60 Stage-2 C1+CNN rescoring on {sample_cid} (seed {s0}).",
            ),
            "single_job_a_cnn": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "A+CNN",
                    "--receptor", f"{external60_inputs_root}/prepared_cases/{sample_cid}/receptor.pdb",
                    "--ligand", f"{external60_inputs_root}/prepared_cases/{sample_cid}/query.sdf",
                    "--box", f"{external60_inputs_root}/prepared_cases/{sample_cid}/box.json",
                    "--seed", str(s0),
                    "--threads", "2",
                    "--reuse-stage1-dir", f"{out_root_rel}/external60/A/{sample_cid}_seed{s0}",
                    "--out-dir", f"{out_root_rel}/external60/A_CNN/{sample_cid}_seed{s0}",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                f"Single-complex External-60 Stage-2 A+CNN rescoring on {sample_cid} (seed {s0}).",
            ),
            "batch_c1_180": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1",
                    "--manifest", f"{out_root_rel}/generated_manifests/external60_stage1_180_jobs.json",
                    "--out-dir", f"{out_root_rel}/external60/C1",
                    "--threads", "2",
                    "--workers", "4",
                ],
                parser,
                normalize_mode_fn,
                "External-60 180-job (60 complexes x seeds 42, 142, 242) Stage-1 C1 batch campaign.",
            ),
            "batch_a_180": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "A",
                    "--manifest", f"{out_root_rel}/generated_manifests/external60_stage1_180_jobs.json",
                    "--out-dir", f"{out_root_rel}/external60/A",
                    "--threads", "2",
                    "--workers", "4",
                ],
                parser,
                normalize_mode_fn,
                "External-60 180-job (60 complexes x seeds 42, 142, 242) Stage-1 Arm A batch campaign.",
            ),
            "batch_c1_cnn_180": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1+CNN",
                    "--manifest", f"{out_root_rel}/generated_manifests/external60_c1_cnn_180_jobs.json",
                    "--out-dir", f"{out_root_rel}/external60/C1_CNN",
                    "--threads", "2",
                    "--workers", "4",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                "External-60 180-job Stage-2 C1+CNN batch campaign reusing Stage-1 C1 pools.",
            ),
            "batch_a_cnn_180": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "A+CNN",
                    "--manifest", f"{out_root_rel}/generated_manifests/external60_a_cnn_180_jobs.json",
                    "--out-dir", f"{out_root_rel}/external60/A_CNN",
                    "--threads", "2",
                    "--workers", "4",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                "External-60 180-job Stage-2 A+CNN batch campaign reusing Stage-1 Arm A pools.",
            ),
        }
        return {
            "suite": "external60",
            "description": "External-60 PDB-ID-disjoint benchmark (60 complexes x 3 seeds [42, 142, 242] = 180 unique complex-seed tasks; 720 KITE3 2x2 evaluation slots + 540 baseline cells = 1,260 wide-table cells).",
            "supplied_input_archive": "MANUSCRIPT_REPRODUCIBILITY/external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz",
            "member_layout": "FROZEN_EXTERNAL60_2X2_MANIFEST_PORTABLE.json + prepared_cases/<CASE_ID>/{receptor.pdb, query.sdf, box.json, receptor.pdbqt, ligand.pdbqt, pb22_receptor.pdb}",
            "seeds": COHORT_SEEDS["external60"],
            "total_complexes": 60,
            "total_jobs_per_arm": 180,
            "generated_batch_manifests": [
                "generated_manifests/external60_stage1_180_jobs.json",
                "generated_manifests/external60_c1_cnn_180_jobs.json",
                "generated_manifests/external60_a_cnn_180_jobs.json",
            ],
            "kite3_commands": cmds,
            "comparator_protocols": {
                "autodock_vina_v1_2_7": {
                    "execution_status_label": "recipe_only_manual",
                    "supplied_pdbqt_inputs": "prepared_cases/<CASE_ID>/{receptor.pdbqt, ligand.pdbqt} + box.json",
                    "cli_template": "vina --receptor prepared_cases/<CASE_ID>/receptor.pdbqt --ligand prepared_cases/<CASE_ID>/ligand.pdbqt --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1 --seed <SEED> --out <poses.pdbqt>",
                },
                "quickvina2_v2_1": {
                    "execution_status_label": "recipe_only_manual",
                    "supplied_pdbqt_inputs": "prepared_cases/<CASE_ID>/{receptor.pdbqt, ligand.pdbqt} + box.json",
                    "cli_template": "qvina2 --receptor prepared_cases/<CASE_ID>/receptor.pdbqt --ligand prepared_cases/<CASE_ID>/ligand.pdbqt --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1 --seed <SEED> --out <poses.pdbqt>",
                },
            },
        }

    if suite == "r06_speed96":
        cmds = {
            "CPU_1_KITE3_ARM_A_4X2": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "A",
                    "--manifest", f"{out_root_rel}/generated_manifests/r06_speed96_seed20261201_jobs.json",
                    "--out-dir", f"{out_root_rel}/r06_speed96/CPU_1_KITE3_ARM_A_4X2",
                    "--threads", "2",
                    "--workers", "4",
                    "--cpu-affinity", "0,2,4,6,8,10,12,14",
                ],
                parser,
                normalize_mode_fn,
                "R06 Arm CPU_1_KITE3_ARM_A_4X2: 96 stratified complexes at seed 20261201 (4 workers x 2 Rayon threads, optional 8 P-core affinity 0x00005555).",
            ),
            "CPU_2_KITE3_C1_4X2": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1",
                    "--manifest", f"{out_root_rel}/generated_manifests/r06_speed96_seed20261201_jobs.json",
                    "--out-dir", f"{out_root_rel}/r06_speed96/CPU_2_KITE3_C1_4X2",
                    "--threads", "2",
                    "--workers", "4",
                    "--cpu-affinity", "0,2,4,6,8,10,12,14",
                ],
                parser,
                normalize_mode_fn,
                "R06 Arm CPU_2_KITE3_C1_4X2: 96 stratified complexes at seed 20261201 (4 workers x 2 Rayon threads, optional 8 P-core affinity 0x00005555).",
            ),
            "HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "A+CNN",
                    "--manifest", f"{out_root_rel}/generated_manifests/r06_speed96_a_cnn_jobs.json",
                    "--out-dir", f"{out_root_rel}/r06_speed96/HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
                    "--threads", "2",
                    "--workers", "4",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                "R06 Arm HYBRID_1_ARM_A_4X2_PLUS_GNINA_SCORE_ONLY_8GPU (separate_stage_functional_recipe): Stage-2 A+CNN rescoring on the 96 stratified complexes reusing Stage-1 pools. Do NOT compare Stage-2-only batch_wall_seconds directly against contiguous E2E HYBRID_1 manuscript wall-clock values.",
                execution_status_label="separate_stage_functional_recipe",
            ),
            "HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1+CNN",
                    "--manifest", f"{out_root_rel}/generated_manifests/r06_speed96_c1_cnn_jobs.json",
                    "--out-dir", f"{out_root_rel}/r06_speed96/HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU",
                    "--threads", "2",
                    "--workers", "4",
                    *cnn_extra,
                ],
                parser,
                normalize_mode_fn,
                "R06 Arm HYBRID_2_C1_4X2_PLUS_GNINA_SCORE_ONLY_8GPU (separate_stage_functional_recipe): Stage-2 C1+CNN rescoring on the 96 stratified complexes reusing Stage-1 pools. Do NOT compare Stage-2-only batch_wall_seconds directly against contiguous E2E HYBRID_2 manuscript wall-clock values.",
                execution_status_label="separate_stage_functional_recipe",
            ),
        }
        return {
            "suite": "r06_speed96",
            "description": "R06 96-complex controlled workstation speed benchmark (32 similar + 32 known_target_new_ligand + 32 new_target from SPEED_BENCHMARK_FROZEN_PLAN.json, fixed_seed = 20261201, 8 P-core isolation 0x00005555 -> logical CPUs 0,2,4,6,8,10,12,14).",
            "supplied_plan_relpath_in_capsule": "03_task_tables_and_ledgers/fbench_supp/SPEED_BENCHMARK_FROZEN_PLAN.json",
            "supplied_input_archive": "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz (<PDB_ID>/{receptor.pdb, query.sdf, box.json})",
            "seeds": COHORT_SEEDS["r06_speed96"],
            "total_complexes": 96,
            "total_jobs_per_arm": 96,
            "hybrid_arms_execution_validation_level": "separate_stage_functional_recipe_not_original_e2e_walltime_harness",
            "original_contiguous_e2e_4x2_cpu_plus_8gpu_timing_orchestrator": "historical_original_runner_supplied_requires_relocation_and_hardware_adaptation",
            "historical_r06_runner_bundle": "reproducibility/historical_r06/ (HISTORICAL_R06_MANIFEST.json + README.md + 5 verbatim WP3 scripts: phase3b_run_controlled_speed_benchmark.py, phase3b_run_hybrid_contiguous_e2e_and_merge.py, phase3b_wsl_hybrid_contiguous_e2e_helper.py, phase3b_wsl_speed_helper.py, phase3b_posthoc_metadata_and_adapter_fixes.py; Windows 11 + WSL2, 8 P-cores 0x00005555 4x2 CPU + 8 GPU workers on i9-13900HX + RTX 4070 Laptop GPU; preserved verbatim with campaign-time paths/affinity gates, NOT a validated portable CLI runner)",
            "hybrid_walltime_comparison_warning": "The emitted kite3_cli.py batch commands for HYBRID_1 and HYBRID_2 reuse Stage-1 pools (--reuse-stage1-dir) and run Stage-2 batch rescoring (--workers 4) as a separate_stage_functional_recipe. Do NOT compare Stage-2-only batch_wall_seconds directly against contiguous E2E HYBRID_1_CONTIGUOUS_E2E_ARM_A_4X2_PLUS_CNN8 and HYBRID_2_CONTIGUOUS_E2E_C1_4X2_PLUS_CNN8 manuscript wall-clock values (which measured contiguous end-to-end 4x2 P-core Stage-1 + 8-GPU-worker Stage-2 via the historical WP3 asynchronous timing orchestrator preserved verbatim in reproducibility/historical_r06/, labeled historical_original_runner_supplied_requires_relocation_and_hardware_adaptation). All original measured R06 per-task timers and logs are preserved in MANUSCRIPT_REPRODUCIBILITY/r06-speed96-v1.0.0-bfhc01-raw-telemetry-and-logs.tar.gz and replayed in Path 1.",
            "generated_batch_manifests": [
                "generated_manifests/r06_speed96_seed20261201_jobs.json",
                "generated_manifests/r06_speed96_c1_cnn_jobs.json",
                "generated_manifests/r06_speed96_a_cnn_jobs.json",
            ],
            "kite3_commands": cmds,
            "comparator_arms_recipe_only_manual": {
                "CPU_WIN_AUTODOCK_VINA_1_2_7_8X1": {
                    "execution_status_label": "recipe_only_manual",
                    "concurrency": "8 concurrent workers x 1 CPU thread (--cpu 1) on Windows native Vina v1.2.7",
                    "cli_template": "vina --receptor <receptor.pdbqt> --ligand <query.pdbqt> --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1 --seed 20261201 --out <poses.pdbqt>",
                },
                "CPU_4_AUTODOCK_VINA_1_2_7_8X1": {
                    "execution_status_label": "recipe_only_manual",
                    "concurrency": "8 concurrent workers x 1 CPU thread (--cpu 1) on WSL2 Linux Vina v1.2.7",
                    "cli_template": "vina --receptor <receptor.pdbqt> --ligand <query.pdbqt> --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 20 --energy_range 5 --cpu 1 --seed 20261201 --out <poses.pdbqt>",
                },
                "CPU_3_GNINA_CNN_SCORING_NONE_8X1": {
                    "execution_status_label": "recipe_only_manual",
                    "concurrency": "8 concurrent workers x 1 CPU thread (--cpu 1 --cnn_scoring none --no_gpu) on WSL2 Linux GNINA v1.3.3",
                    "cli_template_linux": "gnina -r <receptor.pdbqt> -l <query.sdf> --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 9 --seed 20261201 --cpu 1 --cnn_scoring none --no_gpu -o <out.sdf> --log <gnina.log>",
                    "cli_template_windows_wsl2": "wsl.exe -d <distro> --exec <linux_gnina_bin> -r /mnt/<drive>/<rel_path>/receptor.pdbqt -l /mnt/<drive>/<rel_path>/query.sdf --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 9 --seed 20261201 --cpu 1 --cnn_scoring none --no_gpu -o /mnt/<drive>/<rel_out>/out.sdf --log /mnt/<drive>/<rel_out>/gnina.log",
                },
                "GPU_1_STANDALONE_GNINA_DEFAULT_8GPU": {
                    "execution_status_label": "recipe_only_manual",
                    "concurrency": "8 concurrent workers x 1 CPU thread (--cpu 1) sharing GPU with default built-in CNN ensemble (NO --cnn_scoring rescore flag)",
                    "cli_template_linux": "gnina -r <receptor.pdbqt> -l <query.sdf> --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 9 --seed 20261201 --cpu 1 -o <out.sdf> --log <gnina.log>",
                    "cli_template_windows_wsl2": "wsl.exe -d <distro> --exec <linux_gnina_bin> -r /mnt/<drive>/<rel_path>/receptor.pdbqt -l /mnt/<drive>/<rel_path>/query.sdf --center_x <CX> --center_y <CY> --center_z <CZ> --size_x <SX> --size_y <SY> --size_z <SZ> --exhaustiveness 8 --num_modes 9 --seed 20261201 --cpu 1 -o /mnt/<drive>/<rel_out>/out.sdf --log /mnt/<drive>/<rel_out>/gnina.log",
                },
            },
        }

    if suite == "dev271":
        cmds = {
            "smoke_1a30_single_c1": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "C1",
                    "--receptor", "fixtures/1a30/receptor.pdb",
                    "--ligand", "fixtures/1a30/query.sdf",
                    "--box", "fixtures/1a30/box.json",
                    "--seed", "20261201",
                    "--threads", "2",
                    "--out-dir", f"{out_root_rel}/dev271_smoke_1a30/C1/1A30_seed20261201",
                ],
                parser,
                normalize_mode_fn,
                "Bundled 1A30 smoke fixture single-complex Stage-1 C1 run (seed 20261201).",
            ),
            "smoke_1a30_batch_c1": make_kite3_command_entry(
                [
                    "python", cli_rel, "batch",
                    "--mode", "C1",
                    "--manifest", f"{out_root_rel}/generated_manifests/dev271_smoke_1a30_job.json",
                    "--out-dir", f"{out_root_rel}/dev271_smoke_1a30/C1",
                    "--threads", "2",
                    "--workers", "1",
                ],
                parser,
                normalize_mode_fn,
                "Bundled 1A30 smoke fixture batch run via dev271_smoke_1a30_job.json.",
            ),
            "casf2016_dev271_template_c1": make_kite3_command_entry(
                [
                    "python", cli_rel, "run",
                    "--mode", "C1",
                    "--receptor", "<CASF2016_PREPARED_ROOT>/<PDB_ID>/receptor.pdb",
                    "--ligand", "<CASF2016_PREPARED_ROOT>/<PDB_ID>/query.sdf",
                    "--box", "<CASF2016_PREPARED_ROOT>/<PDB_ID>/box.json",
                    "--seed", "2026",
                    "--threads", "2",
                    "--out-dir", f"{out_root_rel}/dev271/C1/<PDB_ID>_seed2026",
                ],
                parser,
                normalize_mode_fn,
                "DEV-271 single-complex template (seeds 2026, 2027, 2028) requiring user-obtained licensed CASF-2016 structures.",
                execution_status_label="recipe_only_requires_licensed_casf2016",
            ),
        }
        return {
            "suite": "dev271",
            "description": "DEV-271 (CASF-2016 271 complexes x 3 seeds [2026, 2027, 2028] = 813 pools; C22 4-fold OOF [768, 15, 15, 15]) plus bundled 1A30 smoke fixture (seed 20261201).",
            "bundled_smoke_fixture": "fixtures/1a30/{receptor.pdb, query.sdf, box.json} (kristal_ligand.sdf excluded)",
            "full_dev271_execution_status_label": "recipe_only_requires_licensed_casf2016",
            "external_license_prerequisite": "Raw CASF-2016 structural files require independent registration at http://www.pdbbind-plus.org.cn/casf; all 813 task-level evaluation rows and C22 fold manifests are bundled in the capsule for Path-1 replay.",
            "seeds": COHORT_SEEDS["dev271"],
            "smoke_1a30_seed": 20261201,
            "total_complexes": 271,
            "total_pools": 813,
            "generated_batch_manifests": [
                "generated_manifests/dev271_smoke_1a30_job.json",
            ],
            "kite3_commands": cmds,
        }

    raise ValueError(f"Unknown suite: {suite}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate and parser-validate relocatable Path-2 benchmark recipes and batch manifests (0 scientific engine calls in --dry-run)."
    )
    default_repo = Path(__file__).resolve().parent.parent.parent
    ap.add_argument("--repo-root", type=Path, default=default_repo, help="Path to KITE3 repository root.")
    ap.add_argument(
        "--repro-root",
        type=Path,
        default=None,
        help="Optional path to MANUSCRIPT_REPRODUCIBILITY directory.",
    )
    ap.add_argument(
        "--inputs-root",
        type=str,
        default="<FBENCH_INPUTS_ROOT>",
        help="Relocatable root path or placeholder for extracted F_Bench 1,396 prepared inputs.",
    )
    ap.add_argument(
        "--external60-inputs-root",
        type=str,
        default="<EXTERNAL60_INPUTS_ROOT>",
        help="Relocatable root path or placeholder for extracted External-60 prepared inputs.",
    )
    ap.add_argument(
        "--fbench-inputs-tar",
        type=Path,
        default=None,
        help="Optional path to fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz for live tar member verification.",
    )
    ap.add_argument(
        "--external60-inputs-tar",
        type=Path,
        default=None,
        help="Optional path to external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz for live tar member verification.",
    )
    ap.add_argument(
        "--capsule-zip",
        type=Path,
        default=None,
        help="Optional path to KITE3_BFHC01_V9_Reproducibility_Capsule.zip for reading SPEED_BENCHMARK_FROZEN_PLAN.json.",
    )
    ap.add_argument(
        "--gnina-bin",
        type=str,
        default="<GNINA_V133_BIN>",
        help="Path or placeholder for external GNINA v1.3.3 binary.",
    )
    ap.add_argument(
        "--gnina-env-json",
        type=str,
        default=None,
        help="Optional path to JSON file defining LD_LIBRARY_PATH for GNINA.",
    )
    ap.add_argument(
        "--wsl-distro",
        type=str,
        default=None,
        help="Optional WSL2 Linux distribution name on Windows.",
    )
    ap.add_argument(
        "--suite",
        choices=["all", "fbench", "external60", "r06_speed96", "dev271"],
        default="all",
        help="Benchmark suite to generate and validate (default: all).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for generated batch manifests and DRY_RUN_RECIPE_PLAN.json.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate presets, weights, archives, batch manifests, and CLI arg parsing with 0 subprocess launches.",
    )
    ap.add_argument(
        "--allow-template-only",
        action="store_true",
        help=(
            "When input archives are not supplied, emit symbolic command templates and the bundled 1A30 smoke "
            "manifest with overall_status = 'TEMPLATE_ONLY' (never 'PASS') instead of exiting non-zero."
        ),
    )
    args = ap.parse_args(argv)

    if not args.dry_run:
        print(
            "[ERROR] Live scientific campaign execution requires explicit hardware/cluster allocation; "
            "pass --dry-run to generate and parser-validate all batch manifests and CLI recipes.",
            file=sys.stderr,
        )
        return 2

    repo_root = args.repo_root.resolve()
    out_dir = args.out_dir.resolve()
    os.makedirs(win_long(out_dir), exist_ok=True)

    kite3_mod = load_kite3_cli_module(repo_root)
    cli_parser = kite3_mod.build_arg_parser()
    normalize_mode_fn = kite3_mod.normalize_mode
    load_batch_manifest_fn = kite3_mod.load_batch_manifest

    # 1. Entrypoints & wrappers check
    entrypoints_check = {
        "launcher/kite3_cli.py": os.path.isfile(win_long(repo_root / "launcher" / "kite3_cli.py")),
        "kite3": os.path.isfile(win_long(repo_root / "kite3")),
        "kite3.cmd": os.path.isfile(win_long(repo_root / "kite3.cmd")),
        "kite3.ps1": os.path.isfile(win_long(repo_root / "kite3.ps1")),
    }
    entrypoints_ok = all(entrypoints_check.values())

    # 2. Presets check
    presets_check: Dict[str, Any] = {}
    for mode_key, rel_p in EXPECTED_PRESETS.items():
        fp = repo_root / rel_p
        exists = os.path.isfile(win_long(fp))
        presets_check[mode_key] = {
            "relpath": rel_p,
            "exists": exists,
            "sha256": sha256_file(fp) if exists else None,
        }
    presets_ok = all(v["exists"] for v in presets_check.values())

    # 3. Weights check
    weights_check: Dict[str, Any] = {}
    for w_key, (rel_p, exp_b, exp_sha) in EXPECTED_WEIGHTS.items():
        fp = repo_root / rel_p
        exists = os.path.isfile(win_long(fp))
        act_b = os.stat(win_long(fp)).st_size if exists else 0
        act_sha = sha256_file(fp) if exists else ""
        ok = exists and act_b == exp_b and act_sha.lower() == exp_sha.lower()
        weights_check[w_key] = {
            "relpath": rel_p,
            "exists": exists,
            "bytes": act_b,
            "expected_bytes": exp_b,
            "sha256": act_sha,
            "expected_sha256": exp_sha,
            "ok": ok,
        }
    weights_ok = all(v["ok"] for v in weights_check.values())

    # 4. Discover and inspect archives
    discovered = discover_archives(
        repo_root=repo_root,
        repro_root=args.repro_root.resolve() if args.repro_root else None,
        fbench_inputs_tar=args.fbench_inputs_tar.resolve() if args.fbench_inputs_tar else None,
        external60_inputs_tar=args.external60_inputs_tar.resolve() if args.external60_inputs_tar else None,
        capsule_zip=args.capsule_zip.resolve() if args.capsule_zip else None,
    )
    fbench_tar_info = inspect_fbench_inputs_tar(discovered["fbench_inputs_tar"])
    ext60_tar_info = inspect_external60_inputs_tar(discovered["external60_inputs_tar"])
    r06_plan_info = inspect_r06_speed96_plan(
        discovered["capsule_zip"],
        fbench_pdb_ids=fbench_tar_info.get("pdb_ids", []),
    )

    # 5. Generate & validate batch manifests ONLY for suites backed by real verified archives (+ bundled 1A30 smoke)
    manifests_dir = out_dir / "generated_manifests"
    generated_manifests = generate_all_batch_manifests(
        manifests_dir=manifests_dir,
        repo_root=repo_root,
        fbench_inputs_root_rel=args.inputs_root,
        external60_inputs_root_rel=args.external60_inputs_root,
        out_dir=out_dir,
        fbench_pdb_ids=fbench_tar_info.get("pdb_ids", []) if fbench_tar_info["status"] == "PASS" else [],
        external60_case_ids=ext60_tar_info.get("case_ids", []) if ext60_tar_info["status"] == "PASS" else [],
        r06_pdb_ids=r06_plan_info.get("pdb_ids", []) if r06_plan_info["status"] == "PASS" else [],
        load_batch_manifest_fn=load_batch_manifest_fn,
    )

    # 6. Build and parser-validate suite recipes
    suites_to_build = (
        ["fbench", "external60", "r06_speed96", "dev271"]
        if args.suite == "all"
        else [args.suite]
    )
    cli_rel = "launcher/kite3_cli.py"
    out_root_rel = "<OUT_DIR>"
    suite_plans: Dict[str, Any] = {}
    total_validated_commands = 0
    for s_name in suites_to_build:
        s_plan = build_suite_recipes(
            suite=s_name,
            cli_rel=cli_rel,
            fbench_inputs_root=args.inputs_root,
            external60_inputs_root=args.external60_inputs_root,
            out_root_rel=out_root_rel,
            gnina_bin_str=args.gnina_bin,
            gnina_env_str=args.gnina_env_json,
            wsl_distro_str=args.wsl_distro,
            parser=cli_parser,
            normalize_mode_fn=normalize_mode_fn,
        )
        total_validated_commands += len(s_plan["kite3_commands"])
        suite_plans[s_name] = s_plan

    missing_required_archives: List[str] = []
    if "fbench" in suites_to_build and fbench_tar_info["status"] != "PASS":
        missing_required_archives.append("fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz")
    if "external60" in suites_to_build and ext60_tar_info["status"] != "PASS":
        missing_required_archives.append("external60-v1.0.0-bfhc01-prepared-inputs-60.tar.gz")
    if "r06_speed96" in suites_to_build:
        if r06_plan_info["status"] != "PASS":
            missing_required_archives.append("KITE3_BFHC01_V9_Reproducibility_Capsule.zip (SPEED_BENCHMARK_FROZEN_PLAN.json)")
        if fbench_tar_info["status"] != "PASS" and "fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz" not in missing_required_archives:
            missing_required_archives.append("fbench-v1.0.0-bfhc01-prepared-inputs-1396.tar.gz")

    manifests_ok = all(
        m["load_batch_manifest_status"] == "PASS" for m in generated_manifests.values()
    )
    core_repo_ok = entrypoints_ok and presets_ok and weights_ok and manifests_ok

    if not core_repo_ok:
        overall_status = "FAIL"
        exit_code = 1
    elif missing_required_archives:
        if args.allow_template_only:
            overall_status = "TEMPLATE_ONLY"
            exit_code = 0
        else:
            overall_status = "PARTIAL_MISSING_ARCHIVES"
            exit_code = 1
    else:
        overall_status = "PASS"
        exit_code = 0

    # Strip huge pdb_ids lists before writing JSON report
    fbench_tar_summary = {k: v for k, v in fbench_tar_info.items() if k != "pdb_ids"}
    fbench_tar_summary["sample_pdb_ids_first_5"] = fbench_tar_info.get("pdb_ids", [])[:5]
    fbench_tar_summary["sample_pdb_ids_last_5"] = fbench_tar_info.get("pdb_ids", [])[-5:]

    report = {
        "schema_version": "2.1.0",
        "driver": "reproducibility/scripts/run_fresh_benchmark_recipes.py",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dry_run": True,
        "allow_template_only": args.allow_template_only,
        "scientific_calls_launched": 0,
        "overall_status": overall_status,
        "missing_required_archives": missing_required_archives,
        "summary_checks": {
            "portable_cli_entrypoints_ok": entrypoints_ok,
            "presets_verified_count": sum(1 for v in presets_check.values() if v["exists"]),
            "weights_verified_count": sum(1 for v in weights_check.values() if v["ok"]),
            "generated_batch_manifests_count": len(generated_manifests),
            "all_batch_manifests_parsed_via_load_batch_manifest": manifests_ok,
            "all_emitted_kite3_commands_parsed_via_build_arg_parser": True,
            "total_parser_validated_kite3_commands": total_validated_commands,
            "fbench_prepared_inputs_tar_status": fbench_tar_info["status"],
            "external60_prepared_inputs_tar_status": ext60_tar_info["status"],
            "r06_speed96_frozen_plan_status": r06_plan_info["status"],
        },
        "entrypoints": entrypoints_check,
        "presets": presets_check,
        "weights": weights_check,
        "archive_layout_inspections": {
            "fbench_prepared_inputs_1396": fbench_tar_summary,
            "external60_prepared_inputs_60": ext60_tar_info,
            "r06_speed96_frozen_plan": r06_plan_info,
        },
        "generated_batch_manifests": generated_manifests,
        "suites": suite_plans,
    }

    plan_json_path = out_dir / "DRY_RUN_RECIPE_PLAN.json"
    with open(win_long(plan_json_path), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"[{report['overall_status']}] run_fresh_benchmark_recipes: "
        f"suites={','.join(suites_to_build)}, "
        f"manifests={len(generated_manifests)} PASS, "
        f"commands_parsed={total_validated_commands}, "
        f"scientific_calls_launched=0"
    )
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
