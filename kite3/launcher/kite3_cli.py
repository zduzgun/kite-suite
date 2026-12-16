#!/usr/bin/env python3
"""
KITE3 Portable CLI & Two-Stage Docking Launcher (`C1`, `A`, `C1+CNN`, `A+CNN`).
Pure Python 3 standard library only.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from launcher.constants import (
        FROZEN_ARTIFACTS,
        FROZEN_SCIENTIFIC_DEFAULTS,
        FROZEN_WEIGHTS,
        MODE_ALIASES,
        MODE_TO_BASE_ARM,
        MODE_TO_PRESET_FILENAME,
        OFFICIAL_GNINA_V133_ASSET_METADATA,
        RELEASE_VERSION,
        VALID_MODES,
    )
    from launcher.gnina_stage2 import (
        build_gnina_runtime_env,
        load_gnina_env_overrides,
        prepare_executable_nms_helper,
        probe_gnina_binary,
        resolve_gnina_binary,
        run_stage2_cnn_rescore_single,
    )
    from launcher.paths_and_wsl import (
        build_wsl_env_command,
        get_install_root,
        is_windows_host,
        resolve_and_verify_binary,
        resolve_and_verify_weights_root,
        resolve_user_path,
        sha256_file,
        stage_binary_to_cache_dir,
        validate_no_crystal_reference,
    )
else:
    from .constants import (
        FROZEN_ARTIFACTS,
        FROZEN_SCIENTIFIC_DEFAULTS,
        FROZEN_WEIGHTS,
        MODE_ALIASES,
        MODE_TO_BASE_ARM,
        MODE_TO_PRESET_FILENAME,
        OFFICIAL_GNINA_V133_ASSET_METADATA,
        RELEASE_VERSION,
        VALID_MODES,
    )
    from .gnina_stage2 import (
        build_gnina_runtime_env,
        load_gnina_env_overrides,
        prepare_executable_nms_helper,
        probe_gnina_binary,
        resolve_gnina_binary,
        run_stage2_cnn_rescore_single,
    )
    from .paths_and_wsl import (
        build_wsl_env_command,
        get_install_root,
        is_windows_host,
        resolve_and_verify_binary,
        resolve_and_verify_weights_root,
        resolve_user_path,
        sha256_file,
        stage_binary_to_cache_dir,
        validate_no_crystal_reference,
    )


def normalize_mode(raw_mode: str) -> str:
    if not raw_mode or not str(raw_mode).strip():
        raise ValueError(f"Mode cannot be empty. Expected one of: {', '.join(VALID_MODES)}")
    cleaned = str(raw_mode).strip()
    if cleaned in VALID_MODES:
        return cleaned
    key = cleaned.lower()
    if key in MODE_ALIASES:
        return MODE_ALIASES[key]
    raise ValueError(
        f"Invalid mode '{raw_mode}'. Supported modes are: {', '.join(VALID_MODES)}"
    )


def load_preset(
    mode: str,
    explicit_preset: Optional[str | Path] = None,
    install_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    norm_mode = normalize_mode(mode)
    root = get_install_root(install_root)

    if explicit_preset is not None and str(explicit_preset).strip():
        raw_p = str(explicit_preset).strip()
        cand_preset_dir = root / "presets" / (raw_p if raw_p.endswith(".json") else f"{raw_p}.json")
        if cand_preset_dir.is_file():
            preset_path = cand_preset_dir.resolve()
        else:
            preset_path = resolve_user_path(raw_p)
    else:
        preset_path = (root / "presets" / MODE_TO_PRESET_FILENAME[norm_mode]).resolve()

    if not preset_path.is_file():
        raise FileNotFoundError(f"Preset configuration file not found: '{preset_path}'")

    data = json.loads(preset_path.read_text(encoding="utf-8"))
    sci = data.get("scientific_parameters", {})
    merged_sci = dict(FROZEN_SCIENTIFIC_DEFAULTS)
    merged_sci.update(sci)
    data["scientific_parameters"] = merged_sci
    data["_preset_path"] = str(preset_path)
    return data


def count_trace_candidates(trace_obj: Mapping[str, Any]) -> int:
    if "pre_nms_candidates" in trace_obj and isinstance(trace_obj["pre_nms_candidates"], list):
        return len(trace_obj["pre_nms_candidates"])
    if "start_groups" in trace_obj and isinstance(trace_obj["start_groups"], list):
        return sum(len(g.get("member_poses", [])) for g in trace_obj["start_groups"])
    if "candidates" in trace_obj and isinstance(trace_obj["candidates"], list):
        return len(trace_obj["candidates"])
    return 0


def validate_and_parse_docking_result(res_obj: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Strictly validate the Rust `DockingResult` JSON schema (`docking_result.json`):
      - `poses`: non-empty list of poses, each pose a non-empty list of 3-element finite float [x, y, z] coordinates
      - `energies`: list of finite floats with `len(energies) == len(poses)`
      - `rerank_scores`: list of finite floats with `len(rerank_scores) == len(poses)`
      - `elapsed_seconds`: finite non-negative float (when present).
    Fails closed with `ValueError` on any schema violation, length mismatch, or non-finite float.
    """
    if not isinstance(res_obj, Mapping):
        raise ValueError("docking_result.json root must be a JSON object.")

    poses_raw = res_obj.get("poses")
    energies_raw = res_obj.get("energies")
    rerank_raw = res_obj.get("rerank_scores")

    if not isinstance(poses_raw, list) or len(poses_raw) == 0:
        raise ValueError("docking_result.json 'poses' must be a non-empty list of coordinate arrays.")
    if not isinstance(energies_raw, list) or not isinstance(rerank_raw, list):
        raise ValueError("docking_result.json 'energies' and 'rerank_scores' must be lists.")
    if not (len(poses_raw) == len(energies_raw) == len(rerank_raw)):
        raise ValueError(
            f"docking_result.json array length mismatch: len(poses)={len(poses_raw)}, "
            f"len(energies)={len(energies_raw)}, len(rerank_scores)={len(rerank_raw)}"
        )

    for p_idx, pose in enumerate(poses_raw):
        if not isinstance(pose, list) or len(pose) == 0:
            raise ValueError(f"docking_result.json pose[{p_idx}] must be a non-empty list of [x, y, z] atom coords.")
        for a_idx, coord in enumerate(pose):
            if not isinstance(coord, list) or len(coord) != 3:
                raise ValueError(
                    f"docking_result.json pose[{p_idx}][{a_idx}] must be a 3-element [x, y, z] coordinate list."
                )
            for c_val in coord:
                if not isinstance(c_val, (int, float)) or isinstance(c_val, bool) or not math.isfinite(float(c_val)):
                    raise ValueError(
                        f"Non-finite or non-numeric coordinate in pose[{p_idx}][{a_idx}]: {coord!r}"
                    )

    energies: List[float] = []
    for idx, val in enumerate(energies_raw):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"Non-finite or invalid energy at energies[{idx}]: {val!r}")
        energies.append(float(val))

    rerank_scores: List[float] = []
    for idx, val in enumerate(rerank_raw):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"Non-finite or invalid rerank_score at rerank_scores[{idx}]: {val!r}")
        rerank_scores.append(float(val))

    elapsed_raw = res_obj.get("elapsed_seconds")
    elapsed_sec: Optional[float] = None
    if elapsed_raw is not None:
        if not isinstance(elapsed_raw, (int, float)) or isinstance(elapsed_raw, bool) or not math.isfinite(float(elapsed_raw)):
            raise ValueError(f"Non-finite or invalid elapsed_seconds in docking_result.json: {elapsed_raw!r}")
        elapsed_sec = float(elapsed_raw)

    return {
        "n_top10": len(poses_raw),
        "energies": energies,
        "rerank_scores": rerank_scores,
        "top1_energy": energies[0],
        "top1_rerank": rerank_scores[0],
        "elapsed_seconds": elapsed_sec,
    }


def build_stage1_engine_args(
    exe_path: Path | str,
    receptor_pdb: Path,
    query_sdf: Path,
    box_json: Path,
    poses_sdf: Path,
    result_json: Path,
    trace_json: Path,
    scientific_params: Mapping[str, Any],
    seed: Optional[int] = None,
) -> List[str]:
    eff_seed = int(seed if seed is not None else scientific_params.get("seed", FROZEN_SCIENTIFIC_DEFAULTS["seed"]))
    return [
        str(exe_path),
        "--receptor",
        str(receptor_pdb.resolve()),
        "--ligand",
        str(query_sdf.resolve()),
        "--box",
        str(box_json.resolve()),
        "--out",
        str(poses_sdf.resolve()),
        "--json",
        str(result_json.resolve()),
        "--trace-out",
        str(trace_json.resolve()),
        "--ensemble-mode",
        str(scientific_params["ensemble_mode"]),
        "--selector-mode",
        str(scientific_params["selector_mode"]),
        "--tor-prior-alpha",
        str(scientific_params["tor_prior_alpha"]),
        "--eclipsed-rotor-beta",
        str(scientific_params["eclipsed_rotor_beta"]),
        "--eclipsed-rotor-tau",
        str(scientific_params["eclipsed_rotor_tau"]),
        "--s03-beta",
        str(scientific_params["s03_beta"]),
        "--s03-delta",
        f"{float(scientific_params['s03_delta']):.2f}",
        "--walkers",
        str(int(scientific_params["walkers"])),
        "--steps",
        str(int(scientific_params["steps"])),
        "--cycles",
        str(int(scientific_params["cycles"])),
        "--seed",
        str(eff_seed),
    ]


def resolve_stage1_engine_binary(
    base_arm: str,
    explicit_engine_bin: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    install_root: Optional[Path] = None,
    allow_custom: bool = False,
) -> Dict[str, Any]:
    win = is_windows_host()
    if base_arm == "C1":
        artifact_key = "c1_windows_pe" if win else "c1_linux_elf"
    elif base_arm == "A":
        artifact_key = "arm_a_windows_pe" if win else "arm_a_linux_elf"
    else:
        raise ValueError(f"Unsupported base_arm: {base_arm}")

    info = resolve_and_verify_binary(
        artifact_key=artifact_key,
        explicit_path=explicit_engine_bin,
        env_var_name="KITE3_ENGINE_BIN",
        bin_root=bin_root,
        install_root=install_root,
        allow_custom=allow_custom,
    )
    resolved_path = Path(info["resolved_path"])
    if not win and not os.access(resolved_path, os.X_OK):
        staged_path, verified_sha = stage_binary_to_cache_dir(
            src_path=resolved_path,
            expected_sha256=info["expected_sha256"],
            allow_custom=allow_custom,
        )
        info["execution_path"] = str(staged_path)
        info["staged_to_user_cache"] = True
        info["verified_execution_sha256"] = verified_sha
    else:
        info["execution_path"] = str(resolved_path)
        info["staged_to_user_cache"] = False
        info["verified_execution_sha256"] = info["sha256"]

    return info


def run_stage1_native_single(
    base_arm: str,
    complex_id: str,
    receptor_pdb: Path,
    query_sdf: Path,
    box_json: Path,
    out_dir: Path,
    poses_sdf: Optional[Path] = None,
    result_json: Optional[Path] = None,
    trace_json: Optional[Path] = None,
    scientific_params: Optional[Mapping[str, Any]] = None,
    seed: Optional[int] = None,
    threads: int = 2,
    cpu_affinity: Optional[str] = None,
    explicit_engine_bin: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    explicit_weights_root: Optional[str | Path] = None,
    install_root: Optional[Path] = None,
    allow_custom_binaries: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    """
    Execute Stage-1 native KITE3 search (`C1` or `A`) with `cwd = <weights_root>`
    after resolving all user input/output paths to absolute paths.
    """
    validate_no_crystal_reference(receptor_pdb, role="receptor")
    validate_no_crystal_reference(query_sdf, role="ligand")
    validate_no_crystal_reference(box_json, role="box")

    if not receptor_pdb.is_file():
        raise FileNotFoundError(f"Receptor PDB file not found: '{receptor_pdb}'")
    if not query_sdf.is_file():
        raise FileNotFoundError(f"Ligand query SDF file not found: '{query_sdf}'")
    if not box_json.is_file():
        raise FileNotFoundError(f"Search box JSON file not found: '{box_json}'")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    eff_poses_sdf = (poses_sdf if poses_sdf is not None else (out_dir / "poses_top10.sdf")).resolve()
    eff_result_json = (result_json if result_json is not None else (out_dir / "docking_result.json")).resolve()
    eff_trace_json = (trace_json if trace_json is not None else (out_dir / "pre_nms_trace.json")).resolve()

    eff_poses_sdf.parent.mkdir(parents=True, exist_ok=True)
    eff_result_json.parent.mkdir(parents=True, exist_ok=True)
    eff_trace_json.parent.mkdir(parents=True, exist_ok=True)

    weights_info = resolve_and_verify_weights_root(
        install_root=install_root,
        explicit_weights_root=explicit_weights_root,
        allow_custom=allow_custom_binaries,
    )
    weights_root = Path(weights_info["weights_root"])

    engine_info = resolve_stage1_engine_binary(
        base_arm=base_arm,
        explicit_engine_bin=explicit_engine_bin,
        bin_root=bin_root,
        install_root=install_root,
        allow_custom=allow_custom_binaries,
    )
    exe_path = Path(engine_info["execution_path"])

    sci_params = dict(FROZEN_SCIENTIFIC_DEFAULTS)
    if scientific_params:
        sci_params.update(scientific_params)
    eff_seed = int(seed if seed is not None else sci_params["seed"])

    cmd = build_stage1_engine_args(
        exe_path=exe_path,
        receptor_pdb=receptor_pdb,
        query_sdf=query_sdf,
        box_json=box_json,
        poses_sdf=eff_poses_sdf,
        result_json=eff_result_json,
        trace_json=eff_trace_json,
        scientific_params=sci_params,
        seed=eff_seed,
    )
    if cpu_affinity and str(cpu_affinity).strip() and not is_windows_host():
        cmd = ["taskset", "-c", str(cpu_affinity).strip(), *cmd]

    child_env = os.environ.copy()
    child_env["RAYON_NUM_THREADS"] = str(max(1, int(threads)))
    child_env["OMP_NUM_THREADS"] = "1"

    t_start_utc = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    proc = runner(
        cmd,
        cwd=str(weights_root),
        env=child_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    wall_s = time.perf_counter() - t0
    t_end_utc = datetime.now(timezone.utc).isoformat()

    stdout_path = out_dir / "raw_stdout.txt"
    stderr_path = out_dir / "raw_stderr.txt"
    stdout_path.write_text(proc.stdout or "", encoding="utf-8")
    stderr_path.write_text(proc.stderr or "", encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(
            f"KITE3 Stage-1 engine ({base_arm}) failed with exit code {proc.returncode}: "
            f"{(proc.stderr or proc.stdout or '')[-800:].strip()}"
        )

    for label, p in (
        ("poses_top10.sdf", eff_poses_sdf),
        ("docking_result.json", eff_result_json),
        ("pre_nms_trace.json", eff_trace_json),
    ):
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(
                f"KITE3 Stage-1 engine ({base_arm}) exited 0 but did not produce non-empty '{label}' at '{p}'"
            )

    res_obj = json.loads(eff_result_json.read_text(encoding="utf-8"))
    trace_obj = json.loads(eff_trace_json.read_text(encoding="utf-8"))
    parsed_res = validate_and_parse_docking_result(res_obj)
    n_top10 = parsed_res["n_top10"]
    energies_list = parsed_res["energies"]
    rerank_list = parsed_res["rerank_scores"]
    top1_energy = parsed_res["top1_energy"]
    top1_rerank = parsed_res["top1_rerank"]
    eng_runtime = parsed_res["elapsed_seconds"]
    n_pool = count_trace_candidates(trace_obj)
    post_nms_ids = trace_obj.get("post_nms_top10_pose_ids", [])

    return {
        "arm_id": base_arm,
        "complex_id": str(complex_id),
        "seed": eff_seed,
        "threads": int(threads),
        "engine_binary": engine_info,
        "weights": weights_info,
        "engine_cwd": str(weights_root),
        "command": cmd,
        "exit_code": int(proc.returncode),
        "started_at_utc": t_start_utc,
        "completed_at_utc": t_end_utc,
        "wall_seconds": round(wall_s, 6),
        "elapsed_seconds": eng_runtime,
        "pre_nms_pool_count": n_pool,
        "top10_pose_count": n_top10,
        "post_nms_top10_pose_ids": post_nms_ids,
        "top1_pose_id": post_nms_ids[0] if post_nms_ids else None,
        "top1_energy_kcal_mol": top1_energy,
        "top1_selector_score": top1_rerank,
        "energies_top10": energies_list,
        "rerank_scores_top10": rerank_list,
        "outputs": {
            "poses_top10_sdf": str(eff_poses_sdf),
            "poses_top10_sdf_sha256": sha256_file(eff_poses_sdf),
            "docking_result_json": str(eff_result_json),
            "docking_result_json_sha256": sha256_file(eff_result_json),
            "pre_nms_trace_json": str(eff_trace_json),
            "pre_nms_trace_json_sha256": sha256_file(eff_trace_json),
            "raw_stdout_txt": str(stdout_path),
            "raw_stderr_txt": str(stderr_path),
        },
    }


def validate_reused_stage1_dir(
    s1_dir: Path,
    expected_base_arm: str,
    expected_seed: int,
    expected_input_hashes: Mapping[str, str],
    expected_sci_params: Mapping[str, Any],
    current_weights_info: Mapping[str, Any],
    allow_custom_binaries: bool = False,
) -> Dict[str, Any]:
    """
    Validate a `--reuse-stage1-dir` directory against `kite3_run_summary.json` using content SHA-256
    digests (never absolute path string equality, so moved/renamed Stage-1 directories remain valid).
    Fails closed before any helper or GNINA subprocess invocation if any provenance check fails:
      (a) Stage-1 base_arm / mode matches `expected_base_arm`
      (b) Stage-1 seed matches `expected_seed`
      (c) Stage-1 input SHA-256s (`receptor_pdb_sha256`, `query_sdf_sha256`, `box_json_sha256`) match current inputs
      (d) Stage-1 scientific parameters match `expected_sci_params`
      (e) Stage-1 engine binary & calibrated weights SHA-256 digests match frozen/current artifacts
      (f) On-disk SHA-256 digests of `poses_top10.sdf` and `pre_nms_trace.json` match recorded Stage-1 outputs.
    """
    if not s1_dir.is_dir():
        raise FileNotFoundError(f"--reuse-stage1-dir directory does not exist: '{s1_dir}'")

    summary_path = s1_dir / "kite3_run_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Missing required Stage-1 provenance file 'kite3_run_summary.json' in --reuse-stage1-dir '{s1_dir}'. "
            "Stage-2 CNN rescoring requires verified Stage-1 provenance metadata."
        )

    try:
        s1_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in Stage-1 summary '{summary_path}': {exc}") from exc

    if not isinstance(s1_summary, dict):
        raise ValueError(f"Stage-1 summary '{summary_path}' must be a JSON object.")

    s1_native = s1_summary.get("stage1_native")
    if not isinstance(s1_native, dict):
        raise ValueError(f"Stage-1 summary '{summary_path}' is missing 'stage1_native' record.")

    # (a) Base arm / mode check
    rec_base_arm = s1_summary.get("base_arm")
    rec_mode = s1_summary.get("mode")
    rec_native_arm = s1_native.get("arm_id")
    if rec_base_arm != expected_base_arm or rec_native_arm != expected_base_arm or rec_mode != expected_base_arm:
        raise ValueError(
            f"Stage-1 arm mismatch in --reuse-stage1-dir '{s1_dir}': expected Stage-1 arm '{expected_base_arm}', "
            f"but summary recorded mode={rec_mode!r}, base_arm={rec_base_arm!r}, arm_id={rec_native_arm!r}."
        )

    # (b) Seed check
    rec_seed = s1_summary.get("seed")
    rec_nat_seed = s1_native.get("seed")
    if (
        rec_seed is None
        or rec_nat_seed is None
        or int(rec_seed) != int(expected_seed)
        or int(rec_nat_seed) != int(expected_seed)
    ):
        raise ValueError(
            f"Stage-1 seed mismatch in --reuse-stage1-dir '{s1_dir}': requested seed={expected_seed}, "
            f"but Stage-1 summary recorded seed={rec_seed!r} (native seed={rec_nat_seed!r})."
        )

    # (c) Input SHA-256 content-hash check
    rec_inputs = s1_summary.get("inputs")
    if not isinstance(rec_inputs, dict):
        raise ValueError(f"Stage-1 summary '{summary_path}' is missing 'inputs' SHA-256 dictionary.")
    for hash_key in ("receptor_pdb_sha256", "query_sdf_sha256", "box_json_sha256"):
        exp_h = expected_input_hashes.get(hash_key)
        got_h = rec_inputs.get(hash_key)
        if not got_h or got_h != exp_h:
            raise ValueError(
                f"Stage-1 input content SHA-256 mismatch for '{hash_key}' in --reuse-stage1-dir '{s1_dir}': "
                f"current input has {exp_h}, Stage-1 summary recorded {got_h!r}."
            )

    # (d) Scientific parameters check
    rec_sci = s1_summary.get("scientific_parameters")
    if not isinstance(rec_sci, dict):
        raise ValueError(f"Stage-1 summary '{summary_path}' is missing 'scientific_parameters'.")
    for str_k in ("ensemble_mode", "selector_mode"):
        if str(rec_sci.get(str_k)) != str(expected_sci_params.get(str_k)):
            raise ValueError(
                f"Stage-1 scientific parameter '{str_k}' mismatch: expected {expected_sci_params.get(str_k)!r}, "
                f"got {rec_sci.get(str_k)!r}"
            )
    for flt_k in ("tor_prior_alpha", "eclipsed_rotor_beta", "eclipsed_rotor_tau", "s03_beta", "s03_delta"):
        if flt_k not in rec_sci or abs(float(rec_sci[flt_k]) - float(expected_sci_params[flt_k])) > 1e-9:
            raise ValueError(
                f"Stage-1 scientific parameter '{flt_k}' mismatch: expected {expected_sci_params.get(flt_k)!r}, "
                f"got {rec_sci.get(flt_k)!r}"
            )
    for int_k in ("walkers", "steps", "cycles"):
        if int_k not in rec_sci or int(rec_sci[int_k]) != int(expected_sci_params[int_k]):
            raise ValueError(
                f"Stage-1 scientific parameter '{int_k}' mismatch: expected {expected_sci_params.get(int_k)!r}, "
                f"got {rec_sci.get(int_k)!r}"
            )

    # (e) Engine & weights SHA-256 identity check
    rec_eng_sha = (s1_native.get("engine_binary") or {}).get("sha256")
    if not rec_eng_sha:
        raise ValueError(f"Stage-1 summary '{summary_path}' is missing engine_binary.sha256.")
    if expected_base_arm == "C1":
        valid_frozen_eng_shas = {
            FROZEN_ARTIFACTS["c1_windows_pe"]["sha256"],
            FROZEN_ARTIFACTS["c1_linux_elf"]["sha256"],
        }
    else:
        valid_frozen_eng_shas = {
            FROZEN_ARTIFACTS["arm_a_windows_pe"]["sha256"],
            FROZEN_ARTIFACTS["arm_a_linux_elf"]["sha256"],
        }
    if not allow_custom_binaries and rec_eng_sha not in valid_frozen_eng_shas:
        raise RuntimeError(
            f"Stage-1 engine binary SHA-256 '{rec_eng_sha}' in '{summary_path}' does not match frozen "
            f"{expected_base_arm} release binaries (pass --allow-custom-binaries only for custom builds)."
        )

    rec_w_files = ((s1_native.get("weights") or {}).get("files")) or {}
    cur_w_files = current_weights_info.get("files") or {}
    for w_key in ("main_calibrated_weights", "track2_calibrated_weights"):
        rec_w_sha = (rec_w_files.get(w_key) or {}).get("sha256")
        cur_w_sha = (cur_w_files.get(w_key) or {}).get("sha256")
        if not rec_w_sha or rec_w_sha != cur_w_sha:
            raise RuntimeError(
                f"Stage-1 weights SHA-256 mismatch for '{w_key}': current weights have {cur_w_sha}, "
                f"Stage-1 summary recorded {rec_w_sha!r}."
            )

    # (f) On-disk SHA-256 check of poses_top10.sdf and pre_nms_trace.json
    s1_top10 = s1_dir / "poses_top10.sdf"
    s1_trace = s1_dir / "pre_nms_trace.json"
    if not s1_top10.is_file() or s1_top10.stat().st_size == 0:
        raise FileNotFoundError(f"Stage-1 'poses_top10.sdf' missing or empty in '{s1_dir}'")
    if not s1_trace.is_file() or s1_trace.stat().st_size == 0:
        raise FileNotFoundError(f"Stage-1 'pre_nms_trace.json' missing or empty in '{s1_dir}'")

    rec_outputs = s1_native.get("outputs") or {}
    exp_top10_sha = rec_outputs.get("poses_top10_sdf_sha256")
    exp_trace_sha = rec_outputs.get("pre_nms_trace_json_sha256")
    act_top10_sha = sha256_file(s1_top10)
    act_trace_sha = sha256_file(s1_trace)

    if not exp_top10_sha or act_top10_sha != exp_top10_sha:
        raise RuntimeError(
            f"On-disk 'poses_top10.sdf' SHA-256 ({act_top10_sha}) in '{s1_dir}' does not match "
            f"Stage-1 summary digest ({exp_top10_sha!r})."
        )
    if not exp_trace_sha or act_trace_sha != exp_trace_sha:
        raise RuntimeError(
            f"On-disk 'pre_nms_trace.json' SHA-256 ({act_trace_sha}) in '{s1_dir}' does not match "
            f"Stage-1 summary digest ({exp_trace_sha!r})."
        )

    return s1_native


def run_single_complex(
    mode: str,
    receptor: str | Path,
    ligand: str | Path,
    box: str | Path,
    out_dir: Optional[str | Path] = None,
    out_sdf: Optional[str | Path] = None,
    result_json: Optional[str | Path] = None,
    trace_json: Optional[str | Path] = None,
    complex_id: Optional[str] = None,
    seed: Optional[int] = None,
    preset: Optional[str | Path] = None,
    reuse_stage1_dir: Optional[str | Path] = None,
    threads: int = 2,
    gpu_device: str = "0",
    cpu_only: bool = False,
    cpu_affinity: Optional[str] = None,
    explicit_engine_bin: Optional[str | Path] = None,
    explicit_nms_helper: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    explicit_weights_root: Optional[str | Path] = None,
    explicit_gnina_bin: Optional[str | Path] = None,
    explicit_gnina_env_json: Optional[str | Path] = None,
    wsl_distro: Optional[str] = None,
    allow_custom_binaries: bool = False,
    install_root: Optional[Path] = None,
    base_dir: Optional[Path] = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    """
    Execute a complete KITE3 single-complex run in mode `C1`, `A`, `C1+CNN`, or `A+CNN`.
    Resolves all user paths relative to `base_dir` (default: caller's CWD) before invoking child tools.
    """
    caller_cwd = str(Path.cwd())
    norm_mode = normalize_mode(mode)
    base_arm = MODE_TO_BASE_ARM[norm_mode]
    is_cnn_mode = norm_mode in ("C1+CNN", "A+CNN")

    preset_cfg = load_preset(norm_mode, explicit_preset=preset, install_root=install_root)
    sci_params = preset_cfg["scientific_parameters"]
    eff_seed = int(seed if seed is not None else sci_params["seed"])

    rec_path = resolve_user_path(receptor, base_dir=base_dir)
    lig_path = resolve_user_path(ligand, base_dir=base_dir)
    box_path = resolve_user_path(box, base_dir=base_dir)

    validate_no_crystal_reference(rec_path, role="receptor")
    validate_no_crystal_reference(lig_path, role="ligand")
    validate_no_crystal_reference(box_path, role="box")

    if not rec_path.is_file():
        raise FileNotFoundError(f"Receptor file not found: '{rec_path}'")
    if not lig_path.is_file():
        raise FileNotFoundError(f"Ligand file not found: '{lig_path}'")
    if not box_path.is_file():
        raise FileNotFoundError(f"Box file not found: '{box_path}'")

    if out_dir is not None and str(out_dir).strip():
        eff_out_dir = resolve_user_path(out_dir, base_dir=base_dir)
    elif out_sdf is not None and str(out_sdf).strip():
        eff_out_dir = resolve_user_path(out_sdf, base_dir=base_dir).parent
    else:
        raise ValueError("Either --out-dir or --out must be specified.")

    eff_out_dir.mkdir(parents=True, exist_ok=True)
    eff_out_sdf = resolve_user_path(out_sdf, base_dir=base_dir) if (out_sdf is not None and str(out_sdf).strip()) else None
    eff_res_json = resolve_user_path(result_json, base_dir=base_dir) if (result_json is not None and str(result_json).strip()) else None
    eff_trc_json = resolve_user_path(trace_json, base_dir=base_dir) if (trace_json is not None and str(trace_json).strip()) else None

    eff_complex_id = (
        str(complex_id).strip()
        if (complex_id is not None and str(complex_id).strip())
        else (rec_path.parent.name if rec_path.parent.name else rec_path.stem)
    ).upper()

    eff_wsl_distro = (
        str(wsl_distro).strip()
        if (wsl_distro is not None and str(wsl_distro).strip())
        else os.environ.get("KITE3_WSL_DISTRO", "").strip() or None
    )

    input_hashes = {
        "receptor_pdb": str(rec_path),
        "receptor_pdb_sha256": sha256_file(rec_path),
        "query_sdf": str(lig_path),
        "query_sdf_sha256": sha256_file(lig_path),
        "box_json": str(box_path),
        "box_json_sha256": sha256_file(box_path),
    }

    if not is_cnn_mode:
        if reuse_stage1_dir is not None and str(reuse_stage1_dir).strip():
            raise ValueError(
                f"--reuse-stage1-dir is only valid for CNN modes ('C1+CNN', 'A+CNN'), not '{norm_mode}'."
            )
        stage1_res = run_stage1_native_single(
            base_arm=base_arm,
            complex_id=eff_complex_id,
            receptor_pdb=rec_path,
            query_sdf=lig_path,
            box_json=box_path,
            out_dir=eff_out_dir,
            poses_sdf=eff_out_sdf,
            result_json=eff_res_json,
            trace_json=eff_trc_json,
            scientific_params=sci_params,
            seed=eff_seed,
            threads=threads,
            cpu_affinity=cpu_affinity,
            explicit_engine_bin=explicit_engine_bin,
            bin_root=bin_root,
            explicit_weights_root=explicit_weights_root,
            install_root=install_root,
            allow_custom_binaries=allow_custom_binaries,
            runner=runner,
        )
        summary = {
            "schema_version": "1.0.0",
            "release_version": RELEASE_VERSION,
            "mode": norm_mode,
            "base_arm": base_arm,
            "stage2_cnn_rescore": False,
            "preset_path": preset_cfg.get("_preset_path"),
            "scientific_parameters": sci_params,
            "caller_cwd": caller_cwd,
            "host_os": platform.system(),
            "host_platform": platform.platform(),
            "complex_id": eff_complex_id,
            "seed": eff_seed,
            "out_dir": str(eff_out_dir),
            "inputs": input_hashes,
            "stage1_native": stage1_res,
            "stage2_cnn": None,
        }
        (eff_out_dir / "kite3_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # CNN modes: C1+CNN or A+CNN
    reused_stage1 = False
    stage1_res_opt: Optional[Dict[str, Any]] = None
    if reuse_stage1_dir is not None and str(reuse_stage1_dir).strip():
        reused_stage1 = True
        s1_dir = resolve_user_path(reuse_stage1_dir, base_dir=base_dir)
        current_weights_info = resolve_and_verify_weights_root(
            install_root=install_root,
            explicit_weights_root=explicit_weights_root,
            allow_custom=allow_custom_binaries,
        )
        stage1_res_opt = validate_reused_stage1_dir(
            s1_dir=s1_dir,
            expected_base_arm=base_arm,
            expected_seed=eff_seed,
            expected_input_hashes=input_hashes,
            expected_sci_params=sci_params,
            current_weights_info=current_weights_info,
            allow_custom_binaries=allow_custom_binaries,
        )
        s1_top10 = s1_dir / "poses_top10.sdf"
        s1_trace = s1_dir / "pre_nms_trace.json"
    else:
        s1_dir = eff_out_dir / "stage1_native"
        stage1_res_opt = run_stage1_native_single(
            base_arm=base_arm,
            complex_id=eff_complex_id,
            receptor_pdb=rec_path,
            query_sdf=lig_path,
            box_json=box_path,
            out_dir=s1_dir,
            poses_sdf=s1_dir / "poses_top10.sdf",
            result_json=eff_res_json if eff_res_json is not None else (s1_dir / "docking_result.json"),
            trace_json=eff_trc_json if eff_trc_json is not None else (s1_dir / "pre_nms_trace.json"),
            scientific_params=sci_params,
            seed=eff_seed,
            threads=threads,
            cpu_affinity=cpu_affinity,
            explicit_engine_bin=explicit_engine_bin,
            bin_root=bin_root,
            explicit_weights_root=explicit_weights_root,
            install_root=install_root,
            allow_custom_binaries=allow_custom_binaries,
            runner=runner,
        )
        s1_top10 = Path(stage1_res_opt["outputs"]["poses_top10_sdf"])
        s1_trace = Path(stage1_res_opt["outputs"]["pre_nms_trace_json"])

    stage2_res = run_stage2_cnn_rescore_single(
        base_arm=base_arm,
        job_id=f"{eff_complex_id}_s{eff_seed}",
        complex_id=eff_complex_id,
        seed=eff_seed,
        receptor_pdb=rec_path,
        query_sdf=lig_path,
        stage1_top10_sdf=s1_top10,
        stage1_trace_json=s1_trace,
        out_dir=eff_out_dir,
        final_out_sdf=eff_out_sdf,
        threads=threads,
        gpu_device=gpu_device,
        cpu_only=cpu_only,
        cpu_affinity=cpu_affinity,
        explicit_nms_helper=explicit_nms_helper,
        bin_root=bin_root,
        install_root=install_root,
        explicit_gnina_bin=explicit_gnina_bin,
        explicit_gnina_env_json=explicit_gnina_env_json,
        wsl_distro=eff_wsl_distro,
        allow_custom_binaries=allow_custom_binaries,
        runner=runner,
    )

    summary = {
        "schema_version": "1.0.0",
        "release_version": RELEASE_VERSION,
        "mode": norm_mode,
        "base_arm": base_arm,
        "stage2_cnn_rescore": True,
        "reused_stage1": reused_stage1,
        "reused_stage1_dir": str(s1_dir) if reused_stage1 else None,
        "preset_path": preset_cfg.get("_preset_path"),
        "scientific_parameters": sci_params,
        "caller_cwd": caller_cwd,
        "host_os": platform.system(),
        "host_platform": platform.platform(),
        "complex_id": eff_complex_id,
        "seed": eff_seed,
        "out_dir": str(eff_out_dir),
        "inputs": input_hashes,
        "stage1_native": stage1_res_opt,
        "stage2_cnn": stage2_res,
    }
    (eff_out_dir / "kite3_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _resolve_manifest_item_path(raw_val: str, manifest_dir: Path) -> Path:
    p = Path(raw_val).expanduser()
    if p.is_absolute():
        return p.resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.exists():
        return cwd_cand
    return (manifest_dir / p).resolve()


def load_batch_manifest(
    manifest_path: str | Path,
    default_out_root: Path,
    default_seed: Optional[int] = FROZEN_SCIENTIFIC_DEFAULTS["seed"],
) -> List[Dict[str, Any]]:
    mp = resolve_user_path(manifest_path)
    if not mp.is_file():
        raise FileNotFoundError(f"Batch manifest file not found: '{mp}'")
    manifest_dir = mp.parent
    resolved_out_root = resolve_user_path(default_out_root)

    raw_items: List[Dict[str, Any]] = []
    if mp.suffix.lower() == ".csv":
        with mp.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_items.append(dict(row))
    else:
        payload = json.loads(mp.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raw_items = payload
        elif isinstance(payload, dict):
            for k in ("jobs", "tasks", "cases", "complexes"):
                if isinstance(payload.get(k), list):
                    raw_items = payload[k]
                    break
            else:
                raise ValueError(
                    f"JSON batch manifest '{mp}' must be a list or an object with a 'jobs'/'tasks' list."
                )
        else:
            raise ValueError(f"Unsupported JSON manifest root type in '{mp}'")

    if not raw_items:
        raise ValueError(f"Batch manifest '{mp}' contains 0 jobs.")

    jobs: List[Dict[str, Any]] = []
    seen_job_ids: Dict[str, int] = {}
    seen_out_dirs: Dict[str, int] = {}

    for idx, item in enumerate(raw_items):
        rec_raw = item.get("receptor") or item.get("receptor_pdb")
        lig_raw = item.get("ligand") or item.get("query_sdf")
        box_raw = item.get("box") or item.get("box_json")
        if not (rec_raw and lig_raw and box_raw):
            raise ValueError(
                f"Manifest job index {idx} in '{mp}' is missing required 'receptor', 'ligand', or 'box' field."
            )
        rec_p = _resolve_manifest_item_path(str(rec_raw), manifest_dir)
        lig_p = _resolve_manifest_item_path(str(lig_raw), manifest_dir)
        box_p = _resolve_manifest_item_path(str(box_raw), manifest_dir)

        validate_no_crystal_reference(rec_p, role="receptor")
        validate_no_crystal_reference(lig_p, role="ligand")
        validate_no_crystal_reference(box_p, role="box")

        seed_val: Optional[int] = (
            int(item["seed"])
            if item.get("seed") not in (None, "")
            else (int(default_seed) if default_seed is not None else None)
        )

        cid = str(
            item.get("complex_id")
            or item.get("pdb_id")
            or item.get("job_id")
            or item.get("task_id")
            or rec_p.parent.name
            or f"JOB_{idx + 1:04d}"
        ).strip()

        is_csv = mp.suffix.lower() == ".csv"
        has_explicit_jid = (
            ("job_id" in item and item["job_id"] is not None and not (is_csv and item["job_id"] == ""))
            or ("task_id" in item and item["task_id"] is not None and not (is_csv and item["task_id"] == ""))
        )
        if has_explicit_jid:
            raw_jid_val = item["job_id"] if ("job_id" in item and item["job_id"] is not None) else item["task_id"]
            jid = str(raw_jid_val).strip()
            if not jid:
                raise ValueError(f"Unsafe or invalid empty job_id at manifest index {idx}.")
        else:
            if (
                not cid
                or cid in (".", "..")
                or "/" in cid
                or "\\" in cid
                or ":" in cid
            ):
                raise ValueError(
                    f"Unsafe or invalid complex_id '{cid}' for deriving job_id at manifest index {idx}."
                )
            jid = f"{cid}_seed{seed_val}" if seed_val is not None else f"{cid}"

        raw_out_dir = item.get("out_dir")
        if raw_out_dir not in (None, "") and str(raw_out_dir).strip():
            j_out = _resolve_manifest_item_path(str(raw_out_dir).strip(), manifest_dir)
        else:
            if (
                not jid
                or jid in (".", "..")
                or "/" in jid
                or "\\" in jid
                or ":" in jid
            ):
                raise ValueError(
                    f"Unsafe or invalid job_id '{jid}' at manifest index {idx}: "
                    "when 'out_dir' is not explicitly specified, 'job_id' must be a single safe directory name "
                    "without '.', '..', '/', '\\', or ':'."
                )
            j_out = (resolved_out_root / jid).resolve()
            if j_out.parent != resolved_out_root or not j_out.is_relative_to(resolved_out_root):
                raise ValueError(
                    f"Unsafe job_id '{jid}' at manifest index {idx}: derived output directory '{j_out}' "
                    f"escapes batch output root '{resolved_out_root}'."
                )

        if jid in seen_job_ids:
            prev_idx = seen_job_ids[jid]
            raise ValueError(
                f"Duplicate batch job_id '{jid}' at manifest index {idx} (already used at index {prev_idx}). "
                "Every batch job must have a unique 'job_id'."
            )
        seen_job_ids[jid] = idx

        out_norm = os.path.normcase(str(Path(j_out).resolve()))
        if out_norm in seen_out_dirs:
            prev_idx = seen_out_dirs[out_norm]
            raise ValueError(
                f"Duplicate batch output directory '{j_out}' at manifest index {idx} "
                f"(collides with job at index {prev_idx}). Every batch job must resolve to a distinct 'out_dir'."
            )
        seen_out_dirs[out_norm] = idx

        reuse_s1 = (
            _resolve_manifest_item_path(str(item["reuse_stage1_dir"]), manifest_dir)
            if item.get("reuse_stage1_dir")
            else None
        )

        jobs.append(
            {
                "job_id": jid,
                "complex_id": cid,
                "seed": seed_val if seed_val is not None else int(FROZEN_SCIENTIFIC_DEFAULTS["seed"]),
                "receptor": rec_p,
                "ligand": lig_p,
                "box": box_p,
                "out_dir": j_out,
                "reuse_stage1_dir": reuse_s1,
            }
        )
    return jobs


parse_batch_manifest = load_batch_manifest


def run_batch_manifest(
    mode: str,
    manifest_path: str | Path,
    out_dir: str | Path,
    seed: Optional[int] = None,
    preset: Optional[str | Path] = None,
    threads: int = 2,
    workers: int = 1,
    gpu_device: str = "0",
    cpu_only: bool = False,
    cpu_affinity: Optional[str] = None,
    explicit_engine_bin: Optional[str | Path] = None,
    explicit_nms_helper: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    explicit_weights_root: Optional[str | Path] = None,
    explicit_gnina_bin: Optional[str | Path] = None,
    explicit_gnina_env_json: Optional[str | Path] = None,
    wsl_distro: Optional[str] = None,
    allow_custom_binaries: bool = False,
    install_root: Optional[Path] = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    norm_mode = normalize_mode(mode)
    preset_cfg = load_preset(norm_mode, explicit_preset=preset, install_root=install_root)
    eff_seed = int(seed if seed is not None else preset_cfg["scientific_parameters"]["seed"])
    out_root = resolve_user_path(out_dir)

    # Validate and parse all batch jobs (including job_id containment and collision checks) BEFORE any mkdir or subprocess!
    jobs = load_batch_manifest(manifest_path, default_out_root=out_root, default_seed=eff_seed)
    out_root.mkdir(parents=True, exist_ok=True)
    max_workers = max(1, int(workers))

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []

    def _exec_one(job: Dict[str, Any]) -> Dict[str, Any]:
        return run_single_complex(
            mode=norm_mode,
            receptor=job["receptor"],
            ligand=job["ligand"],
            box=job["box"],
            out_dir=job["out_dir"],
            complex_id=job["complex_id"],
            seed=job["seed"],
            preset=preset,
            reuse_stage1_dir=job["reuse_stage1_dir"],
            threads=threads,
            gpu_device=gpu_device,
            cpu_only=cpu_only,
            cpu_affinity=cpu_affinity,
            explicit_engine_bin=explicit_engine_bin,
            explicit_nms_helper=explicit_nms_helper,
            bin_root=bin_root,
            explicit_weights_root=explicit_weights_root,
            explicit_gnina_bin=explicit_gnina_bin,
            explicit_gnina_env_json=explicit_gnina_env_json,
            wsl_distro=wsl_distro,
            allow_custom_binaries=allow_custom_binaries,
            install_root=install_root,
            runner=runner,
        )

    if max_workers == 1:
        for job in jobs:
            results.append(_exec_one(job))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_exec_one, job) for job in jobs]
            for fut in futs:
                results.append(fut.result())

    batch_wall_s = time.perf_counter() - t0
    batch_summary = {
        "schema_version": "1.0.0",
        "release_version": RELEASE_VERSION,
        "mode": norm_mode,
        "manifest_path": str(resolve_user_path(manifest_path)),
        "out_dir": str(out_root),
        "workers": max_workers,
        "threads_per_worker": int(threads),
        "total_jobs": len(jobs),
        "completed_jobs": len(results),
        "batch_wall_seconds": round(batch_wall_s, 6),
        "jobs": results,
    }
    (out_root / "kite3_batch_summary.json").write_text(
        json.dumps(batch_summary, indent=2), encoding="utf-8"
    )
    return batch_summary


def run_doctor(
    explicit_engine_bin: Optional[str | Path] = None,
    explicit_nms_helper: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    explicit_weights_root: Optional[str | Path] = None,
    explicit_gnina_bin: Optional[str | Path] = None,
    explicit_gnina_env_json: Optional[str | Path] = None,
    wsl_distro: Optional[str] = None,
    gpu_device: str = "0",
    cpu_only: bool = False,
    allow_custom_binaries: bool = False,
    require_cnn: bool = False,
    install_root: Optional[str | Path] = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    """
    Check KITE3 installation health (presets, weights SHA-256, Stage-1 C1 & Arm A binaries,
    NMS helper ELF, 1A30 fixture, WSL2 availability on Windows, and optional external GNINA 1.3.3)
    without invoking any scientific docking run.
    """
    root = get_install_root(install_root)
    win = is_windows_host()
    eff_wsl_distro = (
        str(wsl_distro).strip()
        if (wsl_distro is not None and str(wsl_distro).strip())
        else os.environ.get("KITE3_WSL_DISTRO", "").strip() or None
    )

    checks: Dict[str, Any] = {}
    errors: List[str] = []

    # 1. Presets check
    presets_status: Dict[str, Any] = {}
    for m in VALID_MODES:
        try:
            p_cfg = load_preset(m, install_root=root)
            presets_status[m] = {"ok": True, "path": p_cfg.get("_preset_path")}
        except Exception as exc:
            presets_status[m] = {"ok": False, "error": str(exc)}
            errors.append(f"Preset {m}: {exc}")
    checks["presets"] = presets_status

    # 2. Weights check
    try:
        checks["weights"] = {"ok": True, **resolve_and_verify_weights_root(root, explicit_weights_root, allow_custom_binaries)}
    except Exception as exc:
        checks["weights"] = {"ok": False, "error": str(exc)}
        errors.append(f"Weights: {exc}")

    # 3. Fixture 1a30 check (and verify kristal_ligand.sdf exclusion)
    fix_dir = root / "fixtures" / "1a30"
    crystal_present = (fix_dir / "kristal_ligand.sdf").exists() or (fix_dir / "crystal_ligand.sdf").exists()
    fix_files_ok = all((fix_dir / fn).is_file() for fn in ("receptor.pdb", "query.sdf", "box.json", "FIXTURE_PROVENANCE.json"))
    checks["fixture_1a30"] = {
        "ok": bool(fix_files_ok and not crystal_present),
        "path": str(fix_dir),
        "crystal_ligand_excluded": not crystal_present,
    }
    if not checks["fixture_1a30"]["ok"]:
        errors.append(f"Fixture 1A30 check failed (files_ok={fix_files_ok}, crystal_present={crystal_present})")

    # 4. Stage-1 binaries for current host platform
    stage1_bins: Dict[str, Any] = {}
    for arm in ("C1", "A"):
        try:
            b_info = resolve_stage1_engine_binary(
                base_arm=arm,
                explicit_engine_bin=explicit_engine_bin if arm == "C1" else None,
                bin_root=bin_root,
                install_root=root,
                allow_custom=allow_custom_binaries,
            )
            stage1_bins[arm] = {"ok": True, **b_info}
        except Exception as exc:
            stage1_bins[arm] = {"ok": False, "error": str(exc)}
            errors.append(f"Stage-1 {arm} binary: {exc}")
    checks["stage1_binaries"] = stage1_bins

    # 5. NMS helper ELF binary
    try:
        nms_info = resolve_and_verify_binary(
            artifact_key="nms_helper_linux_elf",
            explicit_path=explicit_nms_helper,
            env_var_name="KITE3_NMS_HELPER",
            bin_root=bin_root,
            install_root=root,
            allow_custom=allow_custom_binaries,
        )
        checks["nms_helper_binary"] = {"ok": True, **nms_info}
    except Exception as exc:
        checks["nms_helper_binary"] = {"ok": False, "error": str(exc)}
        if require_cnn:
            errors.append(f"NMS helper binary: {exc}")

    # 6. WSL2 availability on Windows
    if win:
        try:
            wsl_cmd, host_env = build_wsl_env_command(
                linux_cmd=["uname", "-sr"],
                wsl_distro=eff_wsl_distro,
            )
            proc = runner(wsl_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
            if proc.returncode == 0:
                checks["wsl2"] = {
                    "ok": True,
                    "distro": eff_wsl_distro,
                    "uname": (proc.stdout or "").strip(),
                }
            else:
                checks["wsl2"] = {
                    "ok": False,
                    "distro": eff_wsl_distro,
                    "error": (proc.stderr or proc.stdout or "").strip(),
                }
                if require_cnn:
                    errors.append(f"WSL2 unavailable: {checks['wsl2']['error']}")
        except Exception as exc:
            checks["wsl2"] = {"ok": False, "distro": eff_wsl_distro, "error": str(exc)}
            if require_cnn:
                errors.append(f"WSL2 error: {exc}")
    else:
        checks["wsl2"] = {"ok": True, "not_required_on_linux": True}

    # 7. External GNINA 1.3.3 probe (if configured or discoverable)
    try:
        gnina_bin = resolve_gnina_binary(
            explicit_gnina_bin=explicit_gnina_bin,
            use_wsl=win,
            wsl_distro=eff_wsl_distro,
            runner=runner,
        )
        gnina_overrides = load_gnina_env_overrides(
            gnina_env_json=explicit_gnina_env_json,
            gnina_bin=gnina_bin,
            wsl_distro=eff_wsl_distro,
            use_wsl=win,
            runner=runner,
        )
        gnina_env = build_gnina_runtime_env(
            gnina_env_overrides=gnina_overrides,
            gpu_device=gpu_device,
            cpu_only=cpu_only,
        )
        probe = probe_gnina_binary(
            gnina_bin=gnina_bin,
            gnina_env=gnina_env,
            use_wsl=win,
            wsl_distro=eff_wsl_distro,
            allow_custom=allow_custom_binaries,
            runner=runner,
        )
        checks["gnina_external"] = {"ok": True, **probe}
    except Exception as exc:
        checks["gnina_external"] = {
            "ok": False,
            "optional_for_stage1_only": not require_cnn,
            "official_release_asset": OFFICIAL_GNINA_V133_ASSET_METADATA,
            "error": str(exc),
        }
        if require_cnn:
            errors.append(f"External GNINA 1.3.3: {exc}")

    overall_ok = len(errors) == 0
    return {
        "schema_version": "1.0.0",
        "release_version": RELEASE_VERSION,
        "command": "doctor",
        "scientific_engine_invocations": 0,
        "host_os": platform.system(),
        "host_platform": platform.platform(),
        "install_root": str(root),
        "overall_ok": overall_ok,
        "errors": errors,
        "checks": checks,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kite3",
        description=(
            f"KITE3 v{RELEASE_VERSION} Portable Docking Launcher. "
            "Supports frozen native modes ('C1', 'A') and two-stage full pre-NMS union pool "
            "GNINA 1.3.3 --score_only rescoring + symmetry NMS modes ('C1+CNN', 'A+CNN')."
        ),
    )
    parser.add_argument(
        "subcommand",
        nargs="?",
        choices=["run", "batch", "doctor"],
        help="Optional subcommand: 'run' (single complex), 'batch' (manifest), or 'doctor' (environment check).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"kite3 {RELEASE_VERSION}",
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Run non-docking environment & binary SHA-256 verification (equivalent to 'kite3 doctor').",
    )
    parser.add_argument(
        "--require-cnn",
        action="store_true",
        help="With 'doctor' / '--check-env', require external GNINA 1.3.3 and WSL2/NMS helper to be configured.",
    )
    parser.add_argument(
        "--mode",
        "-m",
        default="C1",
        help="Execution mode: C1, A, C1+CNN, or A+CNN (default: C1).",
    )
    parser.add_argument(
        "--preset",
        help="Optional preset name or path (defaults to presets/{c1,a,c1_cnn,a_cnn}.json matching --mode).",
    )
    parser.add_argument("--receptor", "-r", help="Path to prepared receptor PDB file.")
    parser.add_argument("--ligand", "-l", help="Path to prepared query ligand SDF file (never kristal_ligand.sdf).")
    parser.add_argument("--box", "-b", help="Path to search pocket box.json file.")
    parser.add_argument("--out-dir", "-o", help="Output directory for docking artifacts.")
    parser.add_argument("--out", help="Optional explicit output path for top-10 SDF poses.")
    parser.add_argument("--json", dest="result_json", help="Optional explicit output path for docking_result.json.")
    parser.add_argument("--trace-out", dest="trace_json", help="Optional explicit output path for pre_nms_trace.json.")
    parser.add_argument("--complex-id", "--pdb-id", dest="complex_id", help="Optional complex/PDB identifier.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Random seed (default: {FROZEN_SCIENTIFIC_DEFAULTS['seed']}).",
    )
    parser.add_argument(
        "--reuse-stage1-dir",
        help=(
            "For C1+CNN and A+CNN: reuse existing Stage-1 directory containing poses_top10.sdf and "
            "pre_nms_trace.json without re-running Stage-1 search."
        ),
    )
    parser.add_argument(
        "--manifest",
        help="Path to batch manifest file (.json or .csv) for multi-complex execution.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="RAYON_NUM_THREADS per engine/helper invocation (default: 2).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Concurrent job workers for batch manifest execution (default: 1).",
    )
    parser.add_argument(
        "--gpu-device",
        default="0",
        help="CUDA_VISIBLE_DEVICES value for external GNINA in CNN modes (default: '0').",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Disable GPU usage for external GNINA in CNN modes (sets CUDA_VISIBLE_DEVICES='' and passes --no_gpu).",
    )
    parser.add_argument(
        "--cpu-affinity",
        default=None,
        help="Optional explicit CPU affinity list (e.g. '0,2'); never set unless explicitly requested.",
    )
    parser.add_argument(
        "--engine-bin",
        default=None,
        help="Explicit path to Stage-1 native binary (overrides KITE3_ENGINE_BIN and default search order).",
    )
    parser.add_argument(
        "--nms-helper",
        default=None,
        help="Explicit path to bfhc01_rust_nms_helper ELF binary (overrides KITE3_NMS_HELPER).",
    )
    parser.add_argument(
        "--install-root",
        default=None,
        help="Explicit KITE3 installation root directory containing presets/ and weights/ (overrides KITE3_INSTALL_ROOT).",
    )
    parser.add_argument(
        "--bin-root",
        default=None,
        help="Explicit binary root directory containing windows-x86_64/ and linux-x86_64/ (overrides KITE3_BIN_ROOT).",
    )
    parser.add_argument(
        "--weights-root",
        default=None,
        help="Explicit weights root directory (overrides KITE3_WEIGHTS_ROOT and <install_root>/weights).",
    )
    parser.add_argument(
        "--gnina-bin",
        default=None,
        help="Explicit path to external GNINA 1.3.3 binary (overrides KITE3_GNINA_BIN).",
    )
    parser.add_argument(
        "--gnina-env-json",
        default=None,
        help="Optional path to JSON file defining environment variables (e.g. LD_LIBRARY_PATH) for GNINA (overrides KITE3_GNINA_ENV_JSON).",
    )
    parser.add_argument(
        "--wsl-distro",
        default=None,
        help="Optional WSL2 Linux distribution name on Windows (e.g. 'Ubuntu-24.04'; overrides KITE3_WSL_DISTRO).",
    )
    parser.add_argument(
        "--allow-custom-binaries",
        action="store_true",
        help="Allow user-recompiled binaries or weights whose SHA-256 differs from the frozen release digests.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to write the CLI execution or doctor report JSON.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.subcommand == "doctor" or args.check_env:
            rep = run_doctor(
                explicit_engine_bin=args.engine_bin,
                explicit_nms_helper=args.nms_helper,
                bin_root=args.bin_root,
                explicit_weights_root=args.weights_root,
                explicit_gnina_bin=args.gnina_bin,
                explicit_gnina_env_json=args.gnina_env_json,
                wsl_distro=args.wsl_distro,
                gpu_device=args.gpu_device,
                cpu_only=args.cpu_only,
                allow_custom_binaries=args.allow_custom_binaries,
                require_cnn=args.require_cnn,
                install_root=args.install_root,
            )
            if args.json_out:
                out_p = resolve_user_path(args.json_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(json.dumps(rep, indent=2))
            return 0 if rep["overall_ok"] else 1

        if args.subcommand == "batch" or args.manifest:
            if not args.manifest:
                parser.error("--manifest is required for batch execution.")
            if not args.out_dir:
                parser.error("--out-dir is required for batch execution.")
            rep = run_batch_manifest(
                mode=args.mode,
                manifest_path=args.manifest,
                out_dir=args.out_dir,
                seed=args.seed,
                preset=args.preset,
                threads=args.threads,
                workers=args.workers,
                gpu_device=args.gpu_device,
                cpu_only=args.cpu_only,
                cpu_affinity=args.cpu_affinity,
                explicit_engine_bin=args.engine_bin,
                explicit_nms_helper=args.nms_helper,
                bin_root=args.bin_root,
                explicit_weights_root=args.weights_root,
                explicit_gnina_bin=args.gnina_bin,
                explicit_gnina_env_json=args.gnina_env_json,
                wsl_distro=args.wsl_distro,
                allow_custom_binaries=args.allow_custom_binaries,
                install_root=args.install_root,
            )
            if args.json_out:
                out_p = resolve_user_path(args.json_out)
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(json.dumps(rep, indent=2))
            return 0

        # Single complex execution
        if not (args.receptor and args.ligand and args.box):
            parser.error(
                "Single-complex execution requires --receptor, --ligand, and --box "
                "(or pass 'doctor' / '--check-env', or '--manifest' for batch runs)."
            )
        if not (args.out_dir or args.out):
            parser.error("Single-complex execution requires --out-dir (or --out).")

        rep = run_single_complex(
            mode=args.mode,
            receptor=args.receptor,
            ligand=args.ligand,
            box=args.box,
            out_dir=args.out_dir,
            out_sdf=args.out,
            result_json=args.result_json,
            trace_json=args.trace_json,
            complex_id=args.complex_id,
            seed=args.seed,
            preset=args.preset,
            reuse_stage1_dir=args.reuse_stage1_dir,
            threads=args.threads,
            gpu_device=args.gpu_device,
            cpu_only=args.cpu_only,
            cpu_affinity=args.cpu_affinity,
            explicit_engine_bin=args.engine_bin,
            explicit_nms_helper=args.nms_helper,
            bin_root=args.bin_root,
            explicit_weights_root=args.weights_root,
            explicit_gnina_bin=args.gnina_bin,
            explicit_gnina_env_json=args.gnina_env_json,
            wsl_distro=args.wsl_distro,
            allow_custom_binaries=args.allow_custom_binaries,
            install_root=args.install_root,
        )
        if args.json_out:
            out_p = resolve_user_path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return 0

    except Exception as exc:
        err_obj = {
            "status": "ERROR",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(err_obj, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
