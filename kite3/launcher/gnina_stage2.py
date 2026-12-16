"""
Stage-2 Pre-NMS Union Pool (`U_union`) GNINA 1.3.3 `--score_only` Rescoring
and Symmetry-Aware Greedy NMS (`B3`) Pipeline for KITE3 (`C1+CNN` and `A+CNN`).
Pure Python 3 standard library only.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .constants import (
    FROZEN_ARTIFACTS,
    OFFICIAL_GNINA_V133_ASSET_METADATA,
    REFERENCE_GNINA_1_3_3_BYTES,
    REFERENCE_GNINA_1_3_3_SHA256,
)
from .paths_and_wsl import (
    build_wsl_env_command,
    is_windows_host,
    resolve_and_verify_binary,
    resolve_user_path,
    sha256_file,
    stage_binary_to_cache_dir,
    stage_wsl_binary_to_cache,
    validate_no_crystal_reference,
    windows_path_to_wsl,
)

_FLOAT_TOKEN_PATTERN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_STRICT_FLOAT_RE = re.compile(rf"^{_FLOAT_TOKEN_PATTERN}$")
_RAW_METRIC_LINE_RE = re.compile(r"^\s*(Affinity|CNNscore|CNNaffinity|CNNvariance):\s*(.*?)\s*$", re.MULTILINE)

RE_AFFINITY = re.compile(
    rf"Affinity:\s*({_FLOAT_TOKEN_PATTERN})(?=\s|$)\s*(?:\({_FLOAT_TOKEN_PATTERN}\)\s*)?\(kcal/mol\)"
)
RE_CNNSCORE = re.compile(rf"CNNscore:\s*({_FLOAT_TOKEN_PATTERN})(?=\s|$)")
RE_CNNAFF = re.compile(rf"CNNaffinity:\s*({_FLOAT_TOKEN_PATTERN})(?=\s|$)")
RE_CNNVAR = re.compile(rf"CNNvariance:\s*({_FLOAT_TOKEN_PATTERN})(?=\s|$)")


def _parse_strict_finite_float(token: str, label: str) -> float:
    tok = token.strip()
    if not _STRICT_FLOAT_RE.match(tok):
        raise ValueError(f"Malformed numeric token for {label}: {token!r}")
    val = float(tok)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value for {label}: {token!r}")
    return val


def parse_gnina_score_only_stdout(
    stdout_text: str,
    expected_count: int,
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """
    Parse GNINA 1.3.3 `--score_only` stdout across all `expected_count` poses in `pool_poses.sdf`.
    Supports both fixed-decimal and scientific-notation (`1e-05`, `6.2e-01`, `-1.25E+01`) floats,
    validates `math.isfinite()` on every value, and fails closed if any metric line contains a
    malformed or non-finite token (`nan`, `inf`, `1.5xyz`) or if pose counts mismatch `expected_count`.
    """
    if expected_count <= 0:
        raise ValueError(f"expected_count must be >= 1, got {expected_count}")

    text = stdout_text or ""

    # Fail-closed validation on every metric line present in stdout
    for m_line in _RAW_METRIC_LINE_RE.finditer(text):
        label = m_line.group(1)
        rest = m_line.group(2)
        if not rest:
            raise RuntimeError(f"Missing numeric value after '{label}:' in GNINA stdout")
        first_tok = rest.split()[0]
        _parse_strict_finite_float(first_tok, label)
        if label == "Affinity" and not RE_AFFINITY.match(f"Affinity: {rest}"):
            raise RuntimeError(f"Malformed Affinity line in GNINA stdout: 'Affinity: {rest}'")
        if label in ("CNNscore", "CNNaffinity", "CNNvariance") and len(rest.split()) != 1:
            raise RuntimeError(f"Unexpected trailing tokens on {label} line in GNINA stdout: '{label}: {rest}'")

    affs = [_parse_strict_finite_float(m.group(1), "Affinity") for m in RE_AFFINITY.finditer(text)]
    cnns = [_parse_strict_finite_float(m.group(1), "CNNscore") for m in RE_CNNSCORE.finditer(text)]
    caffs = [_parse_strict_finite_float(m.group(1), "CNNaffinity") for m in RE_CNNAFF.finditer(text)]
    cvars = [_parse_strict_finite_float(m.group(1), "CNNvariance") for m in RE_CNNVAR.finditer(text)]

    if not (len(affs) == len(cnns) == len(caffs) == expected_count):
        raise RuntimeError(
            f"GNINA score_only count mismatch: expected={expected_count}, "
            f"got aff={len(affs)}, cnnscore={len(cnns)}, cnnaff={len(caffs)}"
        )
    if len(cvars) not in (0, expected_count):
        raise RuntimeError(
            f"GNINA CNNvariance count mismatch: expected 0 or {expected_count}, got {len(cvars)}"
        )
    if len(cvars) == 0:
        cvars = [0.0] * expected_count
    return affs, cnns, caffs, cvars


def load_gnina_env_overrides(
    gnina_env_json: Optional[str | Path] = None,
    gnina_bin: Optional[str | Path] = None,
    wsl_distro: Optional[str] = None,
    use_wsl: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, str]:
    """
    Load optional JSON environment overrides (e.g. `LD_LIBRARY_PATH` for CUDA/cuDNN libraries)
    from `--gnina-env-json` or `KITE3_GNINA_ENV_JSON`, or auto-discover a sibling `env.json`
    next to `gnina_bin` if present. Never hardcoded to any laptop path.
    Supports both nested `{"env": {"KEY": "VAL"}}` and top-level `{"KEY": "VAL"}` schemas,
    and supports both host files and WSL2 POSIX paths (`/home/...`) when `use_wsl=True`.
    """
    raw_spec = (
        str(gnina_env_json).strip()
        if (gnina_env_json is not None and str(gnina_env_json).strip())
        else os.environ.get("KITE3_GNINA_ENV_JSON", "").strip()
    )
    is_explicit = bool(raw_spec)

    if not raw_spec and gnina_bin is not None and str(gnina_bin).strip():
        bin_str = str(gnina_bin).strip()
        if use_wsl:
            wsl_bin = bin_str if bin_str.startswith("/") else windows_path_to_wsl(resolve_user_path(bin_str))
            sibling_posix = wsl_bin.rsplit("/", 1)[0] + "/env.json" if "/" in wsl_bin else ""
            if sibling_posix:
                chk_cmd, host_env = build_wsl_env_command(
                    linux_cmd=["test", "-f", sibling_posix],
                    wsl_distro=wsl_distro,
                )
                chk_proc = runner(chk_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
                if chk_proc.returncode == 0:
                    raw_spec = sibling_posix
        else:
            sibling_local = resolve_user_path(bin_str).parent / "env.json"
            if sibling_local.is_file():
                raw_spec = str(sibling_local)

    if not raw_spec:
        return {}

    json_text: Optional[str] = None
    # On Windows with WSL2, if the user supplied or auto-discovered a POSIX path inside WSL (e.g. /home/.../env.json)
    if use_wsl and raw_spec.startswith("/") and not Path(raw_spec).is_file():
        wsl_cmd, host_env = build_wsl_env_command(
            linux_cmd=["cat", raw_spec],
            wsl_distro=wsl_distro,
        )
        proc = runner(wsl_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
        if proc.returncode != 0:
            if not is_explicit:
                return {}
            raise FileNotFoundError(
                f"Could not read GNINA env JSON inside WSL2 at '{raw_spec}' (rc={proc.returncode}): "
                f"{(proc.stderr or '').strip()}"
            )
        json_text = proc.stdout
    else:
        p = resolve_user_path(raw_spec)
        if not p.is_file():
            if not is_explicit:
                return {}
            raise FileNotFoundError(f"GNINA environment JSON file not found: '{p}'")
        json_text = p.read_text(encoding="utf-8")

    try:
        raw_cfg = json.loads(json_text)
    except Exception as exc:
        raise ValueError(f"Invalid JSON in GNINA environment file '{raw_spec}': {exc}") from exc

    if not isinstance(raw_cfg, dict):
        raise ValueError(f"GNINA environment JSON must be a JSON object, got {type(raw_cfg).__name__}")

    out: Dict[str, str] = {}
    if isinstance(raw_cfg.get("env"), dict):
        for k, v in raw_cfg["env"].items():
            if isinstance(v, (str, int, float)):
                out[str(k)] = str(v)
    for k, v in raw_cfg.items():
        if k != "env" and isinstance(v, (str, int, float)):
            out[str(k)] = str(v)
    return out


def build_gnina_runtime_env(
    gnina_env_overrides: Optional[Mapping[str, str]] = None,
    gpu_device: str = "0",
    cpu_only: bool = False,
) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if gnina_env_overrides:
        for k, v in gnina_env_overrides.items():
            env[str(k)] = str(v)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    if cpu_only:
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_device)
    return env


def resolve_gnina_binary(
    explicit_gnina_bin: Optional[str | Path] = None,
    use_wsl: bool = False,
    wsl_distro: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """
    Resolve external GNINA 1.3.3 binary path:
      1. Explicit `--gnina-bin` CLI flag or `KITE3_GNINA_BIN` environment variable
      2. `gnina` on `PATH` (via `which gnina` in WSL2 on Windows, or `shutil.which("gnina")` on Linux)
    Fails closed with a clear error message if not found.
    """
    raw = (
        str(explicit_gnina_bin).strip()
        if (explicit_gnina_bin is not None and str(explicit_gnina_bin).strip())
        else os.environ.get("KITE3_GNINA_BIN", "").strip()
    )

    if use_wsl:
        if raw:
            if not raw.startswith("/"):
                raw = windows_path_to_wsl(resolve_user_path(raw))
            wsl_cmd, host_env = build_wsl_env_command(
                linux_cmd=["test", "-f", raw],
                wsl_distro=wsl_distro,
            )
            proc = runner(wsl_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
            if proc.returncode != 0:
                raise FileNotFoundError(
                    f"Specified GNINA binary not found inside WSL2: '{raw}'. "
                    "Verify --gnina-bin / KITE3_GNINA_BIN and --wsl-distro."
                )
            return raw

        wsl_cmd, host_env = build_wsl_env_command(
            linux_cmd=["sh", "-c", "command -v gnina"],
            wsl_distro=wsl_distro,
        )
        proc = runner(wsl_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
        found = (proc.stdout or "").strip()
        if proc.returncode == 0 and found:
            return found.splitlines()[0].strip()
        raise FileNotFoundError(
            "External GNINA 1.3.3 binary not found in WSL2 PATH. "
            "Pass --gnina-bin /path/to/gnina or set KITE3_GNINA_BIN (and optional --gnina-env-json / KITE3_GNINA_ENV_JSON)."
        )

    # Native Linux execution
    if raw:
        p = resolve_user_path(raw)
        if not p.is_file():
            raise FileNotFoundError(
                f"Specified GNINA binary does not exist: '{p}'. "
                "Verify --gnina-bin or KITE3_GNINA_BIN."
            )
        return str(p)

    which_gnina = shutil.which("gnina")
    if which_gnina:
        return str(Path(which_gnina).resolve())

    raise FileNotFoundError(
        "External GNINA 1.3.3 binary not found on PATH. "
        "Pass --gnina-bin /path/to/gnina or set KITE3_GNINA_BIN (and optional --gnina-env-json / KITE3_GNINA_ENV_JSON)."
    )


def probe_gnina_binary(
    gnina_bin: str,
    gnina_env: Mapping[str, str],
    use_wsl: bool = False,
    wsl_distro: Optional[str] = None,
    allow_custom: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    """
    Inspect external GNINA binary SHA-256 and `--version` output without running any scientific docking.
    Verifies SHA-256 against the official GNINA v1.3.3 release asset (`gnina.cuda12.8.static`,
    `3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172`) unless `allow_custom=True`.
    """
    if use_wsl:
        sha_cmd, host_env = build_wsl_env_command(
            linux_cmd=["sha256sum", gnina_bin],
            wsl_distro=wsl_distro,
        )
        sha_proc = runner(sha_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
        if sha_proc.returncode != 0:
            raise RuntimeError(
                f"Failed computing SHA-256 of GNINA inside WSL2 at '{gnina_bin}': {(sha_proc.stderr or '').strip()}"
            )
        gnina_sha = (sha_proc.stdout or "").split()[0].strip()

        ver_cmd, host_env = build_wsl_env_command(
            linux_cmd=[gnina_bin, "--version"],
            linux_env=gnina_env,
            wsl_distro=wsl_distro,
        )
        ver_proc = runner(ver_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
    else:
        gnina_sha = sha256_file(Path(gnina_bin))
        full_env = os.environ.copy()
        full_env.update(gnina_env)
        ver_proc = runner([gnina_bin, "--version"], env=full_env, capture_output=True, text=True, encoding="utf-8")

    ver_out = ((ver_proc.stdout or "") + "\n" + (ver_proc.stderr or "")).strip()
    if ver_proc.returncode != 0:
        hint = ""
        if "error while loading shared libraries" in ver_out:
            hint = (
                " (Hint: gnina.cuda12.8.static requires CUDA 12.8 / cuDNN 9 shared libraries such as libcudnn.so.9; "
                "provide --gnina-env-json / KITE3_GNINA_ENV_JSON or a sibling env.json with LD_LIBRARY_PATH)"
            )
        raise RuntimeError(
            f"GNINA '--version' check failed (rc={ver_proc.returncode}): {ver_out}{hint}"
        )

    if not allow_custom and gnina_sha != REFERENCE_GNINA_1_3_3_SHA256:
        raise RuntimeError(
            f"GNINA binary SHA-256 mismatch at '{gnina_bin}': expected official v1.3.3 gnina.cuda12.8.static digest "
            f"{REFERENCE_GNINA_1_3_3_SHA256}, got {gnina_sha} "
            "(pass --allow-custom-binaries only if intentionally testing a non-reference GNINA build)."
        )

    return {
        "gnina_bin": gnina_bin,
        "sha256": gnina_sha,
        "matches_reference_1_3_3_elf": gnina_sha == REFERENCE_GNINA_1_3_3_SHA256,
        "reference_1_3_3_sha256": REFERENCE_GNINA_1_3_3_SHA256,
        "reference_1_3_3_bytes": REFERENCE_GNINA_1_3_3_BYTES,
        "official_release_asset": OFFICIAL_GNINA_V133_ASSET_METADATA,
        "version_output": ver_out,
        "is_v1_3_3": "1.3.3" in ver_out,
    }


def prepare_executable_nms_helper(
    explicit_nms_helper: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    install_root: Optional[Path] = None,
    allow_custom: bool = False,
    use_wsl: bool = False,
    wsl_distro: Optional[str] = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    """
    Resolve `bfhc01_rust_nms_helper`, verify its SHA-256 on the host, and ensure an executable
    Linux ELF path (staging atomically into `$XDG_CACHE_HOME/kite3/bin/<sha12>/bfhc01_rust_nms_helper`
    or `$HOME/.cache/kite3/bin/<sha12>/bfhc01_rust_nms_helper` when running via WSL2 or when
    located on DrvFs `/mnt/...` or lacking `+x`). Never uses `/tmp`.
    """
    info = resolve_and_verify_binary(
        artifact_key="nms_helper_linux_elf",
        explicit_path=explicit_nms_helper,
        env_var_name="KITE3_NMS_HELPER",
        bin_root=bin_root,
        install_root=install_root,
        allow_custom=allow_custom,
    )
    host_path = Path(info["resolved_path"])
    expected_sha = info["expected_sha256"]

    if use_wsl:
        staged_wsl_path, verified_sha = stage_wsl_binary_to_cache(
            host_src_path=host_path,
            wsl_distro=wsl_distro,
            expected_sha256=expected_sha,
            allow_custom=allow_custom,
            runner=runner,
        )
        info["execution_path"] = staged_wsl_path
        info["staged_to_user_cache"] = True
        info["verified_execution_sha256"] = verified_sha
        return info

    # Native Linux (or Linux inside WSL2): stage to user cache if on /mnt/... or not executable
    str_host = str(host_path)
    if str_host.startswith("/mnt/") or not os.access(host_path, os.X_OK):
        staged_path, verified_sha = stage_binary_to_cache_dir(
            src_path=host_path,
            expected_sha256=expected_sha,
            allow_custom=allow_custom,
        )
        info["execution_path"] = str(staged_path)
        info["staged_to_user_cache"] = True
        info["verified_execution_sha256"] = verified_sha
    else:
        info["execution_path"] = str_host
        info["staged_to_user_cache"] = False
        info["verified_execution_sha256"] = info["sha256"]

    return info


def run_stage2_cnn_rescore_single(
    base_arm: str,
    job_id: str,
    complex_id: str,
    seed: int,
    receptor_pdb: Path,
    query_sdf: Path,
    stage1_top10_sdf: Path,
    stage1_trace_json: Path,
    out_dir: Path,
    final_out_sdf: Optional[Path] = None,
    threads: int = 2,
    gpu_device: str = "0",
    cpu_only: bool = False,
    cpu_affinity: Optional[str] = None,
    explicit_nms_helper: Optional[str | Path] = None,
    bin_root: Optional[str | Path] = None,
    install_root: Optional[Path] = None,
    explicit_gnina_bin: Optional[str | Path] = None,
    explicit_gnina_env_json: Optional[str | Path] = None,
    wsl_distro: Optional[str] = None,
    allow_custom_binaries: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Dict[str, Any]:
    """
    Execute the frozen KITE3 Stage-2 CNN rescoring pipeline on a single complex's Stage-1
    full pre-NMS union candidate pool (`U_union`):
      1. `bfhc01_rust_nms_helper prepare-and-verify` -> exports `pool_poses.sdf` and verifies `B1 == Native`
      2. External `gnina --score_only --cpu 1` (`default_ensemble`) -> writes `gnina_scores.json`
      3. `bfhc01_rust_nms_helper select-b3` -> ranks `U_union` by `-CNNscore` with `0.25 A` dedup + `1.50 A`
         heavy-atom symmetry-aware greedy NMS (`<= 10` poses, zero coordinate modifications) -> `b3_poses_top10.sdf`.
    """
    validate_no_crystal_reference(receptor_pdb, role="receptor")
    validate_no_crystal_reference(query_sdf, role="ligand")

    if not receptor_pdb.is_file():
        raise FileNotFoundError(f"Receptor PDB file not found: '{receptor_pdb}'")
    if not query_sdf.is_file():
        raise FileNotFoundError(f"Ligand query SDF file not found: '{query_sdf}'")
    if not stage1_trace_json.is_file() or stage1_trace_json.stat().st_size == 0:
        raise FileNotFoundError(
            f"Stage-1 pre-NMS union pool trace ('pre_nms_trace.json') is required for {base_arm}+CNN "
            f"but was not found or is empty at '{stage1_trace_json}'. "
            "Rescoring post-NMS top-10 poses without the full pre-NMS union pool is strictly prohibited."
        )
    if not stage1_top10_sdf.is_file() or stage1_top10_sdf.stat().st_size == 0:
        raise FileNotFoundError(
            f"Stage-1 native top-10 SDF ('poses_top10.sdf') is required for B1==Native parity verification "
            f"but was not found or is empty at '{stage1_top10_sdf}'."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    use_wsl = is_windows_host()

    # If out_dir is the exact same directory as stage1_top10_sdf.parent, preserve stage1_poses_top10.sdf
    if stage1_top10_sdf.parent.resolve() == out_dir.resolve() and stage1_top10_sdf.name == "poses_top10.sdf":
        preserved_stage1 = out_dir / "stage1_poses_top10.sdf"
        if not preserved_stage1.exists():
            shutil.copy2(stage1_top10_sdf, preserved_stage1)
        stage1_top10_sdf = preserved_stage1

    helper_info = prepare_executable_nms_helper(
        explicit_nms_helper=explicit_nms_helper,
        bin_root=bin_root,
        install_root=install_root,
        allow_custom=allow_custom_binaries,
        use_wsl=use_wsl,
        wsl_distro=wsl_distro,
        runner=runner,
    )
    helper_exec_path = helper_info["execution_path"]

    gnina_bin = resolve_gnina_binary(
        explicit_gnina_bin=explicit_gnina_bin,
        use_wsl=use_wsl,
        wsl_distro=wsl_distro,
        runner=runner,
    )
    gnina_env_overrides = load_gnina_env_overrides(
        gnina_env_json=explicit_gnina_env_json,
        gnina_bin=gnina_bin,
        wsl_distro=wsl_distro,
        use_wsl=use_wsl,
        runner=runner,
    )
    gnina_env = build_gnina_runtime_env(
        gnina_env_overrides=gnina_env_overrides,
        gpu_device=gpu_device,
        cpu_only=cpu_only,
    )
    gnina_probe = probe_gnina_binary(
        gnina_bin=gnina_bin,
        gnina_env=gnina_env,
        use_wsl=use_wsl,
        wsl_distro=wsl_distro,
        allow_custom=allow_custom_binaries,
        runner=runner,
    )

    def _to_target_os_path(p: Path) -> str:
        return windows_path_to_wsl(p) if use_wsl else str(p.resolve())

    jobs_spec_path = out_dir / "jobs_spec.json"
    b1_verify_path = out_dir / "b1_verify.json"
    b3_summary_path = out_dir / "b3_summary.json"

    arm_cnn_id = f"{base_arm}_CNN"
    spec_entry = {
        "job_id": str(job_id),
        "complex_id": str(complex_id),
        "seed": int(seed),
        "arm_id": arm_cnn_id,
        "query_sdf_path": _to_target_os_path(query_sdf),
        "trace_json_path": _to_target_os_path(stage1_trace_json),
        "native_top10_sdf_path": _to_target_os_path(stage1_top10_sdf),
        "out_job_dir": _to_target_os_path(out_dir),
    }
    jobs_spec_path.write_text(json.dumps([spec_entry], indent=2), encoding="utf-8")

    helper_linux_env = {
        "RAYON_NUM_THREADS": str(max(1, int(threads))),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    def _prefix_affinity(cmd_list: List[str]) -> List[str]:
        if cpu_affinity and str(cpu_affinity).strip():
            return ["taskset", "-c", str(cpu_affinity).strip(), *cmd_list]
        return cmd_list

    def _run_linux_tool(
        tool_cmd: List[str],
        tool_env: Mapping[str, str],
    ) -> Tuple[subprocess.CompletedProcess, List[str]]:
        prefixed = _prefix_affinity(tool_cmd)
        if use_wsl:
            wsl_cmd, host_env = build_wsl_env_command(
                linux_cmd=prefixed,
                linux_env=tool_env,
                wsl_distro=wsl_distro,
            )
            return runner(wsl_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8"), wsl_cmd
        full_env = os.environ.copy()
        full_env.update(tool_env)
        return runner(prefixed, env=full_env, capture_output=True, text=True, encoding="utf-8"), prefixed

    # Step 1: prepare-and-verify
    t_prep0 = time.perf_counter()
    prep_cmd_raw = [
        helper_exec_path,
        "prepare-and-verify",
        _to_target_os_path(jobs_spec_path),
        _to_target_os_path(b1_verify_path),
    ]
    prep_proc, prep_executed_cmd = _run_linux_tool(prep_cmd_raw, helper_linux_env)
    prep_wall_s = time.perf_counter() - t_prep0

    if prep_proc.returncode != 0:
        raise RuntimeError(
            f"bfhc01_rust_nms_helper prepare-and-verify failed (rc={prep_proc.returncode}): "
            f"{(prep_proc.stderr or prep_proc.stdout or '').strip()}"
        )

    if not b1_verify_path.is_file():
        raise RuntimeError(f"prepare-and-verify did not produce '{b1_verify_path}'")
    b1_verify = json.loads(b1_verify_path.read_text(encoding="utf-8"))
    if (
        b1_verify.get("b1_pose_id_mismatches", 1) != 0
        or b1_verify.get("v2000_molblock_mismatches", 1) != 0
        or b1_verify.get("b1_exact_pose_id_matches", 0) != 1
        or b1_verify.get("v2000_molblock_exact_matches", 0) != 1
    ):
        raise RuntimeError(f"B1 == Native exact parity verification failed: {b1_verify}")

    b1_b2_meta_path = out_dir / "b1_b2_meta.json"
    pool_sdf_path = out_dir / "pool_poses.sdf"
    if not b1_b2_meta_path.is_file() or not pool_sdf_path.is_file():
        raise RuntimeError(
            f"prepare-and-verify did not emit pool_poses.sdf and b1_b2_meta.json in '{out_dir}'"
        )
    b1_b2_meta = json.loads(b1_b2_meta_path.read_text(encoding="utf-8"))
    pool_size = int(b1_b2_meta["n_pool_poses"])

    # Step 2: External GNINA 1.3.3 --score_only --cpu 1 on full pre-NMS union pool
    gnina_cmd_raw = [
        gnina_bin,
        "--receptor",
        _to_target_os_path(receptor_pdb),
        "--ligand",
        _to_target_os_path(pool_sdf_path),
        "--score_only",
        "--cpu",
        "1",
    ]
    if cpu_only:
        gnina_cmd_raw.append("--no_gpu")

    t_gnina_start_utc = datetime.now(timezone.utc).isoformat()
    t_gnina0 = time.perf_counter()
    gnina_proc, gnina_executed_cmd = _run_linux_tool(gnina_cmd_raw, gnina_env)
    gnina_wall_s = time.perf_counter() - t_gnina0
    t_gnina_end_utc = datetime.now(timezone.utc).isoformat()

    gnina_stdout_path = out_dir / "gnina_raw_stdout.txt"
    gnina_stderr_path = out_dir / "gnina_raw_stderr.txt"
    gnina_stdout_path.write_text(gnina_proc.stdout or "", encoding="utf-8")
    gnina_stderr_path.write_text(gnina_proc.stderr or "", encoding="utf-8")

    if gnina_proc.returncode != 0:
        raise RuntimeError(
            f"GNINA --score_only failed on '{job_id}' (rc={gnina_proc.returncode}): "
            f"{(gnina_proc.stderr or gnina_proc.stdout or '')[-800:].strip()}"
        )

    affs, cnns, caffs, cvars = parse_gnina_score_only_stdout(gnina_proc.stdout or "", pool_size)

    scores_obj = {
        "attempt_id": f"{job_id}_att1",
        "attempt_number": 1,
        "job_id": str(job_id),
        "pdb_id": str(complex_id),
        "complex_id": str(complex_id),
        "seed": int(seed),
        "candidate_id": base_arm,
        "arm_id": arm_cnn_id,
        "n_pool_poses": pool_size,
        "vina_affinities": affs,
        "cnn_scores": cnns,
        "cnn_affinities": caffs,
        "cnn_variances": cvars,
        "gnina_wall_sec": round(gnina_wall_s, 6),
    }
    gnina_scores_path = out_dir / "gnina_scores.json"
    gnina_scores_path.write_text(json.dumps(scores_obj, indent=2), encoding="utf-8")

    gnina_telem = {
        "phase": "STAGE2_GNINA_CNN_SCORE_ONLY",
        "arm_id": arm_cnn_id,
        "base_arm_id": base_arm,
        "job_id": str(job_id),
        "complex_id": str(complex_id),
        "seed": int(seed),
        "pool_size": pool_size,
        "exit_code": int(gnina_proc.returncode),
        "valid_run": True,
        "wall_seconds": round(gnina_wall_s, 6),
        "top_cnn_score_in_pool": max(cnns) if cnns else None,
        "started_at_utc": t_gnina_start_utc,
        "completed_at_utc": t_gnina_end_utc,
        "gnina_command": gnina_executed_cmd,
        "gnina_probe": gnina_probe,
    }
    (out_dir / "gnina_telemetry.json").write_text(json.dumps(gnina_telem, indent=2), encoding="utf-8")

    # Step 3: select-b3 (-CNNscore + 0.25 A dedup + 1.50 A symmetry NMS, <=10 poses, zero coordinate edits)
    t_sel0 = time.perf_counter()
    sel_cmd_raw = [
        helper_exec_path,
        "select-b3",
        _to_target_os_path(jobs_spec_path),
        _to_target_os_path(b3_summary_path),
    ]
    sel_proc, sel_executed_cmd = _run_linux_tool(sel_cmd_raw, helper_linux_env)
    sel_wall_s = time.perf_counter() - t_sel0

    if sel_proc.returncode != 0:
        raise RuntimeError(
            f"bfhc01_rust_nms_helper select-b3 failed (rc={sel_proc.returncode}): "
            f"{(sel_proc.stderr or sel_proc.stdout or '').strip()}"
        )

    b3_summary = json.loads(b3_summary_path.read_text(encoding="utf-8"))
    b3_meta_path = out_dir / "b3_meta.json"
    b3_sdf_path = out_dir / "b3_poses_top10.sdf"
    if not b3_meta_path.is_file() or not b3_sdf_path.is_file():
        raise RuntimeError(f"select-b3 did not produce b3_poses_top10.sdf and b3_meta.json in '{out_dir}'")

    b3_meta = json.loads(b3_meta_path.read_text(encoding="utf-8"))

    target_out_sdf = final_out_sdf if final_out_sdf is not None else (out_dir / "poses_top10.sdf")
    if target_out_sdf.resolve() != b3_sdf_path.resolve():
        target_out_sdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(b3_sdf_path, target_out_sdf)

    return {
        "arm_id": arm_cnn_id,
        "base_arm": base_arm,
        "execution_bridge": "windows_wsl2_bridge" if use_wsl else "linux_native",
        "wsl_distro": wsl_distro if use_wsl else None,
        "nms_helper": helper_info,
        "gnina": gnina_probe,
        "commands": {
            "prepare_and_verify": prep_executed_cmd,
            "gnina_score_only": gnina_executed_cmd,
            "select_b3": sel_executed_cmd,
        },
        "timings_seconds": {
            "prepare_and_verify": round(prep_wall_s, 6),
            "gnina_score_only": round(gnina_wall_s, 6),
            "select_b3": round(sel_wall_s, 6),
            "stage2_total": round(prep_wall_s + gnina_wall_s + sel_wall_s, 6),
        },
        "pool_size": pool_size,
        "b1_verification": b1_verify,
        "b1_matches_native_pose_ids_exact": bool(b1_b2_meta.get("b1_matches_native_pose_ids_exact")),
        "b1_v2000_molblocks_match_native_exact": bool(b1_b2_meta.get("b1_v2000_molblocks_match_native_exact")),
        "b1_sdf_full_bytes_match_native": bool(b1_b2_meta.get("b1_sdf_full_bytes_match_native")),
        "b1_top10_pose_ids": b1_b2_meta.get("b1_top10_pose_ids", []),
        "native_top10_pose_ids": b1_b2_meta.get("native_top10_pose_ids", []),
        "b3_summary": b3_summary,
        "b3_top10_count": len(b3_meta.get("b3_top10_pose_ids", [])),
        "b3_top10_pose_ids": b3_meta.get("b3_top10_pose_ids", []),
        "b3_top10_cnnscores": b3_meta.get("b3_top10_cnnscores", []),
        "b3_top10_cnnaffinities": b3_meta.get("b3_top10_cnnaffinities", []),
        "b3_top10_vina_affinities": b3_meta.get("b3_top10_vina_affinities", []),
        "b3_top1_pose_id": b3_meta.get("b3_top1_pose_id"),
        "b3_top1_cnnscore": b3_meta.get("b3_top1_cnnscore"),
        "b3_top1_cnnaffinity": b3_meta.get("b3_top1_cnnaffinity"),
        "b3_top1_vina_affinity": b3_meta.get("b3_top1_vina_affinity"),
        "outputs": {
            "pool_poses_sdf": str(pool_sdf_path),
            "pool_poses_sdf_sha256": sha256_file(pool_sdf_path),
            "b1_poses_top10_sdf": str(out_dir / "b1_poses_top10.sdf"),
            "b1_poses_top10_sdf_sha256": sha256_file(out_dir / "b1_poses_top10.sdf"),
            "gnina_scores_json": str(gnina_scores_path),
            "gnina_scores_json_sha256": sha256_file(gnina_scores_path),
            "b3_poses_top10_sdf": str(b3_sdf_path),
            "b3_poses_top10_sdf_sha256": sha256_file(b3_sdf_path),
            "b3_meta_json": str(b3_meta_path),
            "b3_meta_json_sha256": sha256_file(b3_meta_path),
            "final_poses_top10_sdf": str(target_out_sdf),
            "final_poses_top10_sdf_sha256": sha256_file(target_out_sdf),
        },
    }
