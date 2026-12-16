"""
Portable path resolution, SHA-256 artifact verification, WSL2 path translation,
and DrvFs-safe atomic user-cache binary staging for KITE3.
Pure Python 3 standard library only. Zero /tmp dependence and zero laptop assumptions.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .constants import (
    FROZEN_ARTIFACTS,
    FROZEN_WEIGHTS,
    PROHIBITED_CRYSTAL_FILENAMES,
)

_DRIVE_PATH_RE = re.compile(r"^(?:\\\\\?\\)?([A-Za-z]):[\\/](.*)$")
_WSL_UNC_RE = re.compile(r"^\\\\(?:wsl\.localhost|wsl\$)\\[^\\/]+(?:[\\/](.*))?$", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_windows_host() -> bool:
    return os.name == "nt"


def get_install_root(
    explicit_install_root: Optional[str | Path] = None,
    validate_layout: bool = True,
) -> Path:
    """
    Determine the KITE3 installation root in priority order:
      1. Explicit `--install-root` CLI flag (`explicit_install_root`)
      2. `KITE3_INSTALL_ROOT` environment variable
      3. Parent directory of the `launcher/` package (`Path(__file__).resolve().parent.parent`)
    Validates that `<install_root>/presets` and `<install_root>/weights` exist when `validate_layout=True`,
    emitting an actionable error if invoked from a bare wheel install without `--install-root` or `KITE3_INSTALL_ROOT`.
    """
    env_root = os.environ.get("KITE3_INSTALL_ROOT", "").strip()
    if explicit_install_root is not None and str(explicit_install_root).strip():
        root = resolve_user_path(explicit_install_root)
    elif env_root:
        root = resolve_user_path(env_root)
    else:
        root = Path(__file__).resolve().parent.parent

    if validate_layout:
        presets_dir = root / "presets"
        weights_dir = root / "weights"
        if not presets_dir.is_dir() or not weights_dir.is_dir():
            raise FileNotFoundError(
                f"Invalid KITE3 installation root '{root}': missing required 'presets/' or 'weights/' directory. "
                "Run KITE3 directly from the extracted release archive (`./kite3`, `kite3.cmd`, or `python -m launcher.kite3_cli`), "
                "use an editable install (`pip install --no-build-isolation --no-deps -e .`), "
                "or pass `--install-root <path>` / set `KITE3_INSTALL_ROOT=<path>`."
            )
    return root


def resolve_user_path(raw_path: str | Path, base_dir: Optional[Path] = None) -> Path:
    """
    Resolve a user-supplied input/output path relative to `base_dir` (default: caller's CWD)
    into an absolute Path before spawning any engine process with a different CWD.
    """
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        anchor = Path.cwd() if base_dir is None else Path(base_dir).resolve()
        p = anchor / p
    return p.resolve()


def validate_no_crystal_reference(path: str | Path, role: str = "input") -> None:
    """
    Fail closed if a user or manifest attempts to pass crystal reference ligand coordinates
    (e.g. kristal_ligand.sdf or crystal_ligand.sdf) to search, CNN rescoring, or NMS selection.
    """
    name_lower = Path(str(path).replace("\\", "/")).name.lower()
    if name_lower in PROHIBITED_CRYSTAL_FILENAMES or "kristal_ligand" in name_lower or "crystal_ligand" in name_lower:
        raise ValueError(
            f"PROHIBITED_CRYSTAL_REFERENCE: '{path}' cannot be passed as {role}. "
            "Crystal reference SDF (kristal_ligand.sdf) is strictly excluded from runtime search, CNN rescoring, and NMS selection."
        )


def resolve_and_verify_weights_root(
    install_root: Optional[str | Path] = None,
    explicit_weights_root: Optional[str | Path] = None,
    allow_custom: bool = False,
) -> Dict[str, Any]:
    env_override = os.environ.get("KITE3_WEIGHTS_ROOT")
    if explicit_weights_root is not None:
        weights_root = resolve_user_path(explicit_weights_root)
    elif env_override:
        weights_root = resolve_user_path(env_override)
    else:
        root = get_install_root(install_root)
        weights_root = (root / "weights").resolve()

    if not weights_root.is_dir():
        raise FileNotFoundError(
            f"KITE3 weights root directory not found: '{weights_root}'. "
            "Expected '<install_root>/weights' containing 'src/calibrated_weights.json' and 'src/track2/calibrated_weights.json'."
        )

    verified_files: Dict[str, Dict[str, Any]] = {}
    for key, spec in FROZEN_WEIGHTS.items():
        relpath = spec["relpath"]
        fpath = weights_root / relpath
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Missing required KITE3 calibrated weights file '{relpath}' under '{weights_root}'."
            )
        actual_sha = sha256_file(fpath)
        actual_bytes = fpath.stat().st_size
        expected_sha = spec["sha256"]
        expected_bytes = spec["bytes"]
        if not allow_custom and actual_sha != expected_sha:
            raise RuntimeError(
                f"Frozen weights SHA-256 mismatch for '{fpath}': expected {expected_sha}, got {actual_sha} "
                "(pass --allow-custom-binaries only if intentionally testing custom weights)."
            )
        verified_files[key] = {
            "path": str(fpath),
            "relpath": relpath,
            "sha256": actual_sha,
            "bytes": actual_bytes,
            "expected_sha256": expected_sha,
            "expected_bytes": expected_bytes,
            "matches_frozen": actual_sha == expected_sha,
        }

    return {
        "weights_root": str(weights_root),
        "files": verified_files,
    }


def resolve_and_verify_binary(
    artifact_key: str,
    explicit_path: Optional[str | Path] = None,
    env_var_name: Optional[str] = None,
    bin_root: Optional[str | Path] = None,
    install_root: Optional[Path] = None,
    allow_custom: bool = False,
) -> Dict[str, Any]:
    """
    Resolve a KITE3 engine or NMS helper binary in strict priority order:
      1. Explicit CLI flag (`explicit_path`) or environment variable (`env_var_name`)
      2. Explicit `--bin-root` or `KITE3_BIN_ROOT` -> `<bin_root>/<platform_subdir>/<binary_name>`
      3. `<install_root>/bin/<platform_subdir>/<binary_name>`
      4. `<install_root>/engines/<crate_name>/target/release/<binary_name>` (or cargo default binary name)
    Then verify its SHA-256 against `FROZEN_ARTIFACTS[artifact_key]` unless `allow_custom=True`.
    """
    if artifact_key not in FROZEN_ARTIFACTS:
        raise KeyError(f"Unknown artifact_key: {artifact_key}")

    spec = FROZEN_ARTIFACTS[artifact_key]
    root = get_install_root(install_root)
    platform_subdir = spec["platform_subdir"]
    binary_name = spec["binary_name"]
    crate_name = spec["crate_name"]
    cargo_bin_name = spec["cargo_bin_name"]

    candidates: List[Tuple[str, Path]] = []

    if explicit_path is not None and str(explicit_path).strip():
        candidates.append(("cli_flag", resolve_user_path(explicit_path)))
    elif env_var_name and os.environ.get(env_var_name, "").strip():
        candidates.append((f"env:{env_var_name}", resolve_user_path(os.environ[env_var_name].strip())))

    eff_bin_root = bin_root if (bin_root is not None and str(bin_root).strip()) else os.environ.get("KITE3_BIN_ROOT", "").strip()
    if eff_bin_root:
        br = resolve_user_path(eff_bin_root)
        candidates.append(("bin_root", br / platform_subdir / binary_name))
        candidates.append(("bin_root_flat", br / binary_name))

    candidates.append(("install_bin", root / "bin" / platform_subdir / binary_name))
    candidates.append(("engine_target_named", root / "engines" / crate_name / "target" / "release" / binary_name))
    if cargo_bin_name != binary_name:
        candidates.append(("engine_target_cargo", root / "engines" / crate_name / "target" / "release" / cargo_bin_name))

    resolved_path: Optional[Path] = None
    resolved_source: Optional[str] = None

    # If an explicit CLI flag or env var was provided, fail closed if that specific path does not exist
    if candidates and candidates[0][0] in ("cli_flag", f"env:{env_var_name}"):
        src_label, top_cand = candidates[0]
        if not top_cand.is_file():
            raise FileNotFoundError(
                f"Explicitly specified binary for '{artifact_key}' ({src_label}) does not exist: '{top_cand}'"
            )
        resolved_path = top_cand
        resolved_source = src_label
    else:
        for src_label, cand in candidates:
            if cand.is_file():
                resolved_path = cand.resolve()
                resolved_source = src_label
                break

    if resolved_path is None:
        checked_str = ", ".join(f"{lbl}='{p}'" for lbl, p in candidates)
        raise FileNotFoundError(
            f"Could not locate KITE3 binary '{binary_name}' ({artifact_key}). Checked: {checked_str}"
        )

    actual_sha = sha256_file(resolved_path)
    actual_bytes = resolved_path.stat().st_size
    expected_sha = spec["sha256"]
    expected_bytes = spec["bytes"]

    if not allow_custom and actual_sha != expected_sha:
        raise RuntimeError(
            f"Frozen binary SHA-256 mismatch for '{resolved_path}' ({artifact_key}): "
            f"expected {expected_sha}, got {actual_sha}. "
            "Pass --allow-custom-binaries only when intentionally using a self-recompiled binary."
        )

    return {
        "artifact_key": artifact_key,
        "binary_name": binary_name,
        "resolved_path": str(resolved_path),
        "resolved_source": resolved_source,
        "sha256": actual_sha,
        "bytes": actual_bytes,
        "expected_sha256": expected_sha,
        "expected_bytes": expected_bytes,
        "matches_frozen": actual_sha == expected_sha,
    }


def windows_path_to_wsl(win_path: str | Path) -> str:
    """
    Translate an absolute Windows path (or WSL UNC path, or already-POSIX path)
    to its WSL2 `/mnt/<drive>/...` path without shell invocation or word-splitting.
    Preserves all whitespace, parentheses, and Unicode characters (e.g. Turkish ŞĞİÖÜÇşığöüç).
    """
    raw = str(win_path)
    if not raw or not raw.strip():
        raise ValueError("Cannot translate empty path to WSL path.")

    # Already a POSIX absolute path
    if raw.startswith("/"):
        return re.sub(r"/{2,}", "/", raw)

    # WSL UNC path: \\wsl.localhost\Ubuntu-24.04\home\... or \\wsl$\Ubuntu-24.04\...
    m_unc = _WSL_UNC_RE.match(raw)
    if m_unc:
        rest = (m_unc.group(1) or "").replace("\\", "/")
        rest = re.sub(r"/{2,}", "/", rest).lstrip("/")
        return f"/{rest}"

    # Standard Windows drive path: D:\foo\bar or \\?\D:\foo\bar
    m_drv = _DRIVE_PATH_RE.match(raw)
    if m_drv:
        drive_letter = m_drv.group(1).lower()
        rest = m_drv.group(2).replace("\\", "/")
        rest = re.sub(r"/{2,}", "/", rest).lstrip("/")
        if rest:
            return f"/mnt/{drive_letter}/{rest}"
        return f"/mnt/{drive_letter}"

    raise ValueError(
        f"Unsupported or non-absolute path for WSL translation: '{raw}'. "
        "Provide an absolute drive path (e.g. 'D:\\...') or POSIX path ('/...')."
    )


def get_user_cache_root(env: Optional[Mapping[str, str]] = None) -> Path:
    """
    Determine the user cache base directory following XDG Base Directory Specification:
    `$XDG_CACHE_HOME` if set and non-empty, else `$HOME/.cache` (never `/tmp`).
    """
    eff_env = os.environ if env is None else env
    xdg = eff_env.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        p = Path(xdg).expanduser()
        if str(p).startswith("/tmp") or str(p).startswith("\\tmp"):
            raise ValueError(f"XDG_CACHE_HOME must not point to /tmp: '{xdg}'")
        return p
    home = eff_env.get("HOME", "").strip()
    if home:
        return Path(home).expanduser() / ".cache"
    return Path.home() / ".cache"


def stage_binary_to_cache_dir(
    src_path: str | Path,
    expected_sha256: Optional[str] = None,
    allow_custom: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[Path, str]:
    """
    Pure-Python atomic staging of an ELF binary (e.g. `bfhc01_rust_nms_helper` when located on DrvFs `/mnt/...`
    without execute permissions) into `$XDG_CACHE_HOME/kite3/bin/<sha12>/<name>` or
    `$HOME/.cache/kite3/bin/<sha12>/<name>`, setting mode 0755 and verifying SHA-256 before execution.
    Never uses `/tmp`.
    """
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source binary for cache staging does not exist: '{src}'")

    if expected_sha256 is None:
        expected_sha256 = FROZEN_ARTIFACTS["nms_helper_linux_elf"]["sha256"]

    src_sha = sha256_file(src)
    if not allow_custom and src_sha != expected_sha256:
        raise RuntimeError(
            f"Source binary SHA-256 mismatch before staging '{src}': expected {expected_sha256}, got {src_sha}"
        )

    sha12 = src_sha[:12]
    cache_dir = get_user_cache_root(env=env) / "kite3" / "bin" / sha12
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / src.name

    needs_copy = True
    if dst.is_file():
        try:
            if sha256_file(dst) == src_sha and os.access(dst, os.X_OK):
                needs_copy = False
        except OSError:
            needs_copy = True

    if needs_copy:
        tmp_dst = cache_dir / f".{src.name}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp_dst)
        tmp_dst.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        os.replace(tmp_dst, dst)
        dst.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)

    verified_sha = sha256_file(dst)
    if verified_sha != src_sha or (not allow_custom and verified_sha != expected_sha256):
        raise RuntimeError(
            f"Staged binary SHA-256 verification failed at '{dst}': expected {src_sha}, got {verified_sha}"
        )

    return dst, verified_sha


def build_wsl_env_command(
    linux_cmd: List[str],
    linux_env: Optional[Mapping[str, str]] = None,
    wsl_distro: Optional[str] = None,
    base_host_env: Optional[Mapping[str, str]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """
    Construct a `wsl.exe` invocation that uses `--exec` to bypass the default Linux login shell
    and passes arguments directly via `execvp` (and POSIX `env` when environment variables are set),
    guaranteeing zero shell word-splitting and zero outer-shell `$` variable expansion on spaces,
    Turkish Unicode characters, `!`, or `$` tokens, while setting `WSLUTF8=1` in the Windows host env.
    """
    cmd: List[str] = ["wsl.exe"]
    if wsl_distro and wsl_distro.strip():
        cmd.extend(["-d", wsl_distro.strip()])
    cmd.append("--exec")
    if linux_env:
        cmd.append("env")
        for k, v in linux_env.items():
            cmd.append(f"{k}={v}")
    cmd.extend(linux_cmd)

    host_env = dict(os.environ if base_host_env is None else base_host_env)
    host_env["WSLUTF8"] = "1"
    return cmd, host_env


def stage_wsl_binary_to_cache(
    host_src_path: str | Path,
    wsl_distro: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    allow_custom: bool = False,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Tuple[str, str]:
    """
    From a Windows host, stage a Linux ELF binary (`bfhc01_rust_nms_helper`) located on a Windows drive
    into `$XDG_CACHE_HOME/kite3/bin/<sha12>/<name>` or `$HOME/.cache/kite3/bin/<sha12>/<name>` inside
    the WSL2 Linux filesystem, atomically setting `0755` permissions and verifying `sha256sum` inside WSL2.
    Uses positional arguments `$1..$5` to `sh -c` so paths with spaces and Unicode are never word-split.
    Never uses `/tmp`.
    """
    src = resolve_user_path(host_src_path)
    if not src.is_file():
        raise FileNotFoundError(f"WSL helper source binary not found on host: '{src}'")

    if expected_sha256 is None:
        expected_sha256 = FROZEN_ARTIFACTS["nms_helper_linux_elf"]["sha256"]

    host_sha = sha256_file(src)
    if not allow_custom and host_sha != expected_sha256:
        raise RuntimeError(
            f"Host SHA-256 mismatch for '{src}': expected {expected_sha256}, got {host_sha}"
        )

    wsl_src = windows_path_to_wsl(src)
    sha12 = host_sha[:12]
    bin_name = src.name
    allow_flag = "1" if allow_custom else "0"

    # POSIX sh script receiving positional args ($1=wsl_src, $2=host_sha, $3=sha12, $4=bin_name, $5=allow_flag)
    sh_script = (
        "set -eu\n"
        'SRC="$1"\n'
        'EXP_SHA="$2"\n'
        'SHA12="$3"\n'
        'BIN_NAME="$4"\n'
        'ALLOW_CUSTOM="$5"\n'
        'CACHE_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}"\n'
        'case "$CACHE_ROOT" in /tmp|/tmp/*) echo "PROHIBITED_TMP_CACHE:$CACHE_ROOT" >&2; exit 3 ;; esac\n'
        'CACHE_DIR="$CACHE_ROOT/kite3/bin/$SHA12"\n'
        'DST="$CACHE_DIR/$BIN_NAME"\n'
        'NEED_STAGE=0\n'
        'if [ ! -x "$DST" ]; then\n'
        '  NEED_STAGE=1\n'
        'else\n'
        '  CUR_SHA=$(sha256sum "$DST" | awk \'{print $1}\')\n'
        '  if [ "$CUR_SHA" != "$EXP_SHA" ]; then NEED_STAGE=1; fi\n'
        'fi\n'
        'if [ "$NEED_STAGE" = "1" ]; then\n'
        '  mkdir -p "$CACHE_DIR"\n'
        '  TMP_DST="$CACHE_DIR/.$BIN_NAME.tmp.$$"\n'
        '  cp -f "$SRC" "$TMP_DST"\n'
        '  chmod 0755 "$TMP_DST"\n'
        '  mv -f "$TMP_DST" "$DST"\n'
        'fi\n'
        'ACTUAL_SHA=$(sha256sum "$DST" | awk \'{print $1}\')\n'
        'if [ "$ALLOW_CUSTOM" != "1" ] && [ "$ACTUAL_SHA" != "$EXP_SHA" ]; then\n'
        '  echo "SHA256_MISMATCH:$ACTUAL_SHA!=$EXP_SHA" >&2\n'
        '  exit 2\n'
        'fi\n'
        'printf "%s\\n%s\\n" "$DST" "$ACTUAL_SHA"\n'
    )

    wsl_cmd, host_env = build_wsl_env_command(
        linux_cmd=["sh", "-c", sh_script, "kite3-stage", wsl_src, host_sha, sha12, bin_name, allow_flag],
        wsl_distro=wsl_distro,
    )
    proc = runner(wsl_cmd, env=host_env, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed staging '{bin_name}' into WSL2 user cache (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout or '').strip()}"
        )
    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise RuntimeError(f"Unexpected output from WSL2 cache staging helper: {proc.stdout!r}")
    staged_wsl_path, verified_sha = lines[-2], lines[-1]
    if not allow_custom and verified_sha != expected_sha256:
        raise RuntimeError(
            f"WSL2 staged binary SHA-256 mismatch: expected {expected_sha256}, got {verified_sha}"
        )
    return staged_wsl_path, verified_sha
