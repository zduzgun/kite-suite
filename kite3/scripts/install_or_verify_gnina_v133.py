#!/usr/bin/env python3
"""
Opt-in external GNINA v1.3.3 (`gnina.cuda12.8.static`) verification and download helper.
Never executed automatically by KITE3 tests or builds.

Official GitHub Release Metadata:
  - Release: https://github.com/gnina/gnina/releases/tag/v1.3.3
  - Asset:   gnina.cuda12.8.static
  - URL:     https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static
  - Bytes:   2,056,131,000
  - SHA-256: 3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172

Runtime note:
  Despite the `.static` suffix, `gnina.cuda12.8.static` dynamically links against CUDA 12.8 and
  cuDNN 9 shared libraries (e.g., `libcudnn.so.9`). Provide CUDA 12 / cuDNN 9 library paths via
  `LD_LIBRARY_PATH` or `--gnina-env-json` (`env.json`) at runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict

OFFICIAL_RELEASE_TAG = "v1.3.3"
OFFICIAL_ASSET_NAME = "gnina.cuda12.8.static"
OFFICIAL_DOWNLOAD_URL = (
    "https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static"
)
EXPECTED_SHA256 = "3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172"
EXPECTED_BYTES = 2056131000


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_gnina_file(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {
            "exists": False,
            "path": str(path),
            "valid": False,
            "error": f"File not found: '{path}'",
        }
    actual_bytes = path.stat().st_size
    actual_sha = compute_sha256(path)
    valid = (actual_sha == EXPECTED_SHA256) and (actual_bytes == EXPECTED_BYTES)
    return {
        "exists": True,
        "path": str(path),
        "bytes": actual_bytes,
        "expected_bytes": EXPECTED_BYTES,
        "bytes_match": actual_bytes == EXPECTED_BYTES,
        "sha256": actual_sha,
        "expected_sha256": EXPECTED_SHA256,
        "sha256_match": actual_sha == EXPECTED_SHA256,
        "valid": valid,
        "official_asset": OFFICIAL_ASSET_NAME,
        "official_url": OFFICIAL_DOWNLOAD_URL,
    }


def download_and_verify(dest: Path) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.parent / f".{dest.name}.part.{os.getpid()}"
    h = hashlib.sha256()
    total_read = 0
    with urllib.request.urlopen(OFFICIAL_DOWNLOAD_URL) as resp, tmp_dest.open("wb") as out_f:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out_f.write(chunk)
            h.update(chunk)
            total_read += len(chunk)

    actual_sha = h.hexdigest()
    if actual_sha != EXPECTED_SHA256 or total_read != EXPECTED_BYTES:
        tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded GNINA asset failed verification: bytes={total_read} (expected {EXPECTED_BYTES}), "
            f"sha256={actual_sha} (expected {EXPECTED_SHA256})"
        )
    tmp_dest.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    os.replace(tmp_dest, dest)
    return verify_gnina_file(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify or opt-in download official GNINA v1.3.3 (gnina.cuda12.8.static) with SHA-256 verification."
    )
    parser.add_argument(
        "--path",
        required=True,
        help="Target path to existing gnina binary (for --verify-only) or destination path (for --download).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Opt-in download gnina.cuda12.8.static (~2.06 GB) from official GitHub release v1.3.3 if not already verified.",
    )
    parser.add_argument(
        "--write-env-template",
        help="Optional path to write a template env.json for LD_LIBRARY_PATH configuration.",
    )
    args = parser.parse_args(argv)

    target = Path(args.path).expanduser().resolve()
    report = verify_gnina_file(target)
    if not report["valid"] and args.download:
        report = download_and_verify(target)

    if args.write_env_template:
        env_path = Path(args.write_env_template).expanduser().resolve()
        env_path.parent.mkdir(parents=True, exist_ok=True)
        template = {
            "LD_LIBRARY_PATH": "/path/to/cuda12_and_cudnn9_libs:/usr/lib/wsl/lib",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        env_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
        report["env_template_written"] = str(env_path)

    print(json.dumps(report, indent=2))
    return 0 if report.get("valid", False) else 1


if __name__ == "__main__":
    sys.exit(main())
