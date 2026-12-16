#!/usr/bin/env python3
"""Generate or verify a deterministic SHA256SUMS manifest for an offline benchmark directory."""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import stat
import sys
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

MANIFEST_NAME = "SHA256SUMS"
CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer
EXCLUDED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
OPTIONAL_TOP_DIRS = frozenset({"external", "boltz"})
EXCLUDED_SUFFIXES = frozenset({".pyc", ".pyo"})
OPTIONAL_CACHE = frozenset({"structures/ccd/components.cif.gz"})
LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")


class ManifestError(Exception):
    """Raised on invalid benchmark root, symlinks, unsupported files, or manifest errors."""


def _is_junction(path: Path | str) -> bool:
    fn = getattr(os.path, "isjunction", None)
    return bool(fn and fn(path))


def _validate_root(root_arg: Path) -> Path:
    try:
        st = os.lstat(root_arg)
    except OSError as exc:
        raise ManifestError(f"Cannot access root directory {root_arg}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or _is_junction(root_arg):
        raise ManifestError(f"Root directory must not be a symlink: {root_arg}")
    if not stat.S_ISDIR(st.st_mode):
        raise ManifestError(f"Root path is not a directory: {root_arg}")
    return root_arg.resolve(strict=True)


def _check_manifest_target(manifest_path: Path, *, must_exist: bool) -> os.stat_result | None:
    try:
        st = os.lstat(manifest_path)
    except FileNotFoundError:
        if must_exist:
            raise ManifestError(f"Manifest not found: {manifest_path}") from None
        return None
    except OSError as exc:
        raise ManifestError(f"Cannot inspect manifest {manifest_path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or _is_junction(manifest_path):
        raise ManifestError(f"Refusing symlink manifest: {manifest_path}")
    if not stat.S_ISREG(st.st_mode):
        raise ManifestError(f"Manifest path is not a regular file: {manifest_path}")
    return st


def _is_excluded_relpath(rel: str) -> bool:
    if rel == MANIFEST_NAME or rel in OPTIONAL_CACHE:
        return True
    parts = rel.split("/")
    if parts[0] in OPTIONAL_TOP_DIRS:
        return True
    if any(part in EXCLUDED_DIRS for part in parts[:-1]):
        return True
    return Path(parts[-1]).suffix.lower() in EXCLUDED_SUFFIXES


def _validate_relpath(rel: str) -> str | None:
    if not rel:
        return "empty path"
    if any(ch in rel for ch in ("\n", "\r", "\x00", "\\")):
        return "invalid character in path"
    if rel.startswith("/") or rel.endswith("/"):
        return "non-canonical slash in path"
    if PurePosixPath(rel).is_absolute() or PureWindowsPath(rel).is_absolute() or PureWindowsPath(rel).drive:
        return "absolute or drive-qualified path"
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return "non-canonical or traversal path segment"
    return None


def _open_regular_nofollow(path: Path) -> io.BufferedReader:
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise ManifestError(f"Cannot inspect file {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or _is_junction(path):
        raise ManifestError(f"Refusing symlink: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ManifestError(f"Not a regular file: {path}")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ManifestError(f"Cannot safely open {path}: {exc}") from exc
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ManifestError(f"Not a regular file: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with _open_regular_nofollow(path) as handle:
        while chunk := handle.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_files(root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}

    def _walk(current: Path, rel_parts: tuple[str, ...]) -> None:
        try:
            with os.scandir(current) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            raise ManifestError(f"Cannot scan directory {current}: {exc}") from exc

        for entry in entries:
            name = entry.name
            rel = "/".join((*rel_parts, name))
            try:
                is_link = entry.is_symlink() or _is_junction(entry.path)
                is_dir = False if is_link else entry.is_dir(follow_symlinks=False)
                is_file = False if (is_link or is_dir) else entry.is_file(follow_symlinks=False)
            except OSError as exc:
                raise ManifestError(f"Cannot inspect {rel}: {exc}") from exc

            if is_link:
                raise ManifestError(f"Symlink rejected: {rel}")
            if is_dir:
                if name in EXCLUDED_DIRS or (not rel_parts and name in OPTIONAL_TOP_DIRS):
                    continue
                _walk(Path(entry.path), (*rel_parts, name))
            elif is_file:
                if _is_excluded_relpath(rel):
                    continue
                err = _validate_relpath(rel)
                if err is not None:
                    raise ManifestError(f"Unsupported path {rel!r}: {err}")
                files[rel] = Path(entry.path)
            else:
                raise ManifestError(f"Unsupported non-regular file: {rel}")

    _walk(root, ())
    return dict(sorted(files.items()))


def _parse_manifest(manifest_path: Path) -> tuple[dict[str, str], list[str]]:
    expected: dict[str, str] = {}
    errors: list[str] = []
    try:
        with _open_regular_nofollow(manifest_path) as raw_handle:
            with io.TextIOWrapper(raw_handle, encoding="utf-8", newline="\n") as handle:
                for lineno, raw_line in enumerate(handle, 1):
                    line = raw_line[:-1] if raw_line.endswith("\n") else raw_line
                    if line.endswith("\r"):
                        line = line[:-1]
                    match = LINE_RE.match(line)
                    if not match:
                        errors.append(f"MALFORMED: line {lineno}")
                        continue
                    digest, rel = match.group(1).lower(), match.group(2)
                    path_err = _validate_relpath(rel)
                    if path_err is not None:
                        errors.append(f"INVALID ({path_err}): line {lineno}: {rel!r}")
                        continue
                    if _is_excluded_relpath(rel):
                        errors.append(f"EXCLUDED: line {lineno}: {rel}")
                        continue
                    if rel in expected:
                        errors.append(f"DUPLICATE: line {lineno}: {rel}")
                        continue
                    expected[rel] = digest
    except UnicodeDecodeError as exc:
        raise ManifestError(f"Manifest is not valid UTF-8 ({manifest_path}): {exc}") from exc
    return expected, errors


def _fsync_dir(directory: Path) -> None:
    if os.name != "posix":
        return
    dir_fd: int | None = None
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        if dir_fd is not None:
            os.close(dir_fd)


def _atomic_write_if_needed(
    manifest_path: Path,
    content: bytes,
    existing_st: os.stat_result | None,
) -> bool:
    if existing_st is not None and existing_st.st_size == len(content):
        with _open_regular_nofollow(manifest_path) as existing:
            if existing.read(len(content) + 1) == content:
                return False

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=manifest_path.parent,
            prefix=f".{MANIFEST_NAME}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
            tmp.flush()
            if os.name == "posix" and hasattr(os, "fchmod"):
                if existing_st is not None:
                    mode = stat.S_IMODE(existing_st.st_mode)
                else:
                    umask = os.umask(0o077)
                    os.umask(umask)
                    mode = 0o666 & ~umask
                os.fchmod(tmp.fileno(), mode)
            os.fsync(tmp.fileno())

        _check_manifest_target(manifest_path, must_exist=False)
        os.replace(tmp_path, manifest_path)
        tmp_path = None
        _fsync_dir(manifest_path.parent)
        return True
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass


def generate_manifest(root: Path) -> int:
    manifest_path = root / MANIFEST_NAME
    existing_st = _check_manifest_target(manifest_path, must_exist=False)
    files = _collect_files(root)
    lines = [f"{_sha256_file(path)}  {rel}\n" for rel, path in files.items()]
    content = "".join(lines).encode("utf-8")
    replaced = _atomic_write_if_needed(manifest_path, content, existing_st)
    status = "UPDATED" if replaced else "UNCHANGED"
    print(f"{status}: {manifest_path} ({len(files)} files)")
    return 0


def check_manifest(root: Path) -> int:
    manifest_path = root / MANIFEST_NAME
    _check_manifest_target(manifest_path, must_exist=True)
    disk_files = _collect_files(root)
    expected, errors = _parse_manifest(manifest_path)

    missing = sorted(set(expected) - set(disk_files))
    extra = sorted(set(disk_files) - set(expected))
    common = sorted(set(expected) & set(disk_files))

    for rel in missing:
        errors.append(f"MISSING: {rel}")
    for rel in extra:
        errors.append(f"EXTRA: {rel}")
    for rel in common:
        actual = _sha256_file(disk_files[rel])
        if actual != expected[rel]:
            errors.append(f"MISMATCH: {rel} (expected {expected[rel]}, got {actual})")

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"FAILED: {len(errors)} issue(s) found in {root}", file=sys.stderr)
        return 1

    print(f"OK: verified {len(common)} files in {root}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate or verify SHA256SUMS for an offline benchmark directory.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Path to the local benchmark root directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing SHA256SUMS (including missing/stale and extra files) without writing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        root = _validate_root(args.root)
        return check_manifest(root) if args.check else generate_manifest(root)
    except (ManifestError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
