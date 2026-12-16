#!/usr/bin/env bash
# KITE3 v1.1.0-bfhc01 — Windows x86_64 GNU Cross-Build Script (Linux / WSL2 / MinGW / Zig CC)
# Replicates the Campaign 21 cross-compilation target (--target x86_64-pc-windows-gnu)
# from the frozen crates in ../engines/ and copies kite3_c1.exe and kite3_arm_a.exe
# into ../bin/windows-x86_64/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINES_DIR="${REPO_ROOT}/engines"
OUT_BIN_DIR="${KITE3_BUILD_OUT_DIR:-${REPO_ROOT}/bin/windows-x86_64}"
TARGET_TRIPLE="x86_64-pc-windows-gnu"

echo "[KITE3 GNU Cross-Build] Repository root : ${REPO_ROOT}"
echo "[KITE3 GNU Cross-Build] Target triple   : ${TARGET_TRIPLE}"
echo "[KITE3 GNU Cross-Build] Output bin dir  : ${OUT_BIN_DIR}"
rustc --version
cargo --version

mkdir -p "${OUT_BIN_DIR}"

echo "[1/2] Cross-building C1 Windows PE (engines/c1_windows_port)..."
(
  cd "${ENGINES_DIR}/c1_windows_port"
  cargo build --release --locked --target "${TARGET_TRIPLE}"
)
cp -f "${ENGINES_DIR}/c1_windows_port/target/${TARGET_TRIPLE}/release/kite3.exe" "${OUT_BIN_DIR}/kite3_c1.exe"

echo "[2/2] Cross-building Arm A Windows PE (engines/arm_a_windows_port)..."
(
  cd "${ENGINES_DIR}/arm_a_windows_port"
  cargo build --release --locked --target "${TARGET_TRIPLE}"
)
cp -f "${ENGINES_DIR}/arm_a_windows_port/target/${TARGET_TRIPLE}/release/kite3.exe" "${OUT_BIN_DIR}/kite3_arm_a.exe"

echo "[KITE3 GNU Cross-Build] Completed Windows x86_64 PE builds:"
sha256sum "${OUT_BIN_DIR}/kite3_c1.exe" "${OUT_BIN_DIR}/kite3_arm_a.exe"
