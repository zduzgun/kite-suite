#!/usr/bin/env bash
# KITE3 v1.1.0-bfhc01 — Clean Linux x86_64 Source Build Script
# Builds kite3_c1, kite3_arm_a, and bfhc01_rust_nms_helper from frozen crates in ../engines/
# and stages compiled binaries into ../bin/linux-x86_64/ with 0755 permissions.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINES_DIR="${REPO_ROOT}/engines"
OUT_BIN_DIR="${KITE3_BUILD_OUT_DIR:-${REPO_ROOT}/bin/linux-x86_64}"

echo "[KITE3 Build] Repository root : ${REPO_ROOT}"
echo "[KITE3 Build] Output bin dir  : ${OUT_BIN_DIR}"
rustc --version
cargo --version

mkdir -p "${OUT_BIN_DIR}"

echo "[1/3] Building C1 engine (engines/c1_windows_port)..."
(
  cd "${ENGINES_DIR}/c1_windows_port"
  cargo build --release --locked
)
cp -f "${ENGINES_DIR}/c1_windows_port/target/release/kite3" "${OUT_BIN_DIR}/kite3_c1"
chmod 0755 "${OUT_BIN_DIR}/kite3_c1"

echo "[2/3] Building Arm A engine (engines/arm_a_windows_port)..."
(
  cd "${ENGINES_DIR}/arm_a_windows_port"
  cargo build --release --locked
)
cp -f "${ENGINES_DIR}/arm_a_windows_port/target/release/kite3" "${OUT_BIN_DIR}/kite3_arm_a"
chmod 0755 "${OUT_BIN_DIR}/kite3_arm_a"

echo "[3/3] Building BFHC01 Rust NMS Helper (engines/bfhc01_rust_nms_helper)..."
(
  cd "${ENGINES_DIR}/bfhc01_rust_nms_helper"
  cargo build --release --locked
)
cp -f "${ENGINES_DIR}/bfhc01_rust_nms_helper/target/release/bfhc01_rust_nms_helper" "${OUT_BIN_DIR}/bfhc01_rust_nms_helper"
chmod 0755 "${OUT_BIN_DIR}/bfhc01_rust_nms_helper"

echo "[KITE3 Build] Completed Linux x86_64 builds:"
sha256sum "${OUT_BIN_DIR}/kite3_c1" "${OUT_BIN_DIR}/kite3_arm_a" "${OUT_BIN_DIR}/bfhc01_rust_nms_helper"
