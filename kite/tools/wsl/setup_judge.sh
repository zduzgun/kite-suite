#!/usr/bin/env bash
# Plan 5 (havuz hakemi) kurulumu (kullanıcı onayı 07.10.2026): lightgbm (kite_wsl venv) ve MMseqs2 statik ikilisi.
# Sürümler 07.10.2026 kuru koşusundan (uv --dry-run, mevcut paketler kısıt); mevcut hiçbir paket değişmez.
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite_wsl}"
PY="$ENVROOT/venv/bin/python"
UV="${UV:-$HOME/lipdock_wsl/uv/uv}"
export UV_PYTHON_DOWNLOADS=never
PACKAGES=(lightgbm==4.7.0 narwhals==2.26.0)
MMSEQS_TAG="18-8cc5c"
MMSEQS_URL="https://github.com/soedinglab/MMseqs2/releases/download/${MMSEQS_TAG}/mmseqs-linux-avx2.tar.gz"
MMSEQS_SHA="bd9b0234da5949ad528d5b5f9ea4cda9c1e23dce14b46c0791d4d919a76e61ce"
BEFORE=$(mktemp)
"$UV" pip freeze --python "$PY" > "$BEFORE"
"$UV" pip install --python "$PY" --only-binary=:all: -c "$BEFORE" "${PACKAGES[@]}"
"$UV" pip freeze --python "$PY" | grep -F -x -f "$BEFORE" | diff - "$BEFORE" && echo "önceki paketler değişmedi"
"$PY" -c "import lightgbm; print('lightgbm', lightgbm.__version__)"
mkdir -p "$ENVROOT/downloads" "$ENVROOT/bin"
TGZ="$ENVROOT/downloads/mmseqs-linux-avx2-${MMSEQS_TAG}.tar.gz"
[ -f "$TGZ" ] || curl -sSL -m 600 -o "$TGZ" "$MMSEQS_URL"
echo "${MMSEQS_SHA}  ${TGZ}" | sha256sum -c -
grep -q avx2 /proc/cpuinfo || { echo "CPU avx2 desteklemiyor"; exit 3; }
TMP=$(mktemp -d); tar -xzf "$TGZ" -C "$TMP"
cp "$TMP/mmseqs/bin/mmseqs" "$ENVROOT/bin/mmseqs"; chmod +x "$ENVROOT/bin/mmseqs"; rm -rf "$TMP"
"$ENVROOT/bin/mmseqs" version
sha256sum "$ENVROOT/bin/mmseqs"
