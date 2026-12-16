#!/usr/bin/env bash
# TRUBA giriş düğümü: uv ile ~/kite_wsl/venv (Python 3.13, requirements-truba.txt sabit sürümler); Vina SHA256 denetimi.
set -euo pipefail
UV_VERSION="${UV_VERSION:-0.12.22}"
export UV_INSTALL_DIR="$HOME/kite_wsl/uv"
mkdir -p "$UV_INSTALL_DIR" "$HOME/kite_wsl/bin" "$HOME/kite_wsl/judge"
if [ ! -x "$UV_INSTALL_DIR/uv" ]; then
  curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" | env UV_INSTALL_DIR="$UV_INSTALL_DIR" UV_NO_MODIFY_PATH=1 sh
fi
UV="$UV_INSTALL_DIR/uv"
"$UV" --version
[ -d "$HOME/kite_wsl/venv" ] || "$UV" venv --python 3.13 "$HOME/kite_wsl/venv"
"$UV" pip install --python "$HOME/kite_wsl/venv/bin/python" --only-binary=:all: -r "$HOME/KITE/tools/truba/requirements-truba.txt"
"$HOME/kite_wsl/venv/bin/python" -c "import numpy, scipy, rdkit, numba, lightgbm; print('ok', rdkit.__version__, numba.__version__, lightgbm.__version__)"
VINA="$HOME/lipdock_wsl/bin/vina"
echo "f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644  $VINA" | sha256sum -c -
chmod +x "$VINA"; "$VINA" --version
