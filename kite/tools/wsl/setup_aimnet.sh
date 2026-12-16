#!/usr/bin/env bash
# AIMNet2 (Anstine, Zubatyuk, Isayev, Chem Sci 2025) ve CPU PyTorch kurulumu (kullanıcı onayı 05.10.2026; Plan 4).
# Sürümler 05.10.2026 kuru koşusundan (uv, mevcut paketler kısıt olarak sabit); mevcut hiçbir paket değişmez.
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite_wsl}"
PY="$ENVROOT/venv/bin/python"
UV="${UV:-$HOME/lipdock_wsl/uv/uv}"
export UV_PYTHON_DOWNLOADS=never
PACKAGES=(aimnet==0.2.0 torch==2.14.1+cpu certifi==2026.7.22 charset-normalizer==3.5.2 click==8.5.0 filelock==4.0.11
  fsspec==2026.9.0 h5py==3.16.0 idna==3.20 jinja2==3.1.6 markupsafe==3.0.4 mpmath==1.3.0 networkx==3.7
  nvalchemi-toolkit-ops==0.4.1 pyyaml==6.0.3 requests==2.34.2 setuptools==84.0.0 sympy==1.14.0
  typing-extensions==4.16.0 urllib3==2.8.0 warp-lang==1.18.0)
BEFORE=$(mktemp)
"$UV" pip freeze --python "$PY" > "$BEFORE"
"$UV" pip install --python "$PY" --only-binary=:all: -c "$BEFORE" \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match "${PACKAGES[@]}"
# Önceki paketler aynı kalmalı
"$UV" pip freeze --python "$PY" | grep -F -x -f "$BEFORE" | diff - "$BEFORE" && echo "önceki paketler değişmedi"
"$PY" -c "import torch, aimnet; print('torch', torch.__version__, 'aimnet', getattr(aimnet,'__version__','?'))"
