#!/usr/bin/env bash
# KITE1 makale şekilleri için çizim ortamı ($ENVROOT/fig_venv, varsayılan ~/kite2_wsl).
# Kullanıcı onayı: 25.10.2026 (matplotlib 3.9.2, sabit sürümler). eval_venv ve boltz_venv'e dokunmaz.
# numpy, pandas ve RDKit eval_venv ile aynı sürümde. Ağdan yalnız halka açık PyPI paketleri indirilir;
# proje verisi hiçbir yere gönderilmez. Var olan ortamı yeniden kurmaz, yalnız pinleri doğrular.
# Çözülen tam sürüm listesi $ENVROOT/fig_venv/kilit.txt dosyasına yazılır.
set -euo pipefail

ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
UV_VERSION=0.12.22
PYVER=3.13.15
PACKAGES=(matplotlib==3.9.2 numpy==2.3.5 pandas==2.2.3 rdkit==2025.9.4 pillow==12.3.0)

UV="$ENVROOT/uv/uv"
[ -x "$UV" ] || { echo "HATA: uv yok: $UV (önce setup_eval_env.sh)"; exit 2; }
"$UV" --version | grep -q "^uv $UV_VERSION" || { echo "HATA: uv sürümü $UV_VERSION değil"; exit 3; }
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
export UV_PYTHON_BIN_DIR="$ENVROOT/python/bin"
export UV_CACHE_DIR="$ENVROOT/cache/uv"
export MPLCONFIGDIR="$ENVROOT/cache/matplotlib"

PY="$ENVROOT/fig_venv/bin/python"
if [ -x "$PY" ]; then
  echo "[1/2] Mevcut ortam: $PY; yeniden kurulmuyor."
else
  echo "[1/2] fig_venv kuruluyor (Python $PYVER)"
  "$UV" venv --python "$PYVER" "$ENVROOT/fig_venv"
  "$UV" pip install --python "$PY" --only-binary=:all: "${PACKAGES[@]}"
  "$UV" pip freeze --python "$PY" > "$ENVROOT/fig_venv/kilit.txt"
fi

echo "[2/2] Pin denetimi"
"$PY" - <<'EOF'
import matplotlib, numpy, pandas, rdkit, PIL
v = dict(matplotlib=matplotlib.__version__, numpy=numpy.__version__, pandas=pandas.__version__,
         rdkit=rdkit.__version__, pillow=PIL.__version__)
beklenen = dict(matplotlib="3.9.2", numpy="2.3.5", pandas="2.2.3", rdkit="2025.09.4", pillow="12.3.0")
assert v == beklenen, v
print("tamam", v)
EOF
