#!/usr/bin/env bash
# KITE2 Plan 5 Görev 0: MareNostrum 5'te boltz_venv karşılığı (giriş düğümünde koşar).
# TASLAK: hesap 16.11.2026'da açılacak. Koşmadan önce probe_mn5.sh çıktısıyla aşağıdaki üç değer doğrulanmalıdır:
#   MN5ROOT (scratch yolu), TORCH/TORCH_INDEX (ACC sürücüsünün desteklediği CUDA), OFFLINE (dış ağ erişimi).
# Düzen tools/truba/setup_truba_env.sh ile aynıdır: $MN5ROOT/kite2_wsl dizüstündeki ~/kite2_wsl ile aynı ağaç,
# ~/kite2_wsl -> $MN5ROOT/kite2_wsl bağlantısı (kod bu yolu bekler, kod değişmez).
#
# Sapmalar (ADR-K2-9 gereği kayda geçer): ACC düğümleri H100'dür (başvuru bilgisi; probe doğrular). Sürücü CUDA 13'ü
# destekliyorsa dizüstüyle aynı torch 2.14.1 (cu130) ve cuEquivariance çekirdekleri kullanılabilir; desteklemiyorsa
# aynı sürümün CUDA 12 derlemesi kurulur ve koşular `use_kernels=false` ile yapılır (TRUBA'daki gibi).
# Eğitim bu ortamda, bütün dev değerlendirmeleri dizüstünde yapılır (Plan 5 kuralı).
set -euo pipefail

MN5ROOT="${MN5ROOT:?probe sonrasi ayarlayin, ornek: /gpfs/scratch/<grup>/$USER/kite2}"
ENVROOT="$MN5ROOT/kite2_wsl"
CODE="$MN5ROOT/KITE2"
OFFLINE="${OFFLINE:-0}"          # 1: dis ag yok, tekerlekler $MN5ROOT/wheels altindan kurulur
UV_VERSION=0.12.22
PYVER=3.11.17
TORCH="${TORCH:-2.14.1}"          # cu130 icin "2.14.1", CUDA 12 icin "2.14.1+cu126"
TORCH_INDEX="${TORCH_INDEX:-}"    # CUDA 12 icin: https://download.pytorch.org/whl/cu126
WEIGHTS=(
  "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1  boltz2_conf.ckpt"
  "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e  boltz2_aff.ckpt"
  "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7  mols.tar"
)

[ -f "$CODE/SYNC.json" ] || { echo "HATA: once kodu aktarin (sync_to_mn5.sh; TRUBA betiginin esi)"; exit 2; }
mkdir -p "$ENVROOT"/{uv,python,cache,work,bin}

if [ -L "$HOME/kite2_wsl" ]; then
  [ "$(readlink -f "$HOME/kite2_wsl")" = "$(readlink -f "$ENVROOT")" ] || { echo "HATA: ~/kite2_wsl baska yere bagli"; exit 2; }
elif [ -e "$HOME/kite2_wsl" ]; then
  echo "HATA: ~/kite2_wsl var ve baglanti degil"; exit 2
else
  ln -s "$ENVROOT" "$HOME/kite2_wsl"
fi

export UV_PYTHON_INSTALL_DIR="$ENVROOT/python" UV_PYTHON_BIN_DIR="$ENVROOT/python/bin" UV_CACHE_DIR="$ENVROOT/cache/uv"
export XDG_CACHE_HOME="$ENVROOT/cache/xdg" TORCH_HOME="$ENVROOT/cache/torch" TRITON_CACHE_DIR="$ENVROOT/cache/triton"
export BOLTZ_CACHE="$ENVROOT/cache/boltz" CUDA_CACHE_PATH="$ENVROOT/cache/nv"

UV="$ENVROOT/uv/uv"
if [ ! -x "$UV" ]; then
  echo "[1/5] uv $UV_VERSION"
  if [ "$OFFLINE" = "1" ]; then
    [ -x "$MN5ROOT/wheels/uv" ] || { echo "HATA: cevrimdisi kipte $MN5ROOT/wheels/uv gerekir"; exit 3; }
    cp "$MN5ROOT/wheels/uv" "$UV"; chmod +x "$UV"
  else
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ENVROOT/uv" UV_NO_MODIFY_PATH=1 sh
  fi
fi
"$UV" --version | grep -q "^uv $UV_VERSION" || { echo "HATA: uv surumu"; exit 3; }

PY="$ENVROOT/boltz_venv/bin/python"
FREEZE_LAPTOP="$CODE/env/laptop_boltz_freeze.txt"
[ -f "$FREEZE_LAPTOP" ] || { echo "HATA: $FREEZE_LAPTOP yok (aktarim betigi uretir)"; exit 2; }
CONSTRAINTS="$ENVROOT/constraints_mn5.txt"
grep -v -i -E '^(torch==|nvidia-|cuda-|cuequivariance)' "$FREEZE_LAPTOP" > "$CONSTRAINTS"

PIP_ARGS=()
[ "$OFFLINE" = "1" ] && PIP_ARGS+=(--offline --find-links "$MN5ROOT/wheels" --no-index)

if [ ! -x "$PY" ] && [ "$OFFLINE" = "1" ]; then
  # Çevrimdışı (A8, tools/mn5/build_wheelhouse.sh): Python taşınabilir kurulumu ve kilitlenmiş paket listesi önbellekten.
  echo "[2/5] cevrimdisi: Python $PYVER ve $MN5ROOT/wheels/requirements.txt"
  # build_wheelhouse.sh arşivi küçük sürümle adlandırır (cpython-3.11-...); tam sürüm (3.11.17) venv'den sonra denetlenir.
  PYMINOR="${PYVER%.*}"
  PYTAR="$MN5ROOT/wheels/cpython-$PYMINOR-linux-x86_64-gnu.tar.gz"
  [ -f "$PYTAR" ] || { echo "HATA: $PYTAR yok (build_wheelhouse.sh uretir)"; exit 3; }
  [ -d "$UV_PYTHON_INSTALL_DIR/cpython-$PYMINOR-linux-x86_64-gnu" ] || tar -xzf "$PYTAR" -C "$UV_PYTHON_INSTALL_DIR"
  "$UV" venv --offline --python "$UV_PYTHON_INSTALL_DIR/cpython-$PYMINOR-linux-x86_64-gnu/bin/python3" "$ENVROOT/boltz_venv"
  "$PY" -c "import platform,sys; v=platform.python_version(); sys.exit(0 if v=='$PYVER' else f'HATA: Python {v}, beklenen $PYVER')"
  "$UV" pip install --python "$PY" "${PIP_ARGS[@]}" -r "$MN5ROOT/wheels/requirements.txt"
elif [ ! -x "$PY" ]; then
  echo "[2/5] Python $PYVER, boltz_venv, torch $TORCH"
  "$UV" python install "$PYVER"
  "$UV" venv --python "$PYVER" "$ENVROOT/boltz_venv"
  if [ -n "$TORCH_INDEX" ]; then
    "$UV" pip install --python "$PY" "${PIP_ARGS[@]}" --index-url "$TORCH_INDEX" "torch==$TORCH"
  else
    "$UV" pip install --python "$PY" "${PIP_ARGS[@]}" "torch==$TORCH"
  fi
  "$UV" pip install --python "$PY" "${PIP_ARGS[@]}" -c "$CONSTRAINTS" -r "$CODE/env/boltz_requirements.txt" 2>/dev/null \
    || "$UV" pip install --python "$PY" "${PIP_ARGS[@]}" -c "$CONSTRAINTS" boltz==2.2.1
fi

echo "[3/5] surum denetimi"
"$PY" - <<'PYEOF'
import torch, sys
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda derlemesi", torch.version.cuda)
print("cuda gorunur", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
else:
    print("UYARI: giris dugumunde GPU yok; ACC'de kisa bir isle tekrar denetleyin")
PYEOF

echo "[4/5] agirliklar ve SHA256"
mkdir -p "$BOLTZ_CACHE"
for line in "${WEIGHTS[@]}"; do
  sha="${line%% *}"; name="${line##*  }"
  f="$BOLTZ_CACHE/$name"
  if [ ! -f "$f" ]; then
    if [ "$OFFLINE" = "1" ]; then
      [ -f "$MN5ROOT/weights/$name" ] || { echo "HATA: cevrimdisi kipte $MN5ROOT/weights/$name gerekir"; exit 4; }
      cp "$MN5ROOT/weights/$name" "$f"
    else
      echo "  indiriliyor: $name"
      "$PY" -c "from boltz.main import download_boltz2; from pathlib import Path; download_boltz2(Path('$BOLTZ_CACHE'))"
    fi
  fi
  echo "$sha  $f" | sha256sum -c - || { echo "HATA: $name SHA256 uyusmuyor"; exit 4; }
done
# Motor ligand sözlüğünü açılmış klasörden okur (src/kite2/engine/dock.py MOL_DIR); çevrim içi kipte download_boltz2 açar,
# çevrimdışı kipte burada açılır.
[ -d "$BOLTZ_CACHE/mols" ] || tar -xf "$BOLTZ_CACHE/mols.tar" -C "$BOLTZ_CACHE"
[ -d "$BOLTZ_CACHE/mols" ] || { echo "HATA: $BOLTZ_CACHE/mols acilmadi"; exit 4; }
echo "mols dosya sayisi: $(find "$BOLTZ_CACHE/mols" -type f | wc -l)"

echo "[5/5] hizli yukleme onbellegi"
PYTHONPATH="$CODE/src:$CODE/tools" "$PY" -c "
from pathlib import Path
from kite2.engine import fastload
r = fastload.build_weight_cache(Path('$BOLTZ_CACHE/boltz2_conf.ckpt'))
print('onbellek hazir:', r)
"

cat > "$ENVROOT/ORTAM.json" <<JSONEOF
{
  "kurulum_utc": "$(date -u +%FT%TZ)",
  "host": "$(hostname)",
  "mn5root": "$MN5ROOT",
  "torch": "$TORCH",
  "torch_index": "$TORCH_INDEX",
  "offline": "$OFFLINE",
  "python": "$PYVER",
  "uv": "$UV_VERSION"
}
JSONEOF
echo "BITTI. Ortam makbuzu: $ENVROOT/ORTAM.json"
echo "Sonraki adim: ACC'de kisa bir duman isi (srun -p acc --gres=gpu:1) ve Plan 5 Gorev 2 egitim dumani."
