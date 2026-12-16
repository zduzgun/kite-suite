#!/usr/bin/env bash
# KITE2 Plan 4 Görev 2: TRUBA'da boltz_venv karşılığı (giriş düğümünde koşar; kullanıcı onayı 22.10.2026).
# Düzen: $TROOT/kite2_wsl dizüstündeki ~/kite2_wsl ile aynı (uv, python, boltz_venv, cache, work); kod
# `~/kite2_wsl` yolunu beklediği için ~/kite2_wsl -> $TROOT/kite2_wsl bağlantısı kurulur (kod değişmez).
# Sapma (PLAN4 Görev 2, kayıtlı): TRUBA GPU'ları Tesla V100 16 GB (sm_70), sürücü 565.57 (CUDA 12.7); CUDA 13
# derlemesi çalışmaz. Aynı PyTorch sürümünün CUDA 12.6 derlemesi (torch==2.14.1+cu126) kurulur; cuEquivariance
# çekirdekleri (CUDA 13 ve zig cc gerektirir) kurulmaz, TRUBA koşuları `use_kernels=false` ile yapılır. Diğer bütün
# paketler dizüstü boltz_venv sürümlerine sabitlenir (env/laptop_boltz_freeze.txt; CUDA'ya özgü satırlar hariç).
# Ağırlıklar Boltz'un kendi indiricisiyle alınır ve BENCH_F SHA256'larıyla doğrulanır; hızlı yükleme önbelleği
# `fastload.build_weight_cache` ile kurulur.
set -euo pipefail
TROOT="${TROOT:-/arf/scratch/$USER/Studies/kite2}"
ENVROOT="$TROOT/kite2_wsl"
CODE="$TROOT/KITE2"
UV_VERSION=0.12.22
PYVER=3.11.17
TORCH=2.14.1+cu126
TORCH_INDEX=https://download.pytorch.org/whl/cu126
WEIGHTS=(
  "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1  boltz2_conf.ckpt"
  "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e  boltz2_aff.ckpt"
  "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7  mols.tar"
)
[ -f "$CODE/SYNC.json" ] || { echo "HATA: önce sync_to_truba.sh"; exit 2; }
mkdir -p "$ENVROOT"/{uv,python,cache,work,bin}
if [ -L "$HOME/kite2_wsl" ]; then
  [ "$(readlink -f "$HOME/kite2_wsl")" = "$(readlink -f "$ENVROOT")" ] || { echo "HATA: ~/kite2_wsl başka yere bağlı"; exit 2; }
elif [ -e "$HOME/kite2_wsl" ]; then
  echo "HATA: ~/kite2_wsl var ve bağlantı değil"; exit 2
else
  ln -s "$ENVROOT" "$HOME/kite2_wsl"
fi
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python" UV_PYTHON_BIN_DIR="$ENVROOT/python/bin" UV_CACHE_DIR="$ENVROOT/cache/uv"
export XDG_CACHE_HOME="$ENVROOT/cache/xdg" TORCH_HOME="$ENVROOT/cache/torch" TRITON_CACHE_DIR="$ENVROOT/cache/triton"
export BOLTZ_CACHE="$ENVROOT/cache/boltz" CUDA_CACHE_PATH="$ENVROOT/cache/nv"

UV="$ENVROOT/uv/uv"
if [ ! -x "$UV" ]; then
  echo "[1/5] uv $UV_VERSION"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ENVROOT/uv" UV_NO_MODIFY_PATH=1 sh
fi
"$UV" --version | grep -q "^uv $UV_VERSION" || { echo "HATA: uv sürümü"; exit 3; }

PY="$ENVROOT/boltz_venv/bin/python"
FREEZE_LAPTOP="$CODE/env/laptop_boltz_freeze.txt"
CONSTRAINTS="$ENVROOT/constraints_truba.txt"
grep -v -i -E '^(torch==|nvidia-|cuda-|cuequivariance)' "$FREEZE_LAPTOP" > "$CONSTRAINTS"
if [ ! -x "$PY" ]; then
  echo "[2/5] Python $PYVER, boltz_venv, torch $TORCH"
  "$UV" python install "$PYVER"
  "$UV" venv --python "$PYVER" "$ENVROOT/boltz_venv"
  "$UV" pip install --python "$PY" --index-url "$TORCH_INDEX" "torch==$TORCH"
  "$UV" pip install --python "$PY" -c "$CONSTRAINTS" -r "$CONSTRAINTS"
fi
echo "[3/5] Sürüm denetimi"
LIST=$("$UV" pip list --python "$PY" --format freeze)
echo "$LIST" > "$ENVROOT/freeze_truba.txt"
while read -r spec; do
  echo "$LIST" | grep -qix "$spec" || { echo "HATA: $spec yok ya da farklı"; exit 3; }
done < "$CONSTRAINTS"
echo "$LIST" | grep -qix "torch==$TORCH" || { echo "HATA: torch $TORCH değil"; exit 3; }
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'arch',torch.cuda.get_arch_list())"
"$PY" -c "import torch,sys;sys.exit(0 if 'sm_70' in torch.cuda.get_arch_list() else 'HATA: sm_70 yok')"

echo "[4/5] Ağırlıklar: $BOLTZ_CACHE"
mkdir -p "$BOLTZ_CACHE"
"$PY" - "$BOLTZ_CACHE" <<'PYEOF'
import sys
from pathlib import Path
from boltz.main import download_boltz2
download_boltz2(Path(sys.argv[1]))
PYEOF
( cd "$BOLTZ_CACHE" && printf '%s\n' "${WEIGHTS[@]}" | sha256sum -c - ) || { echo "HATA: E_WEIGHTS_DIFFER"; exit 5; }

echo "[5/5] Hızlı yükleme önbelleği ve taban denetimi"
cd "$CODE"
PYTHONPATH=src:tools "$PY" -c "
from kite2.engine import fastload, base
from pathlib import Path
import json
c = fastload.CACHE_DIR
r = fastload.verify_weight_cache() if (c / 'receipt.json').is_file() else fastload.build_weight_cache(Path('$BOLTZ_CACHE') / 'boltz2_conf.ckpt')
print(json.dumps({k: v for k, v in r.items() if k != 'files'}))
print({n: f['sha256'] for n, f in r['files'].items()})
base.verify_boltz_base(); print('taban denetimi tamam')
"
echo "TAMAM: $PY"
