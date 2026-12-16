#!/usr/bin/env bash
# KITE Plan 1, Görev 1: ayrı WSL Python ortamı ($ENVROOT, varsayılan ~/kite_wsl).
# setup_lipdock_wsl.sh desenini izler: var olan ortamı yeniden kurmaz, yalnız pinleri doğrular.
# ~/lipdock_wsl altındaki uv, Python kurulumu ve bin/vina salt okunur kullanılır; oraya paket
# kurulmaz ve Python indirilmez (UV_PYTHON_DOWNLOADS=never).
# kitedock ortama kurulmaz; testler PYTHONPATH=$PROJECT/src:$PROJECT/tools ile çalışır.
set -euo pipefail

PROJECT="${PROJECT:-/opt/projects/DOCKING_ALGORITHM_PROJECT/KITE}"
ENVROOT="${ENVROOT:-$HOME/kite_wsl}"
LIPROOT="${LIPROOT:-$HOME/lipdock_wsl}"
PYVER="${PYVER:-3.13.15}"
UV="${UV:-$LIPROOT/uv/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$LIPROOT/python}"
export UV_PYTHON_DOWNLOADS=never
PACKAGES=(numpy==2.3.5 scipy==1.17.0 rdkit==2025.9.4 gemmi==0.7.5 numba==0.63.1 llvmlite==0.46.0 pytest==9.0.2)
VINA="$LIPROOT/bin/vina"
# baselines/pb2_compare/protocol_freeze.json ile aynı değer
VINA_SHA=f31f774f723bba7bbe6e9d1c47577020eea9a8da16424284c043d22593570644

[ -f "$PROJECT/AGENTS.md" ] || { echo "HATA: KITE klasörü bulunamadı: $PROJECT"; exit 2; }
[ -x "$UV" ] || { echo "HATA: uv bulunamadı: $UV"; exit 2; }

echo "[1/4] Dizinler: $ENVROOT/{work,cache,cache/numba}"
mkdir -p "$ENVROOT/work" "$ENVROOT/cache/numba"

PY="$ENVROOT/venv/bin/python"
if [ -x "$PY" ]; then
  echo "[2/4] Mevcut ortam bulundu: $PY. Yeniden kurulmuyor; pinler doğrulanıyor."
else
  echo "[2/4] Python $PYVER sanal ortamı ve sabit paketler"
  "$UV" venv --python "$PYVER" "$ENVROOT/venv"
  "$UV" pip install --python "$PY" --only-binary=:all: "${PACKAGES[@]}"
fi
FREEZE=$("$UV" pip freeze --python "$PY")
for spec in "${PACKAGES[@]}"; do
  echo "$FREEZE" | grep -qix "$spec" || { echo "HATA: ortamda $spec yok veya sürüm farklı. Yeni ENVROOT ile kurun."; exit 3; }
done
"$PY" -c "import platform,sys;v=platform.python_version();sys.exit(0 if v=='$PYVER' else 'Python sürümü '+v)"
echo "  pinler ve Python $PYVER tamam"

echo "[3/4] Vina 1.2.7 (salt okunur) SHA256"
echo "$VINA_SHA  $VINA" | sha256sum -c -

echo "[4/4] Ortam kaydı"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$PROJECT/artifacts/${STAMP}_wsl_env"
mkdir -p "$OUT"
echo "$FREEZE" > "$OUT/freeze.txt"
ENVROOT="$ENVROOT" OUT="$OUT" VINA="$VINA" "$PY" -B - <<'PYEOF'
import json, os, platform, sys
from pathlib import Path
out = Path(os.environ["OUT"])
rec = dict(id="KITE-P1-T1", purpose="KITE ayrı WSL ortamı (Plan 1 Görev 1)",
           python=sys.version, executable=sys.executable, platform=platform.platform(),
           machine=platform.machine(), envroot=os.environ["ENVROOT"], vina=os.environ["VINA"],
           freeze=(out / "freeze.txt").read_text().split())
(out / "environment.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in rec.items() if k != "freeze"}, indent=1, ensure_ascii=False))
PYEOF
echo "TAMAM. Python: $PY  Kayıt: $OUT/environment.json"
echo "Test: cd $PROJECT && PYTHONPATH=src:tools $PY -m pytest tests -q"
