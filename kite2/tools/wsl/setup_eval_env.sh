#!/usr/bin/env bash
# KITE2 Plan 1, Görev 1: değerlendirme ortamı ($ENVROOT/eval_venv, varsayılan ~/kite2_wsl).
# BENCH_F F3 değerlendirmesiyle aynı sürümler (KITE package/envs/kite.lock ve
# artifacts/20261010T185315Z_installs_f2). Var olan ortamı yeniden kurmaz, yalnız pinleri doğrular.
# Ağdan yalnız halka açık uv, Python ve PyPI paketleri indirilir; PoseBusters ve bağımlılıkları
# KITE'de saklanan tekerleklerden SHA256 doğrulanarak kurulur. Proje verisi hiçbir yere gönderilmez.
set -euo pipefail

PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
UV_VERSION=0.12.22
PYVER=3.13.15
PB_WHL="${PB_WHL:-$PROJECT/../KITE/artifacts/20261010T185315Z_installs_f2/pb_whl}"
# Dolaylı bağımlılıklar da KITE package/envs/kite.lock sürümlerine sabit.
PACKAGES=(numpy==2.3.5 scipy==1.17.0 rdkit==2025.9.4 gemmi==0.7.5 PyYAML==6.0.3 pytest==9.0.2
          pillow==12.3.0 iniconfig==2.3.0 packaging==26.3 pluggy==1.6.0 pygments==2.21.0)
WHEELS=(
  "3e0cbca6481079d5ab7d1989a8a8f184dbba27366613c4b515658ea52fb95ea3  posebusters-0.6.5-py3-none-any.whl"
  "f3a255b2c19987fbbe62a9dfd6cff7ff2aa9ccab3fc75218fd4b7530f01efa24  pandas-2.2.3-cp313-cp313-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
  "a8b2bc7bffae282281c8140a97d3aa9c14da0b136dfe83f850eea9a5f7470427  python_dateutil-2.9.0.post0-py2.py3-none-any.whl"
  "31c7c1817eb7fae7ca4b8c7ee50c72f93aa2dd863de768e1ef4245d426aa0725  pytz-2024.2-py2.py3-none-any.whl"
  "8abb2f1d86890a2dfb989f9a77cfcfd3e47c2a354b01111771326f8aa26e0254  six-1.16.0-py2.py3-none-any.whl"
  "a48093786cdcde33cad18c2555e8532f34422074448fbc874186f0abd79565cd  tzdata-2024.2-py2.py3-none-any.whl"
)
PINS=("${PACKAGES[@]}" posebusters==0.6.5 pandas==2.2.3 python-dateutil==2.9.0.post0 pytz==2024.2 six==1.16.0 tzdata==2024.2)

[ -f "$PROJECT/docs/DESIGN.md" ] || { echo "HATA: KITE2 klasörü bulunamadı: $PROJECT"; exit 2; }
[ -d "$PB_WHL" ] || { echo "HATA: PoseBusters tekerlek klasörü yok: $PB_WHL"; exit 2; }

echo "[1/5] Dizinler: $ENVROOT/{uv,python,work,cache}"
mkdir -p "$ENVROOT/uv" "$ENVROOT/python" "$ENVROOT/work" "$ENVROOT/cache"

UV="$ENVROOT/uv/uv"
if [ ! -x "$UV" ]; then
  echo "[2/5] uv $UV_VERSION kuruluyor (astral.sh resmi betiği)"
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ENVROOT/uv" UV_NO_MODIFY_PATH=1 sh
else
  echo "[2/5] uv mevcut: $UV"
fi
"$UV" --version | grep -q "^uv $UV_VERSION" || { echo "HATA: uv sürümü $UV_VERSION değil: $("$UV" --version)"; exit 3; }
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
# Python kısayolları ~/.local/bin yerine ENVROOT içinde (ev dizinine dosya saçılmaz).
export UV_PYTHON_BIN_DIR="$ENVROOT/python/bin"
export UV_CACHE_DIR="$ENVROOT/cache/uv"

PY="$ENVROOT/eval_venv/bin/python"
if [ -x "$PY" ]; then
  echo "[3/5] Mevcut ortam bulundu: $PY. Yeniden kurulmuyor; pinler doğrulanıyor."
else
  echo "[3/5] Python $PYVER ve eval_venv"
  "$UV" python install "$PYVER"
  "$UV" venv --python "$PYVER" "$ENVROOT/eval_venv"
  "$UV" pip install --python "$PY" --only-binary=:all: "${PACKAGES[@]}"
  echo "  PoseBusters tekerlekleri SHA256 denetimi"
  ( cd "$PB_WHL" && printf '%s\n' "${WHEELS[@]}" | sha256sum -c - )
  files=()
  for w in "${WHEELS[@]}"; do files+=("$PB_WHL/${w#*  }"); done
  "$UV" pip install --python "$PY" --no-deps "${files[@]}"
fi

echo "[4/5] Pin denetimi"
# Yerel tekerlekten kurulanlar `pip freeze`'de "@ file://" biçiminde görünür; denetim `pip list` ile.
FREEZE=$("$UV" pip list --python "$PY" --format freeze)
for spec in "${PINS[@]}"; do
  echo "$FREEZE" | grep -qix "$spec" || { echo "HATA: ortamda $spec yok veya sürüm farklı. Yeni ENVROOT ile kurun."; exit 3; }
done
"$PY" -c "import platform,sys;v=platform.python_version();sys.exit(0 if v=='$PYVER' else 'Python sürümü '+v)"
echo "  pinler ve Python $PYVER tamam"

echo "[5/5] Ortam kaydı"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$PROJECT/artifacts/${STAMP}_eval_env"
mkdir -p "$OUT"
echo "$FREEZE" > "$OUT/freeze.txt"
ENVROOT="$ENVROOT" OUT="$OUT" UVV="$("$UV" --version)" "$PY" -B - <<'PYEOF'
import json, os, platform, sys
from pathlib import Path
out = Path(os.environ["OUT"])
rec = dict(id="KITE2-P1-T1", purpose="KITE2 değerlendirme ortamı (Plan 1 Görev 1)",
           python=sys.version, executable=sys.executable, platform=platform.platform(),
           machine=platform.machine(), envroot=os.environ["ENVROOT"], uv=os.environ["UVV"],
           freeze=(out / "freeze.txt").read_text().split())
(out / "environment.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in rec.items() if k != "freeze"}, indent=1, ensure_ascii=False))
PYEOF
echo "TAMAM. Python: $PY  Kayıt: $OUT/environment.json"
echo "Test: cd $PROJECT && PYTHONPATH=src:tools $PY -m pytest tests/eval -q"
