#!/usr/bin/env bash
# KITE2 Plan 4 Görev 1: BENCH_F hazırlık hattının ortamı ($ENVROOT/prep_venv) ve kodu ($ENVROOT/package/kite_judge_2.0.0).
# Sürümler KITE package/envs/prep.lock (eski ~/lipdock_wsl/venv dondurması) ile aynı. Kullanıcı onayı 22.10.2026
# (PyPI'den 114,8 MB: pdbfixer, OpenMM, meeko, gemmi, rdkit, scipy, numpy, pillow, packaging). pdbfixer PyPI'de
# yalnız kaynak paketi (saf Python) olarak var; ayrı ve bağımlılıksız kurulur. Kod, ../KITE deposuna yazmadan
# `git archive` ile `kite-judge-v2.0.0` etiketinden çıkarılır. Var olan ortamı yeniden kurmaz, yalnız pinleri doğrular.
set -euo pipefail

PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
KITE="${KITE:-$PROJECT/../KITE}"
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
UV="$ENVROOT/uv/uv"
PYVER=3.13.15
TAG=kite-judge-v2.0.0
TAG_COMMIT=3ab2daf
PACKAGES=(gemmi==0.7.5 meeko==0.8.0 numpy==2.3.5 OpenMM==8.6.1 rdkit==2025.9.4 scipy==1.17.0 pillow==12.3.0
          packaging==26.3 pytest==9.0.2 iniconfig==2.3.0 pluggy==1.6.0 pygments==2.21.0)
PINS=("${PACKAGES[@]}" pdbfixer==1.12.0)
CODE="$ENVROOT/package/kite_judge_2.0.0"

[ -x "$UV" ] || { echo "HATA: uv yok: $UV (önce setup_eval_env.sh)"; exit 2; }
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python" UV_PYTHON_BIN_DIR="$ENVROOT/python/bin" UV_CACHE_DIR="$ENVROOT/cache/uv"

PY="$ENVROOT/prep_venv/bin/python"
if [ -x "$PY" ]; then
  echo "[1/4] Mevcut ortam: $PY. Yeniden kurulmuyor; pinler doğrulanıyor."
else
  echo "[1/4] prep_venv (Python $PYVER)"
  "$UV" venv --python "$PYVER" "$ENVROOT/prep_venv"
  "$UV" pip install --python "$PY" --only-binary=:all: "${PACKAGES[@]}"
  "$UV" pip install --python "$PY" --no-deps pdbfixer==1.12.0
fi

echo "[2/4] Pin denetimi"
FREEZE=$("$UV" pip list --python "$PY" --format freeze)
for spec in "${PINS[@]}"; do
  echo "$FREEZE" | grep -qix "$spec" || { echo "HATA: ortamda $spec yok veya sürüm farklı"; exit 3; }
done
"$PY" -c "import platform,sys;v=platform.python_version();sys.exit(0 if v=='$PYVER' else 'Python sürümü '+v)"
"$PY" -c "import pdbfixer, openmm, meeko, gemmi, rdkit; print('import tamam')"

echo "[3/4] Kod: $TAG -> $CODE"
got=$(git -C "$KITE" rev-parse --short=7 "$TAG^{commit}")
[ "$got" = "$TAG_COMMIT" ] || { echo "HATA: $TAG commit $got, beklenen $TAG_COMMIT"; exit 4; }
# `src` (kitedock: hata sınıfı ve değerlendirme yardımcıları) kite_judge_common tarafından içe aktarılır.
mkdir -p "$CODE"
for part in package src tools/kite_judge_prep.py tools/kite_judge_common.py tools/kite_judge_data.py; do
  [ -e "$CODE/$part" ] || git -C "$KITE" archive --format=tar "$TAG" "$part" | tar -x -C "$CODE" --no-same-owner
done
( cd "$CODE" && find . -type f -print0 | sort -z | xargs -0 sha256sum ) > "$ENVROOT/package/kite_judge_2.0.0.sha256"
echo "  dosya: $(wc -l < "$ENVROOT/package/kite_judge_2.0.0.sha256")"

echo "[4/4] Ortam kaydı"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$PROJECT/artifacts/${STAMP}_prep_env"
mkdir -p "$OUT"
echo "$FREEZE" > "$OUT/freeze.txt"
cp "$ENVROOT/package/kite_judge_2.0.0.sha256" "$OUT/code_sha256.txt"
printf '{"python": "%s", "tag": "%s", "tag_commit": "%s", "code": "%s", "envroot": "%s", "uv": "%s"}\n' \
  "$("$PY" -c 'import sys;print(sys.version.split()[0])')" "$TAG" "$(git -C "$KITE" rev-parse "$TAG^{commit}")" \
  "$CODE" "$ENVROOT" "$("$UV" --version)" > "$OUT/environment.json"
cat "$OUT/environment.json"
echo "TAMAM. Kayıt: $OUT"
