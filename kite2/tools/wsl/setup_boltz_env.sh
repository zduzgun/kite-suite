#!/usr/bin/env bash
# KITE2 Plan 1, Görev 5: Boltz-2 ortamı ($ENVROOT/boltz_venv), ağırlıklar ve kaynak anlık görüntüsü.
# boltz 2.2.1 (BENCH_F ile aynı sürüm), Python 3.11. Var olan ortamı yeniden kurmaz, pinleri doğrular.
# Ağdan yalnız halka açık PyPI paketleri, Boltz ağırlık/CCD dosyaları ve PyPI meta verisi indirilir.
set -euo pipefail

PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
PYVER="${PYVER:-3.11}"
BOLTZ=2.2.1
# BENCH_F boltz_env ile aynı (KITE artifacts/20261011T162214Z_bench_f2_boltz_memory/setup_retry_execution.json).
TORCH=2.14.1
PYTEST=9.0.2
# BENCH_F'te kullanılan ağırlıklar (KITE artifacts/20261011T162214Z_bench_f2_boltz_memory/model_weights_receipt.json).
WEIGHTS=(
  "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1  boltz2_conf.ckpt"
  "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e  boltz2_aff.ckpt"
  "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7  mols.tar"
)
UV="$ENVROOT/uv/uv"
CACHE="$ENVROOT/cache/boltz"
SNAP="$PROJECT/third_party/boltz-$BOLTZ"
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
# Bütün kurulum ve önbellekler ENVROOT içinde; ev dizinine dosya saçılmaz.
export UV_PYTHON_BIN_DIR="$ENVROOT/python/bin"
export UV_CACHE_DIR="$ENVROOT/cache/uv"
export XDG_CACHE_HOME="$ENVROOT/cache/xdg"
export TORCH_HOME="$ENVROOT/cache/torch"
export TRITON_CACHE_DIR="$ENVROOT/cache/triton"
export BOLTZ_CACHE="$ENVROOT/cache/boltz"
export CUDA_CACHE_PATH="$ENVROOT/cache/nv"

[ -x "$UV" ] || { echo "HATA: uv yok; önce tools/wsl/setup_eval_env.sh"; exit 2; }
command -v nvidia-smi >/dev/null || { echo "HATA: nvidia-smi yok (WSL GPU)"; exit 2; }
mkdir -p "$CACHE"

PY="$ENVROOT/boltz_venv/bin/python"
if [ -x "$PY" ]; then
  echo "[1/4] Mevcut ortam: $PY. Yeniden kurulmuyor; pinler doğrulanıyor."
else
  echo "[1/4] Python $PYVER ve boltz_venv; boltz==$BOLTZ torch==$TORCH"
  "$UV" python install "$PYVER"
  "$UV" venv --python "$PYVER" "$ENVROOT/boltz_venv"
  "$UV" pip install --python "$PY" "boltz==$BOLTZ" "torch==$TORCH" "pytest==$PYTEST"
fi
LIST=$("$UV" pip list --python "$PY" --format freeze)
for spec in "boltz==$BOLTZ" "torch==$TORCH" "pytest==$PYTEST"; do
  echo "$LIST" | grep -qix "$spec" || { echo "HATA: $spec yok"; exit 3; }
done

echo "[2/4] CUDA denetimi"
"$PY" - <<'PY'
import sys, torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0) if ok else None)
sys.exit(0 if ok else "HATA: torch CUDA göremiyor")
PY

echo "[3/4] Boltz-2 ağırlık ve CCD dosyaları: $CACHE"
"$PY" - "$CACHE" <<'PY'
import sys
from pathlib import Path
from boltz.main import download_boltz2
download_boltz2(Path(sys.argv[1]))
PY
echo "  ağırlıklar BENCH_F'teki SHA256 değerleriyle karşılaştırılıyor"
( cd "$CACHE" && printf '%s\n' "${WEIGHTS[@]}" | sha256sum -c - ) || {
  echo "HATA: E_WEIGHTS_DIFFER: indirilen Boltz-2 ağırlıkları BENCH_F'tekilerden farklı; durdu, kullanıcıya sorulacak"; exit 5; }

echo "[4/4] Kaynak anlık görüntüsü ve kayıt"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$PROJECT/artifacts/${STAMP}_boltz_env"
mkdir -p "$OUT"
echo "$LIST" > "$OUT/freeze.txt"
curl -fsSL "https://pypi.org/pypi/boltz/$BOLTZ/json" -o "$OUT/pypi_boltz_$BOLTZ.json"
if [ -e "$SNAP" ]; then
  echo "  anlık görüntü zaten var: $SNAP (dokunulmadı)"
else
  SITE=$("$PY" -c "import boltz, pathlib; print(pathlib.Path(boltz.__file__).parent.parent)")
  mkdir -p "$SNAP"
  cp -a "$SITE/boltz" "$SNAP/boltz"
  find "$SNAP/boltz" -name __pycache__ -type d -prune -exec rm -rf {} +
  LIC=$(find "$SITE"/boltz-"$BOLTZ".dist-info -type f -iname 'LICENSE*' | head -1)
  [ -n "$LIC" ] || { echo "HATA: dist-info içinde LICENSE yok"; exit 4; }
  cp "$LIC" "$SNAP/LICENSE"
fi
ENVROOT="$ENVROOT" OUT="$OUT" SNAP="$SNAP" CACHE="$CACHE" BOLTZ="$BOLTZ" "$PY" -B - <<'PY'
import hashlib, json, os, platform, sys
from pathlib import Path
import torch
out, snap, cache = Path(os.environ["OUT"]), Path(os.environ["SNAP"]), Path(os.environ["CACHE"])
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
pypi = json.loads((out / f"pypi_boltz_{os.environ['BOLTZ']}.json").read_text())
wheels = {u["filename"]: u["digests"]["sha256"] for u in pypi["urls"]}
lic = (snap / "LICENSE").read_text(errors="replace")
src = dict(package="boltz", version=os.environ["BOLTZ"], pypi_files=wheels,
           license_file_first_line=lic.strip().splitlines()[0], mit="MIT License" in lic,
           files={str(p.relative_to(snap)): sha(p) for p in sorted(snap.rglob("*")) if p.is_file()})
(snap / "SOURCE.json").write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n") if not (snap / "SOURCE.json").exists() else None
rec = dict(id="KITE2-P1-T5", purpose="Boltz-2 ortamı (Plan 1 Görev 5)", python=sys.version, executable=sys.executable,
           platform=platform.platform(), torch=torch.__version__, torch_cuda=torch.version.cuda,
           gpu=torch.cuda.get_device_name(0), cache={str(p.relative_to(cache)): sha(p) for p in sorted(cache.rglob("*")) if p.is_file()},
           snapshot_files=len(src["files"]), mit_license=src["mit"], freeze=(out / "freeze.txt").read_text().split())
(out / "environment.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n")
print(json.dumps({k: v for k, v in rec.items() if k not in ("freeze", "cache")}, indent=1, ensure_ascii=False))
print("cache dosyaları:", len(rec["cache"]))
PY
echo "TAMAM. Python: $PY  Kayıt: $OUT/environment.json"
