#!/usr/bin/env bash
# R04-W0: LIPDock icin ayri WSL ortami.
# Windows .venv/.venv-prep/AppData ortamlarina dokunmaz. Yeni dizin: $ENVROOT.
# Mevcut ortamin uzerine yazmaz: venv varsa yeniden kurmaz, yalniz pinleri dogrular;
# inmis ikilileri tekrar indirmez. Yarida kalan kurulum ayni komutla devam ettirilebilir.
set -euo pipefail

PROJECT="${PROJECT:-/opt/projects/LIPDOCK/LIPDock_Codex}"
ENVROOT="${ENVROOT:-$HOME/lipdock_wsl}"
PYVER="${PYVER:-3.13.15}"
GNINA_URL="${GNINA_URL:-https://github.com/gnina/gnina/releases/download/v1.3/gnina}"
VINA_URL="${VINA_URL:-https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.7/vina_1.2.7_linux_x86_64}"
QVINA="$PROJECT/artifacts/dependencies/qvina2/qvina2.1"
QVINA_SHA=bc1f908869181d17b48c9a9b4c2a28cce5264ccf3053e15bce32bb5baf83b43d
# Windows bilimsel ortamindaki surumlerle ayni pinler (requirements-studio-win-py313.txt, .venv-prep).
PACKAGES=(numpy==2.3.5 scipy==1.17.0 rdkit==2025.9.4 gemmi==0.7.5 meeko==0.8.0 openmm==8.6.1 pytest==9.0.2)
# pdbfixer PyPI'de yalniz kaynak paketi (saf Python); ayrica ve bagimliliksiz kurulur.
SOURCE_ONLY=(pdbfixer==1.12.0)

[ -f "$PROJECT/AGENTS.md" ] || { echo "HATA: proje bulunamadi: $PROJECT"; exit 2; }
echo "[1/6] Dizinler: $ENVROOT"
mkdir -p "$ENVROOT/bin" "$ENVROOT/uv"

PY="$ENVROOT/venv/bin/python"
UV="$ENVROOT/uv/uv"
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
if [ -x "$PY" ]; then
  echo "[2-3/6] Mevcut ortam bulundu: $PY. Yeniden kurulmuyor; pinler dogrulaniyor."
  FREEZE=$("$UV" pip freeze --python "$PY")
  for spec in "${PACKAGES[@]}" "${SOURCE_ONLY[@]}"; do
    echo "$FREEZE" | grep -qix "$spec" || { echo "HATA: ortamda $spec yok veya surum farkli. Yeni ENVROOT ile kurun."; exit 3; }
  done
  "$PY" -c "import platform,sys;v=platform.python_version();sys.exit(0 if v.startswith('$PYVER') else 'Python surumu '+v)"
  echo "  pinler tamam"
else
  echo "[2/6] uv (yalniz $ENVROOT/uv altina; PATH ve kabuk dosyalari degismez)"
  [ -x "$UV" ] || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ENVROOT/uv" UV_NO_MODIFY_PATH=1 sh
  echo "[3/6] Python $PYVER sanal ortami ve sabit paketler"
  "$UV" venv --python "$PYVER" "$ENVROOT/venv"
  "$UV" pip install --python "$PY" --only-binary=:all: "${PACKAGES[@]}"
  "$UV" pip install --python "$PY" --no-deps "${SOURCE_ONLY[@]}"
fi

echo "[4/6] Harici karsilastiricilar (yalniz yerel; LIPDock motoruna baglanmaz)"
fetch(){ # $1 hedef, $2 URL; varsa indirmez, yarim indirmeyi .part ile ayirir
  if [ -s "$1" ]; then echo "  mevcut, indirilmiyor: $1"; return; fi
  curl -fL --retry 3 -o "$1.part" "$2" && mv "$1.part" "$1"
}
fetch "$ENVROOT/bin/gnina" "$GNINA_URL"
fetch "$ENVROOT/bin/vina" "$VINA_URL"
chmod +x "$ENVROOT/bin/gnina" "$ENVROOT/bin/vina"
echo "$QVINA_SHA  $QVINA" | sha256sum -c -

echo "[5/6] Kimlik ve butunluk kontrolleri"
cd "$PROJECT"
PYTHONPATH="$PROJECT/src" "$PY" -B -c "import lipdock,sys;print('lipdock',lipdock.__version__ if hasattr(lipdock,'__version__') else '?',lipdock.__file__)"
"$PY" -B tools/check_handoff.py --baseline

echo "[6/6] Ortam kaydi"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT="$PROJECT/artifacts/dependencies/wsl_env/$STAMP"
mkdir -p "$OUT"
"$UV" pip freeze --python "$PY" > "$OUT/freeze.txt"
{ "$ENVROOT/bin/gnina" --version 2>&1 | head -5 || true; } > "$OUT/gnina_version.txt"
{ "$ENVROOT/bin/vina" --version 2>&1 | head -5 || true; } > "$OUT/vina_version.txt"
ENVROOT="$ENVROOT" OUT="$OUT" QVINA="$QVINA" "$PY" -B - <<'PYEOF'
import hashlib,json,os,platform,sys
from pathlib import Path
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=Path(os.environ['ENVROOT']);out=Path(os.environ['OUT'])
rec=dict(id='R04-W0',purpose='Separate WSL environment for PoseBusters/GNINA study; Windows environments untouched',
 python=sys.version,executable=sys.executable,platform=platform.platform(),machine=platform.machine(),
 binaries={n:dict(path=str(root/'bin'/n),sha256=sha(root/'bin'/n)) for n in ('gnina','vina')}|{'qvina2.1':dict(path=os.environ['QVINA'],sha256=sha(os.environ['QVINA']))},
 versions={n:(out/f'{n}_version.txt').read_text(errors='replace').strip() for n in ('gnina','vina')},
 freeze=(out/'freeze.txt').read_text().split())
(out/'environment.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({k:v for k,v in rec.items() if k!='freeze'},indent=1,ensure_ascii=False))
PYEOF
echo "TAMAM. Python: $PY  Kayit: $OUT/environment.json"
echo "Sonraki: $PY -B tools/run_baseline_tests.py  (114 test, WSL ortaminda)"
