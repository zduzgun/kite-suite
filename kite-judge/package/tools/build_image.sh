#!/usr/bin/env bash
# kite-judge imaj derlemesi (Plan 7 Görev 3; DESIGN_D 4, DESIGN_E 4). Kullanım (KITE kökünden, WSL):
#   bash package/tools/build_image.sh <sürüm>
# Sürüm kite_judge.__version__ ile aynı olmalı (değilse çıkış 2). Bağlam ~/kite_wsl/package/build_<sürüm>,
# imaj kite-judge:<sürüm>, arşiv ~/kite_wsl/package/images/kite-judge-<sürüm>.tar; kayıt artifacts/<UTC>_kite_judge_image_<sürüm>/.
set -euo pipefail
V=${1:?sürüm gerekli}
PY=${PY:-python3}
CUR=$(PYTHONPATH=package "$PY" -c "import kite_judge; print(kite_judge.__version__)")
if [ "$V" != "$CUR" ]; then echo "sürüm $V, kite_judge.__version__ $CUR ile aynı değil" >&2; exit 2; fi
K=$PWD
D=$K/artifacts/$(date -u +%Y%m%dT%H%M%SZ)_kite_judge_image_$V; mkdir -p "$D"
B=~/kite_wsl/package/build_$V; [ ! -e "$B" ] || mv "$B" "${B}_prev_$(date +%s)"
"$PY" package/tools/build_context.py --out "$B"
cp "$B/build_manifest.json" "$D/"
(cd "$B" && docker build --progress=plain --build-arg KJ_VERSION="$V" -t "kite-judge:$V" .) > "$D/build.log" 2>&1 || { tail -30 "$D/build.log"; exit 1; }
docker image inspect "kite-judge:$V" --format '{{.Id}}' | tee "$D/image_id.txt"
mkdir -p ~/kite_wsl/package/images; T=~/kite_wsl/package/images/kite-judge-$V.tar; rm -f "$T"
docker save "kite-judge:$V" -o "$T"; sha256sum "$T" | tee "$D/image_tar.sha256"
cp package/Dockerfile package/base_image.txt "$D/"
{ git rev-parse HEAD; echo "kirli_dosya $(git status --porcelain --untracked-files=no | wc -l)"; } > "$D/git_head.txt" 2>/dev/null || true
echo "$D"
