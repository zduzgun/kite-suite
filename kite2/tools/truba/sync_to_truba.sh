#!/usr/bin/env bash
# KITE2 Plan 4 Görev 2: kodu ve seçili vaka girdilerini TRUBA'ya aktarır (WSL'den; ADR-K2-4 onaylı ortam).
# Aktarılan: git HEAD'deki izlenen dosyalar (git archive; yerel değişiklik varsa durur), third_party/boltz-2.2.1
# (taban denetimi için SOURCE.json), --ids dosyasındaki vakaların data/bench_f/inputs klasörleri, dizüstü
# boltz_venv paket listesi. Hedef: $TROOT/KITE2 (her aktarımda yeni klasör değil; SYNC.json commit'i kaydeder).
#   bash tools/truba/sync_to_truba.sh IDS_FILE
set -euo pipefail
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
HOST="${HOST:-truba}"
TROOT="${TROOT:-/arf/scratch/zduzgun/Studies/kite2}"
IDS="${1:?IDS_FILE}"
cd "$PROJECT"
[ -z "$(git status --porcelain -- src tools configs splits tests)" ] || { echo "HATA: commit edilmemiş değişiklik var"; exit 2; }
HEAD=$(git rev-parse HEAD)
STAGE=$(mktemp -d "$HOME/kite2_wsl/work/truba_sync.XXXX")
git archive --format=tar HEAD src tools configs splits tests AGENTS.md README.md | tar -x -C "$STAGE"
mkdir -p "$STAGE/third_party" "$STAGE/data/bench_f/inputs" "$STAGE/env"
cp -a third_party/boltz-2.2.1 "$STAGE/third_party/"
n=0
for i in $(cat "$IDS"); do
  [ -d "data/bench_f/inputs/$i" ] && { cp -a "data/bench_f/inputs/$i" "$STAGE/data/bench_f/inputs/"; n=$((n + 1)); }
done
"$HOME/kite2_wsl/uv/uv" pip list --python "$HOME/kite2_wsl/boltz_venv/bin/python" --format freeze > "$STAGE/env/laptop_boltz_freeze.txt" 2>/dev/null
printf '{"git_head": "%s", "ids_file": "%s", "n_cases": %s, "utc": "%s"}\n' "$HEAD" "$IDS" "$n" \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STAGE/SYNC.json"
( cd "$STAGE" && find . -type f ! -name SYNC.sha256 -print0 | sort -z | xargs -0 sha256sum ) > "$STAGE.sha256"
mv "$STAGE.sha256" "$STAGE/SYNC.sha256"
ssh -n -o BatchMode=yes "$HOST" "mkdir -p $TROOT/KITE2"  # -n: betik stdin'den okunuyorsa yutmasın
tar -C "$STAGE" -czf - . | ssh -o BatchMode=yes "$HOST" "tar -xzf - -C $TROOT/KITE2 && cd $TROOT/KITE2 && sha256sum -c --quiet SYNC.sha256 && echo AKTARIM_TAMAM"
cat "$STAGE/SYNC.json"
rm -rf "$STAGE"
