#!/usr/bin/env bash
# KITE2 Plan 1 GPU koşuları, sırayla: Görev 5 duman testi (dev ilk 3, default), Görev 5 profil
# (dev 10 vaka, default ve fast), Görev 7 E3 (GNINA 60 vaka). Her aşamadan önce 1 dk yük <= 2 beklenir
# (en çok 10 dk); başka bir Boltz/GNINA/değerlendirme süreci varsa durur. Hiçbir şeyi silmez.
set -uo pipefail
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
cd "$PROJECT"
ENVROOT="$HOME/kite2_wsl"
export XDG_CACHE_HOME="$ENVROOT/cache/xdg" TORCH_HOME="$ENVROOT/cache/torch" TRITON_CACHE_DIR="$ENVROOT/cache/triton" \
       BOLTZ_CACHE="$ENVROOT/cache/boltz" CUDA_CACHE_PATH="$ENVROOT/cache/nv" PYTHONPATH=src:tools
BPY="$ENVROOT/boltz_venv/bin/python"
EPY="$ENVROOT/eval_venv/bin/python"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
SMOKE="artifacts/${STAMP}_boltz_smoke"
PROFILE="artifacts/${STAMP}_boltz_profile"
E3="artifacts/${STAMP}_e3_gnina"

log() { echo "[$(date -u +%FT%TZ)] $*"; }

gate() {
  if pgrep -f 'boltz predict|gnina-1.3.3/gnina|e1e2_equivalence|boltz_profile.py|e3_gnina_timing.py' >/dev/null; then
    log "HATA: başka koşu var"; pgrep -fa 'boltz predict|gnina-1.3.3/gnina|e1e2_equivalence|boltz_profile.py|e3_gnina_timing.py'; exit 9
  fi
  for i in $(seq 1 20); do
    la=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$la" 'BEGIN{exit !(l <= 2.0)}' && { log "yük $la, başlıyor: $1"; return 0; }
    log "yük $la > 2, bekleniyor ($i/20)"; sleep 30
  done
  log "HATA: yük düşmedi, $1 başlamadı"; exit 8
}

log "betikler:"; sha256sum tools/boltz_profile.py tools/e3_gnina_timing.py tools/wsl/run_plan1_gpu.sh
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader

STAGES="${STAGES:-smoke profile e3}"
log "aşamalar: $STAGES"
if [[ " $STAGES " == *" smoke "* ]]; then
  gate "duman testi"
  "$BPY" tools/boltz_profile.py --pick first --n 3 --setting default --out "$SMOKE"; log "SMOKE_EXIT=$?"
fi
if [[ " $STAGES " == *" profile "* ]]; then
  gate "profil default"
  "$BPY" tools/boltz_profile.py --pick sample --n 10 --setting default --out "$PROFILE"; log "PROFILE_DEFAULT_EXIT=$?"
  gate "profil fast"
  "$BPY" tools/boltz_profile.py --pick sample --n 10 --setting fast --out "$PROFILE"; log "PROFILE_FAST_EXIT=$?"
fi
if [[ " $STAGES " == *" e3 "* ]]; then
  gate "E3 GNINA"
  "$EPY" tools/e3_gnina_timing.py --gnina "$ENVROOT/bin/gnina-1.3.3/gnina" --env-json "$ENVROOT/bin/gnina-1.3.3/env.json" --out "$E3"; log "E3_EXIT=$?"
fi
log "BİTTİ"
bash tools/wsl/disk_report.sh
