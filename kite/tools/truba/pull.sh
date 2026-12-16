#!/usr/bin/env bash
# bash tools/truba/pull.sh <kullanıcı@giriş> <pool_full çalışma adı> <feat_full çalışma adı>
# Yalnız eğitim ve rapor için gerekenler çekilir: pools.jsonl, features.jsonl, artifacts/<çalışma>/ özetleri ve SHA listeleri,
# slurm günlükleri. grid_cache/ (ızgara önbelleği, onlarca GB), cache/ ve runs/ (poz dosyaları) TRUBA'da kalır; SHA listeleri
# (runs_sha256.txt) analiz TRUBA'da koşturulduğu için artifacts/<pool_full>/ ile gelir.
set -euo pipefail
HOST="$1"; POOL="$2"; FEAT="$3"
cd "$(dirname "$0")/../.."
mkdir -p ~/.ssh/cm "$HOME/kite_wsl/judge/$POOL" "$HOME/kite_wsl/judge/$FEAT" "artifacts/$POOL/slurm" "artifacts/$FEAT"
SSH="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/%r@%h:%p -o ControlPersist=1800"
rsync -av -e "$SSH" "$HOST:~/kite_wsl/judge/$POOL/pools.jsonl" "$HOME/kite_wsl/judge/$POOL/pools.jsonl"
rsync -av -e "$SSH" "$HOST:~/kite_wsl/judge/$FEAT/features.jsonl" "$HOME/kite_wsl/judge/$FEAT/features.jsonl"
rsync -av -e "$SSH" "$HOST:~/KITE/artifacts/$POOL/" "artifacts/$POOL/"
rsync -av -e "$SSH" "$HOST:~/KITE/artifacts/$FEAT/" "artifacts/$FEAT/"
rsync -av -e "$SSH" --include='kite_pool_*.out' --include='kite_feat_*.out' --exclude='*' "$HOST:~/KITE/" "artifacts/$POOL/slurm/" || true
$SSH -O exit "$HOST" 2>/dev/null || true
echo "pull tamam"
