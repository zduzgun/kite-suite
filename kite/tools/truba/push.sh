#!/usr/bin/env bash
# bash tools/truba/push.sh <kullanıcı@giriş> <prep_full çalışma adı> <pool_full çalışma adı>
# Tek ssh bağlantısı (ControlMaster): parola bir kez sorulur, rsync çağrıları aynı tünelden geçer.
# --files-from ile -a özyineleme yapmaz, -r açıkça verilir; hedef üst klasörler önce ssh ile açılır; __pycache__ gitmez.
set -euo pipefail
HOST="$1"; PREP="$2"; POOL="$3"
cd "$(dirname "$0")/../.."
mkdir -p ~/.ssh/cm; chmod 700 ~/.ssh ~/.ssh/cm
SSH="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/%r@%h:%p -o ControlPersist=1800"
grep -v '^#' tools/truba/rsync_push.txt | sed '/^$/d' > /tmp/kite_push_list.txt
$SSH "$HOST" "mkdir -p ~/KITE/artifacts/$POOL ~/KITE/artifacts/20261004T202817Z_k3 ~/kite_wsl/judge/$PREP/cases ~/lipdock_wsl/bin"
rsync -avr -e "$SSH" --exclude '__pycache__' --files-from=/tmp/kite_push_list.txt ./ "$HOST:~/KITE/"
rsync -av -e "$SSH" "artifacts/$POOL/" "$HOST:~/KITE/artifacts/$POOL/"
rsync -av -e "$SSH" "artifacts/20261004T202817Z_k3/protocol_freeze.json" "$HOST:~/KITE/artifacts/20261004T202817Z_k3/protocol_freeze.json"
rsync -av -e "$SSH" "$HOME/lipdock_wsl/bin/vina" "$HOST:~/lipdock_wsl/bin/vina"
rsync -av -e "$SSH" --partial --info=progress2 "$HOME/kite_wsl/judge/$PREP/cases/" "$HOST:~/kite_wsl/judge/$PREP/cases/"
$SSH -O exit "$HOST" 2>/dev/null || true
echo "push tamam"
