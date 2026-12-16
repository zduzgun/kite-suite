#!/usr/bin/env bash
# KITE2 Plan 1, Görev 7: GNINA v1.3.3 ikilisi ($ENVROOT/bin/gnina-1.3.3/gnina). Yalnız E3 süre denetimi için.
# GitHub sürüm dosyası BENCH_F'te kullanılan ikiliyle aynı SHA256'ya sahip (KITE device_audit.json).
# CUDA/cuDNN kütüphaneleri ayrıca indirilmez; boltz_venv içindeki nvidia-*-cu12 paketlerinden alınır
# (BENCH_F'teki gibi). Var olan ikiliyi yeniden indirmez.
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
URL=https://github.com/gnina/gnina/releases/download/v1.3.3/gnina.cuda12.8.static
SHA=3340c1f49cd3c7c84d8699182a1c6af13c7fa2a22448d1204640446106f72172
DEST="$ENVROOT/bin/gnina-1.3.3"
BIN="$DEST/gnina"
mkdir -p "$DEST"
if [ ! -f "$BIN" ]; then
  curl -fL --retry 3 -o "$BIN.part" "$URL"
  echo "$SHA  $BIN.part" | sha256sum -c -
  mv "$BIN.part" "$BIN"
  chmod +x "$BIN"
fi
echo "$SHA  $BIN" | sha256sum -c -
ls -la "$BIN"
