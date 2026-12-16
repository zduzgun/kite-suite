#!/usr/bin/env bash
# KITE2 Plan 4 Görev 1: dizi benzerliği (sızıntı süzgeci) için MMseqs2, BENCH_F ile aynı sürüm (18-8cc5c).
# Kullanıcı onayı 22.10.2026 (kurulum ve indirme: mmseqs-linux-avx2.tar.gz, GitHub soedinglab/MMseqs2, 17.375.777 bayt).
# Hazır derlenmiş ikili; derleyici gerekmez. Her şey $ENVROOT/bin/mmseqs-18-8cc5c/ altında: bin/mmseqs, install.json.
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
VER="18-8cc5c"
ASSET="mmseqs-linux-avx2.tar.gz"
URL="https://github.com/soedinglab/MMseqs2/releases/download/$VER/$ASSET"
SIZE=17375777
# İlk kurulumda (22.10.2026) ölçülen değer; her yeniden kurulumda denetlenir.
SHA256="${SHA256:-bd9b0234da5949ad528d5b5f9ea4cda9c1e23dce14b46c0791d4d919a76e61ce}"
DEST="$ENVROOT/bin/mmseqs-$VER"
DL="$ENVROOT/cache/dl/mmseqs-$VER"
[ -x "$DEST/bin/mmseqs" ] && { "$DEST/bin/mmseqs" version; exit 0; }
grep -q avx2 /proc/cpuinfo || { echo "HATA: CPU AVX2 desteklemiyor"; exit 3; }
rm -rf "$DL"; mkdir -p "$DL"
curl -fsSL --proto '=https' --max-filesize 30000000 -o "$DL/$ASSET" "$URL"
got_size=$(stat -c %s "$DL/$ASSET")
[ "$got_size" = "$SIZE" ] || { echo "HATA: boyut $got_size, beklenen $SIZE"; exit 4; }
got_sha=$(sha256sum "$DL/$ASSET" | cut -d' ' -f1)
[ -z "$SHA256" ] || [ "$got_sha" = "$SHA256" ] || { echo "HATA: SHA256 $got_sha, beklenen $SHA256"; exit 5; }
# Arşivde yalnız göreli yollar beklenir; mutlak yol ya da .. varsa durulur.
if tar -tzf "$DL/$ASSET" | grep -Eq '(^/|(^|/)\.\.(/|$))'; then echo "HATA: arşivde güvensiz yol"; exit 6; fi
tar -xzf "$DL/$ASSET" -C "$DL" --no-same-owner
mkdir -p "$DEST"
cp -r "$DL/mmseqs/." "$DEST/"
"$DEST/bin/mmseqs" version
printf '{"version": "%s", "asset": "%s", "url": "%s", "size": %s, "sha256": "%s", "installed_utc": "%s"}\n' \
  "$VER" "$ASSET" "$URL" "$got_size" "$got_sha" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$DEST/install.json"
cat "$DEST/install.json"
rm -rf "$DL"
du -sh "$DEST"
