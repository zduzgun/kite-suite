#!/usr/bin/env bash
# KITE2 Plan 5 A8: kodu, ince ayar verisini ve hazırlanmış eğitim vakalarını MareNostrum 5'e aktarır (WSL'den; ADR-K2-9
# onaylı ortam). tools/truba/sync_to_truba.sh ve sync_train_cases.sh'den türetildi. Hesap 16.11.2026'da açılır; HOST ve
# MN5ROOT probe_mn5.sh sonrası belirlenir (README "Yoklama sonrası kararlar").
#
#   bash tools/mn5/sync_to_mn5.sh code            kod ağacı (git HEAD), ft verisi, SYNC.json, env/laptop_boltz_freeze.txt
#   bash tools/mn5/sync_to_mn5.sh cases N         eğitim ve doğrulama vakaları N parça arşiv (dosya sayısı kotası)
#   STAGE_ONLY=1 bash tools/mn5/sync_to_mn5.sh …  yalnız yerelde hazırla ve SHA256 ile denetle; aktarma (hesapsız sınama)
#   IDS=liste OUTROOT=klasör                       cases için başka kimlik listesi ve parça klasörünün kökü (sınama)
#
# Aktarılan veri yalnız projeye tahsisli MN5 hesabına gider (ADR-K2-9). Model ağırlığı bu betikle aktarılmaz.
# code: $MN5ROOT/KITE2 (her aktarımda üzerine; SYNC.json commit'i kaydeder). cases: $MN5ROOT/data/<ad>/mn5_shards_<N>_<özet>/shard_<i>.tar.gz;
# i. parça = sıralı kimlik listesinin [i::N] dilimi (pool_run.shard kuralı); iş düğümünde yerel diske açılır.
set -euo pipefail
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
HOST="${HOST:-mn5}"
STAGE_ONLY="${STAGE_ONLY:-0}"
MODE="${1:?code ya da cases}"
FT_DATA="artifacts/20261028T122236Z_ft_data"
FT_LISTS="artifacts/20261028T175549Z_ft_frame_scan"
CASES="${CASES:-$HOME/kite2_wsl/work/20261022T134919Z_train_prep}"
[ "$STAGE_ONLY" = "1" ] || MN5ROOT="${MN5ROOT:?probe sonrasi ayarlayin}"
cd "$PROJECT"

send() {  # $1 yerel klasör, $2 uzak klasör: tar akışı, uzakta SHA256 denetimi
  if [ "$STAGE_ONLY" = "1" ]; then
    ( cd "$1" && sha256sum -c --quiet "$3" ) && echo "YEREL_DENETIM_TAMAM $1"
    return
  fi
  ssh -n -o BatchMode=yes "$HOST" "mkdir -p $2"  # -n: betik stdin'den okunuyorsa yutmasın
  tar -C "$1" -cf - . | ssh -o BatchMode=yes -o ServerAliveInterval=60 "$HOST" \
    "tar -xf - -C $2 && cd $2 && sha256sum -c --quiet $3 && echo AKTARIM_TAMAM"
}

if [ "$MODE" = "code" ]; then
  [ -z "$(git status --porcelain -- src tools configs splits tests)" ] || { echo "HATA: commit edilmemiş değişiklik var"; exit 2; }
  HEAD=$(git rev-parse HEAD)
  STAGE=$(mktemp -d "$HOME/kite2_wsl/work/mn5_sync.XXXX")
  git archive --format=tar HEAD src tools configs splits tests AGENTS.md README.md | tar -x -C "$STAGE"
  mkdir -p "$STAGE/third_party" "$STAGE/env" "$STAGE/$FT_DATA" "$STAGE/$FT_LISTS"
  cp -a third_party/boltz-2.2.1 "$STAGE/third_party/"
  cp -a "$FT_DATA/targets.npz" "$FT_DATA/targets_report.json" "$STAGE/$FT_DATA/"
  cp -a "$FT_LISTS/train_ids_ok2.txt" "$FT_LISTS/val_ids_ok2.txt" "$FT_LISTS/frame_scan_report.json" "$STAGE/$FT_LISTS/"
  "$HOME/kite2_wsl/uv/uv" pip list --python "$HOME/kite2_wsl/boltz_venv/bin/python" --format freeze \
    > "$STAGE/env/laptop_boltz_freeze.txt" 2>/dev/null
  [ -s "$STAGE/env/laptop_boltz_freeze.txt" ] || { echo "HATA: paket dökümü boş"; exit 3; }
  printf '{"git_head": "%s", "mode": "code", "targets_sha256": "%s", "utc": "%s"}\n' "$HEAD" \
    "$(sha256sum "$FT_DATA/targets.npz" | cut -d' ' -f1)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$STAGE/SYNC.json"
  ( cd "$STAGE" && find . -type f ! -name SYNC.sha256 -print0 | sort -z | xargs -0 sha256sum ) > "$STAGE.sha256"
  mv "$STAGE.sha256" "$STAGE/SYNC.sha256"
  send "$STAGE" "${MN5ROOT:-}/KITE2" SYNC.sha256
  echo "dosya $(find "$STAGE" -type f | wc -l), boyut $(du -sh "$STAGE" | cut -f1)"
  cat "$STAGE/SYNC.json"
  rm -rf "$STAGE"
elif [ "$MODE" = "cases" ]; then
  N="${2:?N_SHARDS}"
  IDS="${IDS:-}"  # boşsa train_ids_ok2 + val_ids_ok2
  NAME=$(basename "$CASES")
  TMPIDS=$(mktemp -p "$HOME/kite2_wsl/work" mn5_ids.XXXX)
  if [ -z "$IDS" ]; then
    sort -u "$FT_LISTS/train_ids_ok2.txt" "$FT_LISTS/val_ids_ok2.txt" > "$TMPIDS"
  else
    sort -u "$IDS" > "$TMPIDS"
  fi
  # Parça klasörü kimlik listesinin özetiyle adlanır: başka listeyle üretilmiş parça yanlışlıkla yeniden kullanılmaz.
  OUT="${OUTROOT:-$CASES}/mn5_shards_${N}_$(sha256sum "$TMPIDS" | cut -c1-12)"
  mkdir -p "$OUT"
  mv "$TMPIDS" "$OUT/ids.txt"
  for k in $(seq 0 $((N - 1))); do
    awk -v k="$k" -v n="$N" '(NR - 1) % n == k' "$OUT/ids.txt" > "$OUT/shard_$k.txt"
    [ -f "$OUT/shard_$k.tar.gz" ] || tar -C "$CASES" -czf "$OUT/shard_$k.tar.gz" $(sed 's#^#cases/#' "$OUT/shard_$k.txt")
  done
  ( cd "$OUT" && sha256sum ids.txt shard_* > SHA256SUMS )
  echo "kimlik $(wc -l < "$OUT/ids.txt"), parça $N, boyut $(du -sh "$OUT" | cut -f1)"
  send "$OUT" "${MN5ROOT:-}/data/$NAME/$(basename "$OUT")" SHA256SUMS
else
  echo "HATA: bilinmeyen kip $MODE (code ya da cases)"; exit 2
fi
