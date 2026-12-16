#!/usr/bin/env bash
# KITE2 Plan 5 B3: ft_cache_array.slurm parçalarını tek gövde önbelleği klasöründe birleştirir (giriş düğümünde; GPU yok).
# Dosyalar aynı dosya sisteminde taşınır (kopya yok); parça raporları reports/part_<k>.json olarak kalır. Beklenen kimlik
# listesindeki her vaka için önbellek dosyası olup olmadığı sayılır; eksikler missing_ids.txt'ye yazılır.
#   bash tools/mn5/merge_cache_parts.sh <OUTROOT> <hedef önbellek klasörü> <ids.txt>
set -euo pipefail
SRC="${1:?parca koku}"; DST="${2:?hedef}"; IDS="${3:?kimlik listesi}"
mkdir -p "$DST/reports"
for p in "$SRC"/part_*; do
  [ -d "$p" ] || continue
  k=${p##*_}
  [ -f "$p/cache_report.json" ] && mv "$p/cache_report.json" "$DST/reports/part_$k.json"
  ( cd "$p" && find . -name '*.pt' -print0 ) | while IFS= read -r -d '' f; do
    mkdir -p "$DST/$(dirname "$f")"
    mv -n "$p/$f" "$DST/$f"
  done
done
missing=0
: > "$DST/missing_ids.txt"
while read -r pid; do
  [ -f "$DST/${pid:0:2}/$pid.pt" ] || { echo "$pid" >> "$DST/missing_ids.txt"; missing=$((missing + 1)); }
done < "$IDS"
echo "beklenen $(wc -l < "$IDS"), eksik $missing, dosya $(find "$DST" -name '*.pt' | wc -l), boyut $(du -sh "$DST" | cut -f1)"
