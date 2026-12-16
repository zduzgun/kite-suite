#!/usr/bin/env bash
# Boltz API (boltz-2.1) toplu gönderim (ADR-K2-12). WSL'de çalışır.
#
# Kullanım: bash tools/boltz_api_submit.sh <OUT artifacts klasörü> <W iş klasörü> <BUDGET_USD> <PAR>
# Görevler: cep+kalıp 5 örnek ve kör 1 örnek, splits/dev_ids.txt, tohum 20261201.
# Bütçe sigortası: görevler sırayla planlanır; ücretsiz tahminlerin toplamı BUDGET_USD'yi aşacak görev planlanmaz.
# Sabit idempotency anahtarı: aynı görev yeniden gönderilirse yeni iş ve ücret oluşmaz. run.json'u "succeeded" olan
# görev atlanır (kaldığı yerden sürer).
set -uo pipefail
OUT=$1; W=$2; BUDGET=$3; PAR=${4:-6}
SEED=20261201
cd "$(dirname "${BASH_SOURCE[0]}")/.."  # depo kökü
export XDG_CONFIG_HOME=~/kite2_wsl/cache/xdg/config XDG_DATA_HOME=~/kite2_wsl/cache/xdg/data XDG_CACHE_HOME=~/kite2_wsl/cache/xdg/cache
export B=~/kite2_wsl/bin/boltz-api/0.43.0/boltz-api
mkdir -p "$OUT" "$W/runs" "$W/logs"
for S in 5 1; do
  ~/kite2_wsl/eval_venv/bin/python tools/boltz_api_inputs.py --ids splits/dev_ids.txt --out "$W/inputs_s$S" \
    --samples $S --seed $SEED > "$W/logs/build_s$S.log" 2>&1 || { echo BUILD_FAIL; exit 1; }
done
cp "$W/inputs_s5/inputs_meta.json" "$OUT/inputs_meta.json"
sha256sum tools/boltz_api_inputs.py tools/boltz_api_submit.sh "$B" > "$OUT/sha256_tools.txt"

PLAN="$OUT/plan.tsv"; printf "key\tvariant\tsamples\tpdb_id\test_usd\tcum_usd\n" > "$PLAN"
cum=0
for spec in "pocket_template 5" "blind 1"; do
  set -- $spec; V=$1; S=$2
  for id in $(cat splits/dev_ids.txt); do
    f="$W/inputs_s$S/$id.$V.json"; [ -f "$f" ] || continue
    est=$($B predictions:structure-and-binding estimate-cost --model boltz-2.1 --input "@json://$f" \
          --format json --transform estimated_cost_usd -r < /dev/null 2>/dev/null)
    case "$est" in ''|*[!0-9.]*) echo "EST_FAIL $id $V"; continue;; esac
    new=$(awk -v a="$cum" -v b="$est" 'BEGIN{printf "%.4f", a+b}')
    if awk -v n="$new" -v m="$BUDGET" 'BEGIN{exit !(n>m)}'; then echo "BUTCE_SINIRI $id $V cum=$cum"; break 2; fi
    cum=$new
    printf "kite2-boltz21-%s-s%s-seed%s-%s\t%s\t%s\t%s\t%s\t%s\n" "$V" "$S" "$SEED" "$id" "$V" "$S" "$id" "$est" "$cum" >> "$PLAN"
  done
done
echo "PLAN gorev=$(($(wc -l < "$PLAN")-1)) tahmin_toplam=$cum USD"

run_one() {
  key=$1; V=$2; S=$3; id=$4; W=$5
  rd="$W/runs/$key"
  if [ -f "$rd/run.json" ] && grep -q '"status": *"succeeded"' "$rd/run.json"; then echo "SKIP $key"; return 0; fi
  $B predictions:structure-and-binding run --model boltz-2.1 --idempotency-key "$key" \
    --input "@json://$W/inputs_s$S/$id.$V.json" --run-dir "$rd" --progress-format text \
    --poll-interval-seconds 15 < /dev/null > "$W/logs/$key.out" 2> "$W/logs/$key.err"
  echo "DONE rc=$? $key $(date -u +%FT%TZ)"
}
export -f run_one
tail -n +2 "$PLAN" | awk -F'\t' -v w="$W" '{print $1, $2, $3, $4, w}' | xargs -P "$PAR" -n 5 bash -c 'run_one "$@"' _ \
  | tee -a "$OUT/submit_log.txt"
echo "BITTI $(date -u +%FT%TZ)" | tee -a "$OUT/submit_log.txt"
