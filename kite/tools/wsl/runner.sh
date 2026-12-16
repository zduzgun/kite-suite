#!/usr/bin/env bash
# KITE WSL iş kuyruğu çalıştırıcısı (kullanıcı onayı 05.10.2026).
#
# Claude (Cowork) iş betiklerini artifacts/<UTC>_runner/queue/ altına yazar; bu döngü onları WSL'de, kullanıcının
# hesabıyla ve proje kökünden sırayla çalıştırır. Yalnız ilk satırı tam olarak "# KITE-JOB" olan .sh dosyaları
# çalışır; diğerleri .rejected olarak ayrılır. Çıktı done/<ad>.log, çıkış kodu done/<ad>.rc (log tamamlandıktan sonra).
# Başlatma: bash tools/wsl/runner.sh      Durdurma: Ctrl-C ya da artifacts/<UTC>_runner/STOP dosyası.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
R="$ROOT/artifacts/$(date -u +%Y%m%dT%H%M%SZ)_runner"
mkdir -p "$R/queue" "$R/done"
echo "$$" > "$R/runner.pid"
export PY="$HOME/kite_wsl/venv/bin/python" PYTHONPATH=src:tools
echo "KITE runner çalışıyor: $R"
echo "Durdurmak için Ctrl-C (ya da $R/STOP dosyası). Bu pencereyi açık bırak."
trap 'echo "runner durdu"; rm -f "$R/alive"; exit 0' INT TERM
while [ ! -e "$R/STOP" ]; do
  date -u +%Y-%m-%dT%H:%M:%SZ > "$R/alive"
  job=$(ls "$R/queue"/*.sh 2>/dev/null | sort | head -1)
  if [ -n "$job" ]; then
    name=$(basename "$job" .sh)
    if [ "$(head -1 "$job")" = "# KITE-JOB" ]; then
      mv "$job" "$R/done/$name.sh"
      echo "$name" > "$R/current"
      echo "$(date -u +%FT%TZ) başladı: $name" | tee -a "$R/runner.log"
      ( cd "$ROOT" && bash "$R/done/$name.sh" ) > "$R/done/$name.log" 2>&1
      rc=$?
      echo "$rc" > "$R/done/$name.rc"
      rm -f "$R/current"
      echo "$(date -u +%FT%TZ) bitti: $name (çıkış $rc)" | tee -a "$R/runner.log"
    else
      mv "$job" "$R/done/$name.rejected"
      echo "$(date -u +%FT%TZ) reddedildi: $name (işaret satırı yok)" | tee -a "$R/runner.log"
    fi
  fi
  sleep 3
done
rm -f "$R/alive"
echo "runner durdu (STOP)"
