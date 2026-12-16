#!/usr/bin/env bash
# KITE2: MareNostrum 5 kota sayacı. Resmi sayaç (bsc_acct, günde bir güncellenir) ile SLURM günlüğünden
# hesaplanan anlık kullanımı yan yana yazar, kalanı çekirdek-saat, GPU-saat ve yüzde olarak söyler ve
# dönemin ne kadarının geçtiğiyle karşılaştırır. Kullanıcı adı ve proje kodu betikte yazmaz; uzakta çözülür.
#
#   bash tools/mn5/kota.sh            dizüstü WSL'den (ssh mn5) ya da doğrudan MN5'te
#   bash tools/mn5/kota.sh --detay    iş iş döküm
#   HOST=mn5g bash tools/mn5/kota.sh  GPP giriş düğümü üzerinden
#   SINCE=2026-11-01 ...              anlık dökümün başlangıç tarihi (varsayılan: tahsisin başı)
#
# Slurm toplamı ayrı bir tahsis ölçüsüdür (CPUTimeRAW). Projenin resmi kalanı bsc_acct'tan
# hesaplanır. CORES_PER_GPU, ACC için çekirdek-saatin GPU-saat karşılığını gösterir.
set -uo pipefail
HOST="${HOST:-mn5}"
SINCE="${SINCE:-2026-11-16}"
BASLANGIC="${BASLANGIC:-2026-11-16}"
CORES_PER_GPU="${CORES_PER_GPU:-20}"
DETAY=0
[ "${1:-}" = "--detay" ] && DETAY=1

run() {  # MN5'te doğrudan, başka yerde ssh ile
  if command -v bsc_acct >/dev/null 2>&1; then bash -lc "$1"
  else ssh -n -o BatchMode=yes -o ConnectTimeout=30 "$HOST" "$1"; fi
}

work=$(mktemp -d) || exit 2
cleanup() {
  rm -f -- "$work/account" "$work/jobs" "$work/queue"
  rmdir -- "$work"
}
trap cleanup EXIT

# Slurm dökümü büyüdüğünde tek bir awk argümanına sığmaz.
STRIP=$'s/\033\[[0-9;]*m//g'
if ! run 'bsc_acct' | sed "$STRIP" > "$work/account" || [ ! -s "$work/account" ]; then
  echo "HATA: bsc_acct okunamadi (HOST=$HOST)." >&2
  exit 2
fi
if ! run "sacct -u \$USER -S $SINCE -X -P -n --format=JobIDRaw,JobName,State,Elapsed,CPUTimeRAW,Partition" > "$work/jobs"; then
  echo "HATA: Slurm kullanim dokumu (sacct) okunamadi." >&2
  exit 2
fi
if ! run 'squeue -r -h -u $USER -o "%i|%T|%M|%C|%P"' > "$work/queue"; then
  echo "HATA: Slurm kuyrugu (squeue) okunamadi." >&2
  exit 2
fi

BITIS=$(grep -i "Expiration Date" "$work/account" | sed 's/.*: *//' | tr -d ' \r')
ILERLEME=""
if [ -n "$BITIS" ]; then
  B=$(date -u -d "$BASLANGIC" +%s 2>/dev/null)
  S=$(date -u -d "$BITIS" +%s 2>/dev/null)
  N=$(date -u +%s)
  if [ -n "$B" ] && [ -n "$S" ] && [ "$S" -gt "$B" ]; then
    ILERLEME=$(awk -v b="$B" -v s="$S" -v n="$N" 'BEGIN { g = (n - b) / 86400; d = (s - b) / 86400; printf "%.1f|%.0f|%.0f", 100 * g / d, g, d }')
  fi
fi

awk -v since="$SINCE" -v cpg="$CORES_PER_GPU" -v detay="$DETAY" -v ilerleme="$ILERLEME" '
function tr(x,  s) { s = sprintf("%.1f", x); sub(/\./, ",", s); return s }
function bin(x,  s, n, ip, dp, g) {  # binlik ayırıcı nokta, ondalık virgül
  if (x < 0) return "-" bin(-x)
  s = sprintf("%.1f", x); n = index(s, "."); ip = substr(s, 1, n - 1); dp = substr(s, n + 1); g = ""
  while (length(ip) > 3) { g = "." substr(ip, length(ip) - 2) g; ip = substr(ip, 1, length(ip) - 3) }
  return ip g "," dp
}
FILENAME == ARGV[1] {
  if (/^Project:/) { proje = $0; sub(/^Project: */, "", proje) }
  if (/Expiration Date/) { split($0, E, ":"); gsub(/[ \r]/, "", E[2]); bitis = E[2] }
  if (/^Marenostrum5 (GPP|ACC)/) {
    split($0, F, /[ \t]+/); m = F[2]
    if (F[3] ~ /^[0-9]+([.][0-9]+)?$/ && F[3] > 0 && F[5] ~ /^[0-9]+([.][0-9]+)?$/) {
      toplam[m] = F[3] * 1000; resmi[m] = F[5] * 1000
    }
  }
  if (/^Accounting updated/) { guncel = $0; sub(/^Accounting updated on */, "", guncel) }
  next
}
FILENAME == ARGV[2] {
  if (split($0, C, "|") >= 6 && C[5] ~ /^[0-9]+$/) {
    par = C[6]; ch = C[5] / 3600
    m = (par ~ /^acc/) ? "ACC" : ((par ~ /^gp/) ? "GPP" : "DIGER")
    anlik[m] += ch; sayi[m]++
    if (detay) satir[++ns] = sprintf("  %-12s %-16s %-10s %8s  %s CPU-sa", C[1], C[2], C[3], C[4], tr(ch))
  }
  next
}
{
  split($0, C, "|")
  if (C[2] == "RUNNING") kosan++
  if (C[2] == "PENDING") bekleyen++
}
END {
  if (!(("ACC" in toplam) || ("GPP" in toplam))) {
    print "HATA: Resmi hesap dokumunde ACC/GPP kota satiri bulunamadi." > "/dev/stderr"
    exit 2
  }
  printf "MareNostrum 5 kota\n"
  printf "Proje: %s\n", proje
  printf "Donem bitisi: %s | Resmi sayac guncellemesi: %s\n", bitis, guncel
  printf "Anlik dokum baslangici: %s | GPU karsiligi: %s cekirdek = 1 GPU\n\n", since, cpg
  printf "%-5s %13s %13s %13s %13s %12s %9s\n", "", "Toplam ch", "Resmi kull.", "Slurm CPU-sa", "Resmi kalan", "Kalan GPU-sa", "Kalan"
  for (m = 1; m <= 2; m++) {
    mm = (m == 1) ? "ACC" : "GPP"
    if (!(mm in toplam)) continue
    kalan = toplam[mm] - resmi[mm]
    yuzde[mm] = 100 * kalan / toplam[mm]
    gpu = (mm == "ACC") ? bin(kalan / cpg) : "-"
    printf "%-5s %13s %13s %13s %13s %12s %8s%%\n", mm, bin(toplam[mm]), bin(resmi[mm]), bin(anlik[mm]), bin(kalan), gpu, tr(yuzde[mm])
  }
  if (ilerleme != "") {
    split(ilerleme, P, "|")
    printf "\nDonem: %s gunun %s gunu gecti, sure kalani %%%s.\n", P[3], P[2], tr(100 - P[1])
    printf "Kota yuzdesi sure yuzdesinin uzerindeyse harcama plana gore geride, altindaysa hizli gidiyor.\n"
  }
  printf "\nIs sayisi (anlik dokumde): ACC %d, GPP %d. Kuyrukta: %d kosan, %d bekleyen.\n", sayi["ACC"], sayi["GPP"], kosan, bekleyen
  printf "Resmi kalan = toplam kota - bsc_acct kullanimi. Slurm CPU-sa, tahsis edilen CPU surelerinin ayri toplamidir.\n"
  if (detay) { printf "\nIsler:\n"; for (i = 1; i <= ns; i++) print satir[i] }
}' "$work/account" "$work/jobs" "$work/queue"
