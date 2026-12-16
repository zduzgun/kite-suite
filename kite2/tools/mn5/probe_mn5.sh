#!/usr/bin/env bash
# KITE2 Plan 5 Görev 0: MareNostrum 5 ilk giriş yoklaması (salt okuma; hiçbir şey kurmaz, yazmaz, iş göndermez).
# Amaç: kurulumdan önce bilinmeyenleri ölçmek. Plan 5'te "doğrulanmadı" diye işaretlenen her madde burada yanıtlanır.
# Kullanım (MN5 giriş düğümünde):  bash probe_mn5.sh > mn5_yoklama_<tarih>.txt 2>&1
# Çıktıyı projeye `artifacts/<damga>_mn5_yoklama/` altına kopyalayın; setup_mn5_env.sh bu çıktıya göre ayarlanır.
set -uo pipefail
say() { printf '\n=== %s\n' "$*"; }
try() { echo "\$ $*"; "$@" 2>&1 | head -40; echo "(cikis $?)"; }

say "0. Kimlik ve zaman"
try date -u +%FT%TZ
try id
try hostname
echo "USER=$USER  HOME=$HOME"

say "1. Dosya sistemi ve kota"
for d in "$HOME" /gpfs/scratch /gpfs/projects /gpfs/home "${SCRATCH:-}" "${PROJECTS:-}"; do
  [ -n "$d" ] && [ -e "$d" ] && { echo "--- $d"; ls -ld "$d"; df -h "$d" 2>/dev/null | tail -1; }
done
try quota -s
# BSC'ye özgü kota aracı (varsa)
command -v bsc_quota >/dev/null && try bsc_quota

say "2. SLURM: bölümler, QOS, hesap"
try sinfo -o "%20P %10a %10l %6D %10t %N"
try sacctmgr -n show assoc user="$USER" format=Account,Partition,QOS%40,MaxJobs,MaxSubmit
try squeue -u "$USER"
# BSC'ye özgü
command -v bsc_acct >/dev/null && try bsc_acct

say "3. Modüller"
try module --version
try module avail
echo "--- aranan: python, cuda, gcc, nvidia"
module avail 2>&1 | grep -iE "python|cuda|gcc|nvhpc|nvidia" | head -30

say "4. GPU (ACC) donanımı ve sürücüsü"
echo "DIKKAT: giris dugumunde GPU olmayabilir; bos cikarsa ACC'de kisa bir is ile tekrarlanmali:"
echo "  srun -p acc -n1 --gres=gpu:1 -t 00:05:00 nvidia-smi"
try nvidia-smi
try nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
try nvcc --version

say "5. Dis ag erisimi (cevrimdisi tekerlek gerekecek mi)"
for u in https://pypi.org/simple/ https://astral.sh https://download.pytorch.org; do
  echo "--- $u"
  curl -sS -o /dev/null -w "http=%{http_code} sure=%{time_total}s\n" --max-time 12 "$u" 2>&1 | head -3
done
echo "(hepsi basarisiz ise: paketler dizustunde indirilip aktarilacak, setup betigi OFFLINE kipinde kosacak)"

say "6. Yerel araclar"
for c in python3 git curl rsync tar sha256sum; do
  printf '%-10s %s\n' "$c" "$(command -v $c || echo YOK)"
done
try python3 --version

say "7. CPU ve bellek (giris dugumu)"
try lscpu
try free -g

say "BITTI"
echo "Sonraki adim: bu ciktiyi projeye kopyalayin ve tools/mn5/README.md'deki 'Yoklama sonrasi kararlar' bolumunu doldurun."
