#!/usr/bin/env bash
# KITE yerel git deposunu WSL'de başlatır. Uzak depo eklemez, push yapmaz.
# Bir kez çalıştırılır; depo zaten varsa hiçbir şey yapmaz.
set -euo pipefail
PROJECT="${PROJECT:-/opt/projects/DOCKING_ALGORITHM_PROJECT/KITE}"
cd "$PROJECT"
[ -f AGENTS.md ] || { echo "HATA: KITE klasörü bulunamadı: $PROJECT"; exit 2; }
# Kurulum sırasında yarım kalan, silinemeyen eski deneme (Cowork VM) klasörü
[ -d _to_delete_git_vm ] && rm -rf _to_delete_git_vm && echo "eski yarım .git denemesi silindi"
if [ -d .git ]; then echo "Depo zaten var; değişiklik yapılmadı."; git log --oneline | head -3; exit 0; fi
git config --global --get-all safe.directory | grep -qx "$PROJECT" || git config --global --add safe.directory "$PROJECT"
git init -q -b main
git config user.name "Zekeriya Duzgun"
git config user.email "zekeriya.duzgun@giresun.edu.tr"
git config core.autocrlf false
git config core.filemode false
git add -A
git commit -q -m "K-0: KITE proje kurulumu (belgeler, id listeleri, temel analiz dosyaları, başvuru kopyaları)"
git log --oneline | head -1
echo "İzlenen dosya sayısı: $(git ls-files | wc -l)"
