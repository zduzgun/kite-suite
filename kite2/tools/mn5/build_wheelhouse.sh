#!/usr/bin/env bash
# KITE2 Plan 5 A8: MN5 için çevrimdışı tekerlek önbelleği (dizüstünde, WSL; MN5 giriş düğümünün dış ağ erişimi doğrulanmadı).
# Kaynak: dizüstü boltz_venv paket dökümü; torch ve CUDA paketleri probe_mn5.sh sonrası seçilen derlemeyle değiştirilir.
# Yöntem: `uv pip compile --format pylock.toml` hedef platform (MN5: RHEL, glibc 2.28 üstü varsayımı, probe doğrular) için
# kilit üretir; kilitteki her tekerlek kendi adresinden indirilir ve kilitteki SHA256 ile denetlenir. Kurulum yapılmaz.
# Çıktı: $OUT/wheels/*.whl, $OUT/pylock.toml, $OUT/requirements.txt, $OUT/WHEELS.sha256. MN5'te setup_mn5_env.sh OFFLINE=1
# bu klasörü `--find-links` ile kullanır.
#
#   TORCH=2.14.1 OUT=~/kite2_wsl/work/<damga>_mn5_wheels bash tools/mn5/build_wheelhouse.sh            (cu130)
#   TORCH=2.14.1+cu126 TORCH_INDEX=https://download.pytorch.org/whl/cu126 OUT=... bash tools/mn5/build_wheelhouse.sh
#   LOCK_ONLY=1 ...    yalnız kilit ve toplam boyut; indirme yok (sınama)
set -euo pipefail
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"  # depo kökü, betiğin konumundan
OUT="${OUT:?cikti klasoru, ornek ~/kite2_wsl/work/<damga>_mn5_wheels}"
TORCH="${TORCH:-2.14.1}"
TORCH_INDEX="${TORCH_INDEX:-}"
PLATFORM="${PLATFORM:-x86_64-manylinux_2_28}"
PYVER="${PYVER:-3.11}"
LOCK_ONLY="${LOCK_ONLY:-0}"
UV="$HOME/kite2_wsl/uv/uv"
export UV_CACHE_DIR="$HOME/kite2_wsl/cache/uv"
mkdir -p "$OUT/wheels"

"$UV" pip freeze --python "$HOME/kite2_wsl/boltz_venv/bin/python" > "$OUT/laptop_freeze.txt"
# torch ve CUDA satırları seçilen derlemeye bırakılır (setup_mn5_env.sh ile aynı süzgeç). cuEquivariance çekirdekleri
# (cu13) yalnız CUDA 13 derlemesinde (TORCH_INDEX boş) dizüstüyle aynı sürümde kalır; CUDA 12'de atılır (use_kernels=false).
# Yerel kurulumlar (dosya yolu) kilide giremez.
DROP='^(torch==|nvidia-|cuda-)'
[ -n "$TORCH_INDEX" ] && DROP='^(torch==|nvidia-|cuda-|cuequivariance)'
grep -v -i -E "$DROP" "$OUT/laptop_freeze.txt" | grep -v ' @ file://' > "$OUT/requirements.txt"
echo "torch==$TORCH" >> "$OUT/requirements.txt"
# Yedek: dizüstünde derlenen sdist tekerleği MN5'te uymazsa (ör. ihm C eklentisi, glibc farkı) sdist MN5'te çevrimdışı
# derlenebilsin diye derleme arka ucu da önbelleğe girer; sdist dosyaları $OUT/sdist altında aktarılır.
printf 'setuptools\nwheel\n' >> "$OUT/requirements.txt"
IDX=()
[ -n "$TORCH_INDEX" ] && IDX+=(--extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match)
# Tekerleği olmayan paketler (ör. antlr4-python3-runtime 4.9.3, yalnız kaynak dağıtımı) kilide sdist olarak girer; aşağıda
# dizüstünde tekerleğe derlenir, böylece MN5'te derleme ve ağ gerekmez.
"$UV" pip compile "$OUT/requirements.txt" --python-version "$PYVER" --python-platform "$PLATFORM" \
  --format pylock.toml -o "$OUT/pylock.toml" "${IDX[@]}" --quiet

# pylock.toml: her paket için tür (wheel ya da sdist), adres, SHA256 ve boyut
python3 - "$OUT/pylock.toml" "$OUT/wheels.tsv" <<'PYEOF'
import sys, tomllib
lock = tomllib.load(open(sys.argv[1], "rb"))
rows, total, n_pkg, n_sdist = [], 0, 0, 0
for p in lock.get("packages", []):
    n_pkg += 1
    # Hedef platformla uyumlu bütün tekerlekler (ör. manylinux ve py3-none-any) indirilir; kurulum aracı en uygununu seçer.
    files = [("wheel", w) for w in p.get("wheels") or []]
    if not files and p.get("sdist"):
        files, n_sdist = [("sdist", p["sdist"])], n_sdist + 1
    if not files:
        raise SystemExit(f"HATA: {p['name']} için ne tekerlek ne sdist var")
    for kind, w in files:
        rows.append((kind, w["url"], w["hashes"]["sha256"], str(w.get("size", 0))))
        total += int(w.get("size", 0))
open(sys.argv[2], "w").write("".join("\t".join(r) + "\n" for r in rows))
unknown = sum(1 for r in rows if r[3] == "0")  # PyTorch dizini boyut yazmıyor
print(f"paket {n_pkg} (yalnız sdist {n_sdist}), dosya {len(rows)}, bilinen boyut {total / 1e9:.2f} GB, "
      f"boyutu bilinmeyen dosya {unknown}")
PYEOF
[ "$LOCK_ONLY" = "1" ] && { echo "LOCK_ONLY: indirme yapılmadı ($OUT)"; exit 0; }

mkdir -p "$OUT/sdist"
while IFS=$'\t' read -r kind url sha size; do
  dir="$OUT/wheels"
  [ "$kind" = "sdist" ] && dir="$OUT/sdist"
  f="$dir/$(basename "${url%%#*}" | sed 's/%2B/+/g')"  # PyTorch dizini yerel sürüm etiketini kodlar (torch-2.14.1%2Bcu126)
  if [ ! -f "$f" ]; then
    curl -fsSL --retry 3 -o "$f.part" "$url"
    mv "$f.part" "$f"
  fi
  echo "$sha  $f" | sha256sum -c --quiet - || { echo "HATA: SHA256 $f"; exit 4; }
  if [ "$kind" = "sdist" ]; then
    "$UV" build --wheel --python "$PYVER" --out-dir "$OUT/wheels" "$f" --quiet
  fi
done < "$OUT/wheels.tsv"
cp "$UV" "$OUT/wheels/uv"
cp "$OUT/requirements.txt" "$OUT/wheels/requirements.txt"  # setup_mn5_env.sh OFFLINE=1 bunu kurar
# Taşınabilir Python (python-build-standalone; uv'nin dizüstünde kurduğu, eski glibc için derlenmiş)
PYDIR=$(basename "$(readlink -f "$HOME/kite2_wsl/python/cpython-$PYVER-linux-x86_64-gnu")")
tar -C "$HOME/kite2_wsl/python" -czf "$OUT/wheels/cpython-$PYVER-linux-x86_64-gnu.tar.gz" \
  --transform "s#^$PYDIR#cpython-$PYVER-linux-x86_64-gnu#" "$PYDIR"
( cd "$OUT" && sha256sum wheels/* pylock.toml requirements.txt > WHEELS.sha256 )
echo "BITTI: $(ls "$OUT/wheels" | wc -l) dosya, $(du -sh "$OUT/wheels" | cut -f1)"
