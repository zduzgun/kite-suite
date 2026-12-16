#!/usr/bin/env bash
# KITE2 Plan 1, Görev 7: GNINA v1.3.3 için CUDA 12 / cuDNN 9 kütüphaneleri.
# Sürümler BENCH_F yerel GNINA koşusuyla aynı (KITE artifacts/20261011T031647Z_bench_f2_gnina_local/
# protocol_freeze.json runtime.packages), 15 paketin tamamı. GNINA nvrtc gibi kütüphaneleri çalışma
# anında dlopen ile yükler; ldd bunları göstermez (20.10.2026: yalnız ldd'nin gördüğü 7 paketle E3'te
# 60/60 "libnvrtc.so.12" hatası).
# GNINA'ya ait her şey tek klasörde: $ENVROOT/bin/gnina-1.3.3/{gnina, cuda12/, env.json}.
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
UV="$ENVROOT/uv/uv"
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
export UV_PYTHON_BIN_DIR="$ENVROOT/python/bin"
export UV_CACHE_DIR="$ENVROOT/cache/uv"
GDIR="$ENVROOT/bin/gnina-1.3.3"
BIN="$GDIR/gnina"
LIBENV="$GDIR/cuda12"
PKGS=(nvidia-cudnn-cu12==9.19.0.56 nvidia-cublas-cu12==12.9.2.10 nvidia-cuda-runtime-cu12==12.8.90
      nvidia-cufft-cu12==11.3.3.83 nvidia-cusolver-cu12==11.7.3.90 nvidia-cusparse-cu12==12.5.8.93
      nvidia-nvjitlink-cu12==12.8.93 nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-curand-cu12==10.3.9.90
      nvidia-cuda-cupti-cu12==12.8.90 nvidia-cufile-cu12==1.13.1.3 nvidia-nvtx-cu12==12.8.90
      nvidia-cusparselt-cu12==0.7.1 nvidia-nccl-cu12==2.28.9 nvidia-nvshmem-cu12==3.4.5)

[ -x "$BIN" ] || { echo "HATA: önce tools/wsl/setup_gnina.sh"; exit 2; }
[ -x "$LIBENV/bin/python" ] || "$UV" venv --python 3.11 "$LIBENV"
# Kurulu paketler atlanır; eksikler eklenir.
"$UV" pip install --python "$LIBENV/bin/python" --no-deps --only-binary=:all: "${PKGS[@]}"
LIST=$("$UV" pip list --python "$LIBENV/bin/python" --format freeze)
for spec in "${PKGS[@]}"; do
  echo "$LIST" | grep -qix "$spec" || { echo "HATA: $spec yok"; exit 3; }
done
SITE=$("$LIBENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
LDP=$(find "$SITE/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib | sort | paste -sd: -):/usr/lib/wsl/lib
printf '{"LD_LIBRARY_PATH": "%s", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}\n' "$LDP" > "$GDIR/env.json"
echo "--- ldd (bulunamayan olmamalı)"
LD_LIBRARY_PATH="$LDP" ldd "$BIN" | grep -E 'cud|cublas|cufft|cusolver|cusparse|not found'
if LD_LIBRARY_PATH="$LDP" ldd "$BIN" | grep -q 'not found'; then echo "HATA: eksik kütüphane"; exit 4; fi
echo "--- dlopen ile yüklenen kütüphaneler"
for so in libnvrtc.so.12 libcurand.so.10; do
  ls "$SITE"/nvidia/*/lib/$so* >/dev/null 2>&1 || { echo "HATA: $so yok"; exit 4; }
done
echo "--- sürüm"
LD_LIBRARY_PATH="$LDP" "$BIN" --version 2>&1 | head -5
du -sh "$GDIR"/*
