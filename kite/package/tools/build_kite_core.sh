#!/usr/bin/env bash
# kite_core tekerleği (Plan 8 Görev 2; kullanıcı kararı 09.10.2026: Rust yalnız Docker'da, WSL'ye rustup kurulmaz).
#   bash package/tools/build_kite_core.sh fetch   # ağ (onaylı): Cargo.lock, cargo vendor, maturin 1.15.0
#   bash package/tools/build_kite_core.sh build   # ağsız: tekerlek, ~/kite_wsl/package/kite_core/site kurulumu, kilit
# İmaj package/rust_image.txt (etiket@digest). Crate kaynakları git dışında: ~/kite_wsl/package/rust_cache/vendor
# (Cargo.lock sağlama toplamlarıyla doğrulanır). Python: WSL ortamlarının uv yönetimli CPython 3.13.15'i (salt okunur).
set -euo pipefail
MODE=${1:?fetch ya da build}
K=$PWD; IMG=$(head -1 package/rust_image.txt)
C=~/kite_wsl/package/rust_cache; mkdir -p "$C"
PYSRC=~/lipdock_wsl/python/cpython-3.13.15-linux-x86_64-gnu
RUN=(docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e CARGO_HOME=/cache/cargo -e CARGO_TARGET_DIR=/cache/target
     -v "$K/rust/kite_core":/src -v "$C":/cache -w /src)
case "$MODE" in
  fetch)
    "${RUN[@]}" "$IMG" sh -c 'cargo generate-lockfile && rm -rf /cache/vendor && cargo vendor --locked /cache/vendor >/dev/null && cargo install maturin --version 1.15.0 --locked --root /cache/maturin'
    ;;
  build)
    mkdir -p "$C/cfg"
    printf '[source.crates-io]\nreplace-with = "vendored-sources"\n\n[source.vendored-sources]\ndirectory = "/cache/vendor"\n' > "$C/cfg/config.toml"
    W=~/kite_wsl/package/wheels; mkdir -p "$W"
    "${RUN[@]}" --network none -v "$PYSRC":/py:ro -v "$W":/out -e CARGO_HOME=/cache/cfg "$IMG" \
      sh -c '/cache/maturin/bin/maturin build --release --locked --offline -i /py/bin/python3.13 --compatibility off -o /out'
    WHL=$(ls -t "$W"/kite_core-*.whl | head -1)
    S=~/kite_wsl/package/kite_core/site; rm -rf "$S"; mkdir -p "$S"
    ~/lipdock_wsl/uv/uv pip install --quiet --no-deps --target "$S" --python ~/kite_wsl/venv/bin/python "$WHL"
    { echo "# kite_core tekerleği (Plan 8 Görev 2); imaj $IMG"; echo "$(basename "$WHL") $(sha256sum "$WHL" | cut -d' ' -f1)"; } > package/envs/kite_core.lock
    cat package/envs/kite_core.lock
    ;;
  *) echo "bilinmeyen kip: $MODE" >&2; exit 2;;
esac
