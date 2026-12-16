#!/usr/bin/env bash
# KITE2 Plan 3 Görev 3: Triton'un çekirdek başlatıcısını derlemesi için C derleyicisi.
# WSL Ubuntu'da gcc yok ve `sudo` kullanıcı şifresi ister; bunun yerine PyPI `ziglang` (Zig'in C derleyicisi,
# `zig cc`) ayrı bir ortama, sabit sürümle kurulur. Triton `CC` ortam değişkeniyle bu sarmalayıcıyı kullanır.
# Her şey $ENVROOT/bin/zig-0.15.2/ altında: venv/, zigcc (sarmalayıcı), check.log
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite2_wsl}"
UV="$ENVROOT/uv/uv"
export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
export UV_PYTHON_BIN_DIR="$ENVROOT/python/bin"
export UV_CACHE_DIR="$ENVROOT/cache/uv"
ZDIR="$ENVROOT/bin/zig-0.15.2"
mkdir -p "$ZDIR"
[ -x "$ZDIR/venv/bin/python" ] || "$UV" venv --python 3.11 "$ZDIR/venv"
"$UV" pip install --python "$ZDIR/venv/bin/python" --no-deps --only-binary=:all: ziglang==0.15.2
cat > "$ZDIR/zigcc" <<EOF
#!/usr/bin/env bash
# Zig önbelleği de KITE2 kökünde kalır.
export ZIG_GLOBAL_CACHE_DIR="$ENVROOT/cache/zig" ZIG_LOCAL_CACHE_DIR="$ENVROOT/cache/zig"
# Zig'in bağlayıcısı (lld) GNU'ya özgü "-l:DOSYA" biçimini tanımıyor (Triton "-l:libcuda.so.1" verir);
# -L klasörlerinde bulunan dosyanın tam yoluna çevrilir.
dirs=(); for a in "\$@"; do case "\$a" in -L*) dirs+=("\${a#-L}");; esac; done
args=()
for a in "\$@"; do
  case "\$a" in
    -l:*) f="\${a#-l:}"; hit=""
          for d in "\${dirs[@]}"; do [ -e "\$d/\$f" ] && { hit="\$d/\$f"; break; }; done
          args+=("\${hit:-\$a}");;
    *) args+=("\$a");;
  esac
done
exec "$ZDIR/venv/bin/python" -m ziglang cc "\${args[@]}"
EOF
chmod +x "$ZDIR/zigcc"
{
  echo "int main(void){return 0;}" > "$ZDIR/t.c"
  "$ZDIR/zigcc" -o "$ZDIR/t.out" "$ZDIR/t.c" && "$ZDIR/t.out" && echo "zig cc ok"
  "$ZDIR/zigcc" -shared -fPIC -o "$ZDIR/t.so" "$ZDIR/t.c" -l:libcuda.so.1 -L/usr/lib/wsl/lib && echo "-l: ok"
  rm -f "$ZDIR/t.c" "$ZDIR/t.out" "$ZDIR/t.so"
  "$ZDIR/venv/bin/python" -m ziglang version
} 2>&1 | tee "$ZDIR/check.log"
du -sh "$ZDIR"
