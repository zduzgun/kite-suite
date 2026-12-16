#!/usr/bin/env bash
# GNINA 1.3 icin eksik CUDA 12 calisma zamani kutuphanelerini YALNIZ $ENVROOT/cuda12 altina kurar.
# Sistem geneline, bilimsel venv'e (pinler) ve Windows ortamlarina dokunmaz.
# Cikti: $ENVROOT/bin/gnina_run (LD_LIBRARY_PATH ayarli sarmalayici). Orijinal bin/gnina degismez.
set -uo pipefail
ENVROOT="${ENVROOT:-$HOME/lipdock_wsl}"
UV="$ENVROOT/uv/uv"; export UV_PYTHON_INSTALL_DIR="$ENVROOT/python"
CU="$ENVROOT/cuda12"; GN="$ENVROOT/bin/gnina"
[ -x "$GN" ] || { echo "HATA: $GN yok"; exit 2; }
mkdir -p "$CU"
echo "[1/4] CUDA 12 calisma zamani tekerleri -> $CU"
if find "$CU/nvidia" -name "libcudart.so.12*" 2>/dev/null | grep -q .; then echo "  zaten kurulu, atlandi"; else
"$UV" pip install --python "$ENVROOT/venv/bin/python" --target "$CU" --no-cache \
  nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 \
  nvidia-cusparse-cu12 nvidia-cusolver-cu12 nvidia-nvjitlink-cu12 nvidia-nvtx-cu12 || { echo "HATA: kurulum"; exit 3; }
fi
LIBS="$(find "$CU/nvidia" -type d -name lib | tr '\n' ':')"
echo "[2/4] libnvToolsExt.so.1 kontrolu"
if ! find "$CU/nvidia" -name 'libnvToolsExt.so.1*' | grep -q .; then
  echo "  tekerlerde yok; no-op nvtx kutuphanesi uretiliyor (gcc gerekmez: ziglang + pyelftools, yalniz $CU/tools altina)"
  "$UV" pip install --python "$ENVROOT/venv/bin/python" --target "$CU/tools" ziglang pyelftools || { echo "HATA: ziglang kurulumu"; exit 4; }
  mkdir -p "$CU/stub"
  rm -f "$CU/stub/libnvToolsExt.so.1"
  PYTHONPATH="$CU/tools" "$ENVROOT/venv/bin/python" - "$GN" "$CU/stub/nvtx_stub.c" "$CU/stub/nvtx.map" <<'PYEOF'
import sys
from elftools.elf.elffile import ELFFile
from elftools.elf.gnuversions import GNUVerNeedSection, GNUVerSymSection
syms={}
with open(sys.argv[1],'rb') as f:
    elf=ELFFile(f)
    dynsym=elf.get_section_by_name('.dynsym')
    vsec=next((x for x in elf.iter_sections() if isinstance(x,GNUVerSymSection)),None)
    need={}
    for x in elf.iter_sections():
        if isinstance(x,GNUVerNeedSection):
            for vn,auxs in x.iter_versions():
                for a in auxs:
                    if 'nvToolsExt' in vn.name: need[a['vna_other']]=a.name
    for i,sy in enumerate(dynsym.iter_symbols()):
        if sy.name.startswith('nvtx') and sy['st_shndx']=='SHN_UNDEF':
            ndx=vsec.get_symbol(i)['ndx'] if vsec else 0
            syms[sy.name]=need.get(ndx) if isinstance(ndx,int) else None
open(sys.argv[2],'w').write(''.join('int %s(){return 0;}\n'%x for x in sorted(syms)))
groups={}
for n,v in syms.items():
    if v: groups.setdefault(v,[]).append(n)
m=''.join('%s {\n global: %s;\n};\n'%(v,'; '.join(sorted(ns))) for v,ns in groups.items())
m+='{ global: %s; local: *; };\n'%'; '.join(sorted(n for n,v in syms.items() if not v)) if any(not v for v in syms.values()) else ''
open(sys.argv[3],'w').write(m)
print('  stub semboller:',len(syms),' surum dugumleri:',list(groups))
PYEOF
  VS=""; [ -s "$CU/stub/nvtx.map" ] && VS="-Wl,--version-script=$CU/stub/nvtx.map"
  PYTHONPATH="$CU/tools" "$ENVROOT/venv/bin/python" -m ziglang cc -shared -fPIC -Wl,-soname,libnvToolsExt.so.1 $VS -o "$CU/stub/libnvToolsExt.so.1" "$CU/stub/nvtx_stub.c" || { echo "HATA: stub derleme"; exit 5; }
  LIBS="$CU/stub:$LIBS"
fi
echo "[3/4] sarmalayici"
cat > "$ENVROOT/bin/gnina_run" <<WRAP
#!/usr/bin/env bash
export LD_LIBRARY_PATH="$LIBS\${LD_LIBRARY_PATH:-}"
exec "$GN" "\$@"
WRAP
chmod +x "$ENVROOT/bin/gnina_run"
echo "[4/4] dogrulama"
LD_LIBRARY_PATH="$LIBS" ldd "$GN" | grep "not found" && echo "UYARI: hala eksik var" || echo "ldd: eksik kutuphane yok"
"$ENVROOT/bin/gnina_run" --version 2>&1 | head -5
"$ENVROOT/bin/gnina_run" --help 2>&1 | grep -i -m3 "cnn_scoring\|--cpu"
{ echo "cuda12_dir=$CU"; "$UV" pip freeze --python "$ENVROOT/venv/bin/python" >/dev/null 2>&1; ls "$CU" | grep -i dist-info; } > "$ENVROOT/cuda12_versions.txt"
echo "Surumler: $ENVROOT/cuda12_versions.txt"
