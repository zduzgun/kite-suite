#!/usr/bin/env bash
# RMSD-Pred (Sim ve Lee, JCIM 2026, 10.1021/acs.jcim.5c02591) kurulumu (kullanıcı onayı 06.10.2026).
# Ayrı ortam: ~/kite_wsl/rp_venv. KITE ortamı (~/kite_wsl/venv, RDKit 2025.9.4) değişmez; RMSD-Pred RDKit 2026.3.3 ister.
# Sürümler RMSD-Pred deposunun uv.lock dosyasından (commit e2a82c99). Ağırlıklar SHA256 denetimli.
# torch: CUDA 12.8 tekerleği (kullanıcı kararı 06.10.2026: CPU'da vaka başına 8 dk, GPU ile hızlandırma; RTX 4070).
set -euo pipefail
ENVROOT="${ENVROOT:-$HOME/kite_wsl}"
UV="${UV:-$HOME/lipdock_wsl/uv/uv}"
export UV_PYTHON_DOWNLOADS=never
COMMIT=e2a82c99ef946a684458034211042516e018f15e
RPV="$ENVROOT/rp_venv"
SRC="$ENVROOT/vendor/RMSD-Pred"
BASE=$("$ENVROOT/venv/bin/python" -c 'import sys, os; print(os.path.join(sys.base_prefix, "bin", "python3"))')
[ -x "$RPV/bin/python" ] || "$UV" venv --python "$BASE" "$RPV"
"$UV" pip install --python "$RPV/bin/python" --only-binary=:all: \
  --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match \
  torch==2.11.0+cu128 torch-geometric==2.8.0 rdkit==2026.3.3 meeko==0.7.1 gemmi==0.7.5 pydantic==2.13.4 \
  pandas==3.0.3 numpy==2.4.6 scipy==1.17.1 tqdm==4.68.2 pyyaml==6.0.3 requests==2.34.2 packaging==26.2 \
  urllib3==2.7.0 idna==3.18 pytest==9.0.2
mkdir -p "$ENVROOT/vendor"
[ -d "$SRC/.git" ] || git clone -q https://github.com/eightmm/RMSD-Pred "$SRC"
git -C "$SRC" checkout -q "$COMMIT"
[ "$(git -C "$SRC" rev-parse HEAD)" = "$COMMIT" ]
( cd "$SRC/src/rmsdpred/weight/random" && sha256sum -c - <<'SUMS'
938f4453180d49bb71e74fe69ce5121e65fc5db5482f4f44230a49c548170a5b  random_cls_seed0.pth
5b04f4a9648e8e8b02d6bc115bf84666d6e44c3b77f2ad49885133f13c2bf6bd  random_cls_seed1.pth
1c2a68b59e52251d163a0393bab8cb141e69d5f18e6316c00d156a59611ac366  random_cls_seed2.pth
11c1776580229fb883c69f21cc126d468d6e65baac353bb4878f2c20b525455e  random_reg_seed0.pth
249bbf1523363486af6960682715cd1c464d386c02bdbae0c91428414af05c46  random_reg_seed1.pth
5c825e21211f249e01dfeca815bc8be7ad07b22e153e80b60cd9151fa1ea504c  random_reg_seed2.pth
SUMS
)
"$UV" pip install --python "$RPV/bin/python" --no-deps "$SRC"
( cd "$SRC" && "$RPV/bin/python" -m pytest -q -p no:cacheprovider tests )
"$RPV/bin/python" -c "import torch, torch_geometric, rdkit, rmsdpred; print('torch', torch.__version__, 'pyg', torch_geometric.__version__, 'rdkit', rdkit.__version__); assert torch.cuda.is_available(), 'CUDA yok'; print('gpu', torch.cuda.get_device_name(0))"
OUT="${1:-}"
if [ -n "$OUT" ]; then
  mkdir -p "$OUT"
  "$UV" pip freeze --python "$RPV/bin/python" > "$OUT/rp_venv_freeze.txt"
  echo "$COMMIT" > "$OUT/rmsdpred_commit.txt"
  sha256sum "$SRC"/src/rmsdpred/weight/random/*.pth > "$OUT/weights_sha256.txt"
fi
