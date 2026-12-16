#!/usr/bin/env bash
# KITE2 Plan 4 Görev 3: hazırlanmış PDBbind eğitim vakalarını TRUBA'ya parça arşivleri olarak aktarır (WSL'den).
# TRUBA dosya sayısı kotası (yaklaşık 1 milyon) nedeniyle vakalar açık klasör olarak durmaz: hazırlığı "ok" olan
# kimlikler sıralanır, i. parça = sıralı listenin [i::N] dilimi (`pool_run.shard` ile aynı kural); her parça tek
# `shard_<i>.tar.gz` (içinde cases/<ID>/) ve `shard_<i>.txt`. İş düğümünde /dev/shm'ye açılır (pool_array.slurm).
# Hedef $TROOT/data/<ad>/; SHA256 listesiyle denetlenir.
#   bash tools/truba/sync_train_cases.sh ~/kite2_wsl/work/20261022T134919Z_train_prep 8
set -euo pipefail
HOST="${HOST:-truba}"
TROOT="${TROOT:-/arf/scratch/zduzgun/Studies/kite2}"
SRC="${1:?PREP_DIR}"
N="${2:?N_SHARDS}"
NAME=$(basename "$SRC")
STAGE="$SRC/truba_shards_$N"
mkdir -p "$STAGE"
python3 - "$SRC/records.jsonl" "$STAGE" "$N" <<'PYEOF'
import json, sys
from pathlib import Path
recs, stage, n = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
ids = sorted(json.loads(l)["id"] for l in open(recs) if l.strip() and json.loads(l)["status"] == "ok")
(stage / "ok_ids.txt").write_text("".join(f"{i}\n" for i in ids))
for k in range(n):
    (stage / f"shard_{k}.txt").write_text("".join(f"{i}\n" for i in ids[k::n]))
print("ok", len(ids))
PYEOF
for k in $(seq 0 $((N - 1))); do
  [ -f "$STAGE/shard_$k.tar.gz" ] || tar -C "$SRC" -czf "$STAGE/shard_$k.tar.gz" $(sed 's#^#cases/#' "$STAGE/shard_$k.txt")
done
( cd "$STAGE" && sha256sum ok_ids.txt shard_* > SHA256SUMS )
du -sh "$STAGE"
ssh -n -o BatchMode=yes "$HOST" "mkdir -p $TROOT/data/$NAME"
tar -C "$STAGE" -cf - . | ssh -o BatchMode=yes -o ServerAliveInterval=60 "$HOST" \
  "tar -xf - -C $TROOT/data/$NAME && cd $TROOT/data/$NAME && sha256sum -c --quiet SHA256SUMS && echo AKTARIM_TAMAM"
