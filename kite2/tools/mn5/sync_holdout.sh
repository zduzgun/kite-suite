#!/usr/bin/env bash
# Nihai küme (holdout) MN5 koşusu için girdileri ve plan klasörünü MareNostrum 5'e aktarır (WSL'den; ADR-K2-9 onaylı ortam,
# molekül girdileri yalnız projeye tahsisli MN5 hesabına gider). Kodu bu betik aktarmaz: önce `sync_to_mn5.sh code`.
#
#   bash tools/mn5/sync_holdout.sh artifacts/<damga>_holdout_mn5
#   STAGE_ONLY=1 …   yalnız yerelde hazırla ve SHA256 ile denetle
#   ONLY_PDBQT=1 …   yalnız receptor.pdbqt ve query.pdbqt (var olan dosyaların üzerine yazılmaz; plan klasörü aktarılmaz)
#
# Aktarılan girdi: holdout vakalarının YALNIZ docking girdileri (reseptor_hazirlanmis.pdb, docking_girdileri/box.json, query.sdf
# ve ChemPLP cilasının istediği receptor.pdbqt, query.pdbqt; `rerank.py` E_RESCORE_INPUT); kristal ligand ve protein_kristal.pdb
# aktarılmaz. Ek olarak ÖN DENETİM için tek DEV vakası (PREFLIGHT_ID, varsayılan 10QH; dev listesinde, holdout'ta olmamalı).
# Girdisi olmayan holdout vakası aktarılmaz (CLI E_INPUT_MISSING yazar).
# Hedef: $MN5ROOT/data/holdout_inputs_<damga>/cases/<KIMLIK>/ ve $MN5ROOT/KITE2/<plan klasörü>.
# Not (24.11.2026): ilk sürüm pdbqt dosyalarını unuttu; ön denetim işi E_RESCORE_INPUT ile yakaladı, ONLY_PDBQT=1 ile tamamlandı.
set -euo pipefail
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HOST="${HOST:-mn5}"
STAGE_ONLY="${STAGE_ONLY:-0}"
ONLY_PDBQT="${ONLY_PDBQT:-0}"
PLAN_DIR="${1:?plan klasoru artifacts/<damga>_holdout_mn5}"
PREFLIGHT_ID="${PREFLIGHT_ID:-10QH}"
cd "$PROJECT"
STAMP=$(basename "$PLAN_DIR" | cut -d_ -f1)
grep -qx "$PREFLIGHT_ID" splits/dev_ids.txt || { echo "HATA: $PREFLIGHT_ID dev listesinde degil"; exit 2; }
! grep -qx "$PREFLIGHT_ID" splits/holdout_ids.txt || { echo "HATA: $PREFLIGHT_ID holdout listesinde"; exit 2; }
[ -f "$PLAN_DIR/PLAN.json" ] && [ -f "$PLAN_DIR/protocol_freeze_final.json" ] || { echo "HATA: plan klasoru eksik"; exit 2; }

STAGE=$(mktemp -d "$HOME/kite2_wsl/work/mn5_holdout_in.XXXX")
mkdir -p "$STAGE/cases"
SUMS=SHA256SUMS; [ "$ONLY_PDBQT" = "1" ] && SUMS=SHA256SUMS.pdbqt
n=0; miss=0
for id in $(cat splits/holdout_ids.txt) "$PREFLIGHT_ID"; do
  s="data/bench_f/inputs/$id"
  if [ -f "$s/reseptor_hazirlanmis.pdb" ] && [ -f "$s/docking_girdileri/box.json" ] && [ -f "$s/docking_girdileri/query.sdf" ]; then
    [ -f "$s/docking_girdileri/receptor.pdbqt" ] && [ -f "$s/docking_girdileri/query.pdbqt" ] || { echo "HATA: $id pdbqt eksik"; exit 4; }
    mkdir -p "$STAGE/cases/$id/docking_girdileri"
    if [ "$ONLY_PDBQT" != "1" ]; then
      cp -p "$s/reseptor_hazirlanmis.pdb" "$STAGE/cases/$id/"
      cp -p "$s/docking_girdileri/box.json" "$s/docking_girdileri/query.sdf" "$STAGE/cases/$id/docking_girdileri/"
    fi
    cp -p "$s/docking_girdileri/receptor.pdbqt" "$s/docking_girdileri/query.pdbqt" "$STAGE/cases/$id/docking_girdileri/"
    n=$((n + 1))
  else
    miss=$((miss + 1))
  fi
done
( cd "$STAGE" && find . -type f ! -name 'SHA256SUMS*' -print0 | sort -z | xargs -0 sha256sum > "$SUMS" )
echo "girdili vaka (on denetim dahil) $n, girdisiz $miss, dosya $(find "$STAGE/cases" -type f | wc -l), boyut $(du -sh "$STAGE" | cut -f1)"
if grep -q "kristal" "$STAGE/$SUMS"; then echo "HATA: kristal dosyasi sahneye girdi"; exit 3; fi
if [ "$STAGE_ONLY" = "1" ]; then
  ( cd "$STAGE" && sha256sum -c --quiet "$SUMS" ) && echo "YEREL_DENETIM_TAMAM $STAGE"
  exit 0
fi
MN5ROOT=$(ssh -n -o BatchMode=yes "$HOST" 'g=$(id -Gn | tr " " "\n" | grep -E "^[a-z]{4}[0-9]+$" | head -1); echo /gpfs/scratch/$g/$USER/kite2')
DEST="$MN5ROOT/data/holdout_inputs_$STAMP"
ssh -n -o BatchMode=yes "$HOST" "mkdir -p $DEST $MN5ROOT/KITE2/$PLAN_DIR"
# Aktarım: önce geçici klasöre açılır, SHA256 denetimi geçince yerine kopyalanır (`cp -n`: var olan dosyaya dokunulmaz;
# koşan ya da bekleyen iş yarım ya da değişmiş dosya görmesin).
tar -C "$STAGE" -cf - . | ssh -o BatchMode=yes -o ServerAliveInterval=60 "$HOST"   "T=\$(mktemp -d $DEST/.gelen.XXXX) && tar -xf - -C \$T && cd \$T && sha256sum -c --quiet $SUMS && cp -an cases/. $DEST/cases/ && cp -n $SUMS $DEST/ && cd / && rm -rf \$T && echo GIRDI_AKTARIM_TAMAM"
if [ "$ONLY_PDBQT" != "1" ]; then
  ( cd "$PLAN_DIR" && find . -type f ! -name PLAN.sha256 -print0 | sort -z | xargs -0 sha256sum > PLAN.sha256 )
  tar -C "$PLAN_DIR" -cf - . | ssh -o BatchMode=yes "$HOST" \
    "tar -xf - -C $MN5ROOT/KITE2/$PLAN_DIR && cd $MN5ROOT/KITE2/$PLAN_DIR && sha256sum -c --quiet PLAN.sha256 && echo PLAN_AKTARIM_TAMAM"
fi
rm -rf "$STAGE"
echo "girdiler: $DEST/cases"
