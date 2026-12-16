#!/usr/bin/env bash
# R1 (DESIGN_D 3): 5 tune vakası, kite-judge dock WSL'de ve konteynerde (--threads 10). Kullanım: bash package/tools/r1_run.sh <sürüm>
set -uo pipefail
V=${1:?sürüm gerekli}; PY=${PY:-python3}
S=$(PYTHONPATH=src:tools:package "$PY" package/tools/r1.py freeze --version "$V" | tail -1); echo "STUDY $S"
B=~/kite_wsl/package/r1_$V; rm -rf "$B"; mkdir -p "$B/prepared" "$B/wsl" "$B/ctr"
ids=$("$PY" -c "import json;print(' '.join(json.load(open('$S/protocol_freeze.json'))['ids']))")
PYTHONPATH=src:tools:package "$PY" package/tools/prepared_from_pb1.py "$B/prepared" $ids
for i in $ids; do t0=$(date +%s); PYTHONPATH=package "$PY" -m kite_judge dock --prepared "$B/prepared/$i" --out "$B/wsl/$i" --seed 20260926 --threads 10 --runtime package/runtime.wsl.json > "$B/wsl_$i.log" 2>&1; echo "wsl $i rc=$? $(( $(date +%s)-t0 ))s"; done
for i in $ids; do t0=$(date +%s); docker run --rm --network none -v "$B/prepared":/prep:ro -v "$B/ctr":/out "kite-judge:$V" dock --prepared "/prep/$i" --out "/out/$i" --seed 20260926 --threads 10 > "$B/ctr_$i.log" 2>&1; echo "ctr $i rc=$? $(( $(date +%s)-t0 ))s"; done
PYTHONPATH=src:tools:package "$PY" package/tools/r1.py analyze --study "$S" --wsl "$B/wsl" --ctr "$B/ctr"
