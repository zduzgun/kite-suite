#!/usr/bin/env bash
# R0 (DESIGN_D 3): imaj içi öz sınama; ağ kapalı, yerel veri salt okunur. Kullanım: bash package/tools/r0.sh <sürüm>
set -uo pipefail
V=${1:?sürüm gerekli}; K=$PWD; PY=${PY:-python3}
O=~/kite_wsl/package/r0_$V; rm -rf "$O"; mkdir -p "$O"
docker run --rm --network none --entrypoint /opt/kite/bin/selftest \
  -v "$K/data":/opt/kite/repo/data:ro -v "$K/baselines":/opt/kite/repo/baselines:ro -v "$K/artifacts":/opt/kite/repo/artifacts:ro \
  -v "$K/docs":/opt/kite/repo/docs:ro -v "$K/legacy_reference":/opt/kite/repo/legacy_reference:ro \
  -v "$O":/out "kite-judge:$V" --out /out > "$O/stdout.txt" 2>&1
echo "selftest rc=$?"
A=$K/artifacts/$(date -u +%Y%m%dT%H%M%SZ)_pkg_r0_$V; mkdir -p "$A"; cp "$O/selftest.json" "$O/pytest.log" "$A/"
cd "$O" && "$PY" -c "
import json,sys;r=json.load(open('selftest.json'));p=r.get('pytest',{})
print('passed',r['passed'],{k:(v['sys_version_ok'],v['freeze_ok']) for k,v in r['envs'].items()},r['manifests'],p.get('scope'),p.get('summary'))
sys.exit(0 if r['passed'] else 4)"
