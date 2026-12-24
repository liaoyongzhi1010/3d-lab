#!/usr/bin/env bash
# Use the frozen previous release and the stored visibility matrices.
# Usage: bash replay.sh H05 T10. Full batch when called without arguments.
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd)
cd /home/3d-lab/chapter3
source env.sh
cd "$base"
prev="${PREV_LOCAL:-$base/../final42}"
if [ ! -d "$prev" ]; then prev="$base/../02-共享三维引导-六视图对照"; fi
test -f "$prev/code/ch42_infer.py"
export PREV="$prev/raw"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
P=$LAB/envs/geometry/bin/python
Z=$LAB/envs/zero/bin/python
export PYTHONPATH="$prev/code:$LAB/envs/metrics41:$LAB/repos/met3r:$LAB/repos/FeatUp:$LAB/envs/depth35:$LAB/repos/ml-sharp/src:${PYTHONPATH:-}"
export MV41=$(mktemp -d "$LAB/results/pilot-v1/report/replay43.XXXXXX")
echo "$MV41"
archive=${GEOMETRY_ROOT:-"$base/geometry"}
if [ ! -d "$archive" ]; then archive="$LAB/results/pilot-v1/report/paired43"; fi
oldgeo=${GEOMETRY42:-"$prev/geometry"}
if [ ! -d "$oldgeo" ]; then oldgeo="$LAB/results/pilot-v1/report/final42"; fi
if [ "$#" -eq 0 ]; then set -- T10 T10s2718 H05 X214 X106 H14 N24 H13 X082 X080 H19 X206 N18 H01 X212 H15 H05s123 H14s123 H05s2026 H14s2026; fi
seats=()
regular=()
for i in "$@"; do
    [[ "$i" =~ ^[XNH][0-9]+(s[0-9]+)?$ || "$i" = T10 || "$i" = T10s2718 ]] || exit 2
    test -f "raw/$i/meta43.json"
    dir="$MV41/$i"
    mkdir "$dir"
    if [[ "$i" == T10* ]]; then
        seats+=("$i")
        orig="$base/raw/$i"
        cached="$archive/T10"
        if [ -d "$archive/seat/T10" ]; then cached="$archive/seat/T10"; fi
        out="$MV41/seat/$i"
        mkdir -p "$out"
        cp "$orig/"{input.png,reference.png,source.json,raw.png,opt.png,fit.json} "$out/"
        cp "$orig/links_opt.json" "$out/links.json"
        if [ -f "$cached/links_opt.npz" ]; then cp "$cached/links_opt.npz" "$out/links.npz"
        else cp "$cached/links.npz" "$out/links.npz"; fi
        cp "$cached/opt.npz" "$out/"
    else
        regular+=("$i")
        orig="$PREV/$i"
        cached="$oldgeo/${i%%s*}"
    fi
    cp "$orig/"{input.png,reference.png,source.json,raw.png,fit.json} "$dir/"
    cp "$cached/raw.npz" "$dir/"
    cp "$archive/$i/links.npz" "$dir/"
    cp "raw/$i/links.json" "$dir/"
    "$P" - "$i" <<'PY'
from pathlib import Path
import os,sys,hashlib,json
i=sys.argv[1]; d=Path(os.environ['MV41'])/i
assert hashlib.sha256((d/'raw.npz').read_bytes()).hexdigest()==json.loads((Path('raw')/i/'meta43.json').read_text())['raw_sha']
assert hashlib.sha256((d/'links.npz').read_bytes()).hexdigest()==json.loads((d/'links.json').read_text())['links']
PY
done
if [ "${PREPARE_ONLY:-0}" = 1 ]; then echo 'Input and visibility checks passed'; exit 0; fi
if [ "${#seats[@]}" -gt 0 ]; then
    MV41="$MV41/seat" "$Z" "$prev/code/ch42_infer.py" BC "${seats[@]}"
    for i in "${seats[@]}"; do
        cp "$MV41/seat/$i/"{B.json,B.png,C.png,C.json} "$MV41/$i/"
        cp "raw/$i/"{A.png,A.json} "$MV41/$i/"
    done
fi
if [ "${#regular[@]}" -gt 0 ]; then "$Z" code/ch43_infer.py D "${regular[@]}"; fi
"$Z" code/ch43_infer.py GR "$@"
for i in "${seats[@]}"; do cp "raw/$i/"{GT.png,GT.json,gt-mask.png} "$MV41/seat/$i/";done
"$P" code/ch43_eval.py BACGR "$@"
if [ "${#regular[@]}" -gt 0 ]; then "$P" code/ch43_eval.py D "${regular[@]}";fi
"$P" code/ch43_quality.py ABNCDGR "$@"
"$P" - "$@" <<'PY'
from pathlib import Path
import os,json,hashlib,sys
for i in sys.argv[1:]:
    d=Path(os.environ['MV41'])/i
    for p in sorted(d.glob('measure_*.json')):
        a=json.loads(p.read_text());b=json.loads((Path('raw')/i/p.name).read_text())
        print(i,a['key'],'same_png',a['sha']==b['sha'],'metric deltas',{k:a['means'][k]-b['means'][k] for k in ('lpips','met3r')})
PY
