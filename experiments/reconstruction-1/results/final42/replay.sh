#!/usr/bin/env bash
# Run from the experiment snapshot. Keep the GT out of the inference directory.
set -eo pipefail
base=$(cd "$(dirname "$0")" && pwd)
cd /home/3d-lab/chapter3
source env.sh
cd "$base"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
P=$LAB/envs/geometry/bin/python
Z=$LAB/envs/zero/bin/python
export PYTHONPATH="$LAB/envs/metrics41:$LAB/repos/met3r:$LAB/repos/FeatUp:$LAB/envs/depth35:$LAB/repos/ml-sharp/src:${PYTHONPATH:-}"
export MV41=$(mktemp -d "$LAB/results/pilot-v1/report/replay42.XXXXXX")
echo "$MV41"
if [ "$#" -eq 0 ]; then set -- X080 X082 X106 N18 N24 X214 H05 X212 H01 X206 H14 H19 H13 H15 H05s123 H14s123 H05s2026 H14s2026; fi
for id in "$@"; do
    [[ "$id" =~ ^[XNH][0-9]+(s[0-9]+)?$ ]] && [ -f "raw/$id/source.json" ] || exit 2
    mkdir "$MV41/$id"
    cp "raw/$id/"{input.png,reference.png,source.json} "$MV41/$id/"
done
"$Z" code/ch42_base.py "$@"
if [ "${FRESH_TGS:-0}" = 1 ]; then
    "$P" code/ch42_project.py "$@"
else
    archive=${GEOMETRY_ROOT:-"$base/geometry"}
    if [ ! -d "$archive" ]; then archive="$LAB/results/pilot-v1/report/final42"; fi
    for id in "$@"; do
        main="${id%%s*}"
        cp "raw/$id/"{raw.png,opt.png,fit.json,links.json,camera.json,opt-weight.png,opt-conf.png} "$MV41/$id/"
        for file in raw.npz opt.npz links.npz; do
            sha=$(awk -v p="geometry/$main/$file" '$2==p{print $1}' geometry.sha256)
            echo "$sha  $archive/$main/$file" | sha256sum --check --status
            cp "$archive/$main/$file" "$MV41/$id/"
        done
    done
fi
"$Z" code/ch42_infer.py BNC "$@"
for id in "$@"; do
    cp "raw/$id/"{GT.png,GT.json} "$MV41/$id/"
    cp "raw/$id/gt-mask.png" "$MV41/$id/"
done
"$P" code/ch42_metric.py A,B,N,C,GT "$@"
"$P" code/ch42_check.py "$@"
"$P" - "$@" <<'PY'
import sys,json,hashlib,os
from pathlib import Path
for i in sys.argv[1:]:
    for k in ('A','B','N','C'):
        a,b=Path('raw')/i,Path(os.environ['MV41'])/i
        def rgb(p):return hashlib.sha256((p/(k+'.png')).read_bytes()).hexdigest()
        def val(p):return json.loads((p/('measure_'+k+'.json')).read_text())['means']
        print(i,k,'same_png',rgb(a)==rgb(b),'metric_deltas',{q:val(b)[q]-val(a)[q] for q in ['met3r','lpips']})
PY
