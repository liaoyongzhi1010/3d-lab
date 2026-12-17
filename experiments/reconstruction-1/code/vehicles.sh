#!/usr/bin/env bash
# Separate follow-up. Run after preparing the pilot data, with or without an existing scorer.
set -euo pipefail
umask 027
cd "$(dirname "$0")"
source ./env.sh
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
geom=$LAB/envs/geometry/bin/python
zero=$LAB/envs/zero/bin/python
log=$LAB/logs
"$geom" vehicles.py
"$zero" suite.py generate vehicles A B weak > "$log/vehicles-gen.log" 2>&1 &
gen=$!
"$geom" worker.py 0 1 vehicles A B weak > "$log/vehicles-mesh.log" 2>&1 &
mesh=$!
wait "$gen"
wait "$mesh"
"$geom" - <<'PY'
import time
from score import ROOT, score
from summarize import summarize
for p in sorted((ROOT/'vehicles').glob('*/*/*/fusion48/silhouettes.json')):
    if not (p.parent/'scores.json').exists():
        time.sleep(2)
        if not (p.parent/'scores.json').exists():
            score(p.parent)
summarize('vehicles',['A','B','weak'])
PY
echo COMPLETE
