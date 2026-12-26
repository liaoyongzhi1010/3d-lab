#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd /home/3d-lab/chapter3
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$LAB/envs/metrics41:$LAB/repos/met3r:$LAB/repos/FeatUp:$LAB/envs/depth35:$LAB/repos/ml-sharp/src:${PYTHONPATH:-}"
P=$LAB/envs/geometry/bin/python
Z=$LAB/envs/zero/bin/python
export PREV=$LAB/results/pilot-v1/report/final42 OLD=$LAB/results/pilot-v1/report/paired43
export HIST=$LAB/results/pilot-v1/report/contour46
cd "$here"
export MV41=${DEST47:-"$here/raw"}
mkdir -p "$MV41"
dev="H05 X082 X214 H19 N24 X080 X106 N18 X212 X206 H01 H13 H14 H15"
scans="X210 X211 X216 X217 X162 X174"
synth="N04 N10 N12 N15 H02 H04"
extra="$scans $synth"
repeat="H05s123 H05s2026 H14s123 H14s2026 T10 T10s2718"
export DEV47="$dev" ADD47="$extra" REP47="$repeat"
