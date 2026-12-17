#!/usr/bin/env bash
# Run after rendering data, predicting coarse geometry and calibrating the radius.
set -euo pipefail
umask 027
cd "$(dirname "$0")"
source ./env.sh
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
geom=$LAB/envs/geometry/bin/python
zero=$LAB/envs/zero/bin/python
log=$LAB/logs
"$geom" select_radius.py
"$zero" suite.py generate validation A > "$log/synthA.log" 2>&1
"$zero" suite.py generate evaluation A >> "$log/synthA.log" 2>&1 &
a_pid=$!
"$zero" suite.py generate validation B C shift weak strong shared > "$log/synthB.log" 2>&1 &
b_pid=$!
"$geom" worker.py 0 1 validation A B C shift weak strong shared > "$log/worker.log" 2>&1 &
val_pid=$!
"$geom" worker.py 0 1 evaluation A > "$log/workE.log" 2>&1 &
eval_pid=$!
"$geom" score.py --watch > "$log/testscore.log" 2>&1 &
scorer_pid=$!
wait "$a_pid"
wait "$b_pid"
wait "$val_pid"
wait "$eval_pid"
bash finish.sh
wait "$scorer_pid"
