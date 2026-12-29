#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env78.sh
flock ../inspect72/pilot.lock nice -n 19 python3 ../inspect77/launch.py "$P" -B complete78.py
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$LAB/envs/metrics41:$PYTHONPATH"
for part in . transfer side; do
 (cd "conditioned/$part" && nice -n 19 "$P" -B "$HERE78/../inspect77/score77.py" --once) &
done
wait
echo DONE_FULL
