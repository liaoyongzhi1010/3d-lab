#!/usr/bin/env bash
set -e
source env.sh
export OMP_NUM_THREADS=2
export LC_ALL=C
for c in hard kitchen hall sofa; do
  echo "$c starting $(date -u)"
  flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u code/ch4/code/frontpoints.py "$c" points
  flock tmp/gpu.lock envs/video/bin/python -u code/ch4/code/frontpoints.py "$c" video
done
echo done
