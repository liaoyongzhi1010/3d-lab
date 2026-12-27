#!/usr/bin/env bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2
set -uo pipefail
P=code/ch4/code
if [ "$#" -eq 0 ]; then set -- 100 500 1000 2000; fi
for step in "$@"; do
  for c in open sofa; do
    for group in B C D; do
      flock tmp/gpu.lock python -u "$P/rgb_percept.py" "$c" "$group" "$step"
    done
  done
  CUDA_VISIBLE_DEVICES="" python -u "$P/rgb_percept_metrics.py" "$step"
  CUDA_VISIBLE_DEVICES="" python -u "$P/rgb_percept_panels.py" "$step"
  echo "Stage $step complete"
done
echo "Training complete"
