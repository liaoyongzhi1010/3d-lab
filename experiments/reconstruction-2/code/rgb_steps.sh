#!/usr/bin/env bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2
set -uo pipefail
for step in 500 1000 2000; do
  for c in sofa open; do
    flock tmp/gpu.lock python -u code/ch4/code/rgb_percept.py "$c" B "$step"
  done
  echo "L1+SSIM $step complete"
done
