#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code/final_tracks.py
D=results/single15/reports
if [ ! -f "$D/ready" ]; then
  CUDA_VISIBLE_DEVICES="" python -u "$P" prep
  touch "$D/ready"
fi
for n in $(seq 0 15); do
  if [ -s "$D/chosen.txt" ]; then break;fi
  flock tmp/gpu.lock python -u "$P" init "$n"
  CUDA_VISIBLE_DEVICES="" python -u "$P" mask "$n"
  CUDA_VISIBLE_DEVICES="" python -u "$P" select "$((n+1))"
done
cat "$D/chosen.txt"
