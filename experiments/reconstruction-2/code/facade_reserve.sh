#!/bin/bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code
for n in 7 8;do
  flock tmp/gpu.lock envs/video/bin/python -u "$P/facade_data.py" video "$n"
  CUDA_VISIBLE_DEVICES="" python "$P/facade_fit.py" flow "$n"
  bash "$P/facade_points.sh" "$n"
done
