#!/bin/bash
set -eo pipefail
source env.sh
P=code/ch4/code/single_fit.py
export LC_ALL=C OMP_NUM_THREADS=3
for n in 4 0 1 3 5 7 8;do
  CUDA_VISIBLE_DEVICES="" python -u "$P" prepare dev "$n"
  flock tmp/gpu.lock python -u "$P" fit dev "$n" D_12 D_32 D_60 Prior_32 B_32
done
