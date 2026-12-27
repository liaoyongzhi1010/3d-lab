#!/bin/bash
set -e
source env.sh
P=code/ch4/code/facade_points.py
export OMP_NUM_THREADS=3 LC_ALL=C
for n in "$@"; do
  flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$P" points "$n"
  flock tmp/gpu.lock envs/video/bin/python -u "$P" video "$n"
done
