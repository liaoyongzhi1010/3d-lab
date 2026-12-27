#!/bin/bash
set -e
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code/facade_data.py
if [ "$1" = extra ]; then
  CUDA_VISIBLE_DEVICES="" python -u "$P" prep
  for n in 3 4 5 6 7 8; do
    flock tmp/gpu.lock python -u "$P" init "$n"
    CUDA_VISIBLE_DEVICES="" python -u "$P" mask "$n"
  done
  CUDA_VISIBLE_DEVICES="" python -u code/ch4/code/facade_select.py
elif [ "$1" = more ]; then
  for n in $(cat results/facade15/reports/selected.txt); do
    flock tmp/gpu.lock envs/video/bin/python -u "$P" video "$n"
  done
elif [ "$1" = init ]; then
  CUDA_VISIBLE_DEVICES="" python -u "$P" prep0
  for n in 0 1 2; do
    flock tmp/gpu.lock python -u "$P" init "$n"
    CUDA_VISIBLE_DEVICES="" python -u "$P" mask "$n"
  done
elif [ "$1" = video ]; then
  for n in 0 1 2; do
    flock tmp/gpu.lock envs/video/bin/python -u "$P" video "$n"
  done
fi
