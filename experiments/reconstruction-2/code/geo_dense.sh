#!/usr/bin/env bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2
for c in open sofa; do
  flock tmp/gpu.lock python -u code/ch4/code/geo_dense.py seed "$c"
  for variant in dense direct direct_dense; do
    flock tmp/gpu.lock python -u code/ch4/code/geo_dense.py fit "$c" "$variant"
  done
done
echo done
