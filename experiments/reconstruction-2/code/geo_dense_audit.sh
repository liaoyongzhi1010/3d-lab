#!/usr/bin/env bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2
for c in open sofa; do
    flock tmp/gpu.lock python -u code/ch4/code/geo_dense_all24.py "$c"
done
python code/ch4/code/geo_dense_metrics.py
python code/ch4/code/geo_dense_panels.py
echo done
