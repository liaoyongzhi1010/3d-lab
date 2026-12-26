#!/usr/bin/env bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2
P=code/ch4/code
for c in open sofa; do python -u "$P/geo_tta.py" setup "$c"; done
for c in open sofa; do flock tmp/gpu.lock python -u "$P/geo_tta.py" fit "$c"; done
echo done
