#!/usr/bin/env bash
set -e
source env.sh
export OMP_NUM_THREADS=2
for i in 0 1 2; do
  flock tmp/gpu.lock bash -c 'while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -gt 1200 ]; do sleep 20; done; python -u code/ch4/code/frontpoints_dev.py init "$1"' -- "$i"
done
echo done
