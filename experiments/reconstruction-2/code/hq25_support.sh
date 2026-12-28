#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
P=code/ch4/code
J=results/hq25
CUDA_VISIBLE_DEVICES="" python -u $P/hq25_support.py prepare
while ! test -s "$J/01a628e2c509b823/video/complete.json";do sleep 15;done
for n in 38 123;do
  while test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 20500;do sleep 20;done
  flock tmp/gpu.lock envs/video/bin/python -u "$P/hq25_support.py" generate "$n"
  CUDA_VISIBLE_DEVICES="" python -u "$P/hq25_support.py" score "$n"
done
