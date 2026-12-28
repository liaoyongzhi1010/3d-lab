#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3 WIDTH_PROTOCOL=padded
P=code/ch4/code
F=$P/key20_fresh.py
D=results/key20
test -f tmp/sweep_engine.py
if ! test -e $D/structure.json;then CUDA_VISIBLE_DEVICES="" python "$F" freeze;fi
flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$F" points
for k in $(python "$F" list);do
  dir=$D/$k/sweep/video
  if ! test -s "$dir/complete.json";then
    test ! -e "$dir/raw.npy"
    echo "VIDEO $k $(date -u)"
    while test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -lt 21000;do sleep 15;done
    flock tmp/gpu.lock env PYTHONPATH="$R/tmp:$R/$P" envs/video/bin/python -u "$F" video "$k"
  fi
  flock tmp/gpu.lock envs/flash/bin/python -u "$F" fit "$k"
done
