#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
D=results/detail20
F=$P/detail20_run.py
test -s "$D/choices.json"
test -s tmp/sweep_engine.py
flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$F" points
for k in $(python "$F" list);do
 dir=$D/$k/sweep/video
 if ! test -s "$dir/complete.json";then
    test ! -e "$dir/raw.npy"
    echo "VIDEO $k $(date -u)"
    while test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -lt 21000;do sleep 15;done
    flock tmp/gpu.lock env PYTHONPATH="$R/tmp:$R/$P" envs/video/bin/python -u "$F" video "$k"
 fi
 flock tmp/gpu.lock python -u "$F" fit "$k"
 echo "Fitted $k $(date -u)"
done
