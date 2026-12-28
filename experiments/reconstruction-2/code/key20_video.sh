#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code
test "$(grep -c 'quiet=quiet+1 if free>=25500 and util<85 else 0' "$P/final_video.py")" = 1
sed 's/quiet=quiet+1 if free>=25500 and util<85 else 0/quiet=quiet+1 if free>=21000 else 0/' "$P/final_video.py" > tmp/sweep_engine.py
for split in "$@";do
  flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$P/key20_video.py" points "$split"
  for k in $(python "$P/key20_video.py" list "$split");do
    dir=results/key20/$k/sweep/video
    if test -s "$dir/complete.json";then continue;fi
    test ! -e "$dir/raw.npy"
    echo "VIDEO $k $(date -u)"
    while test "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)" -lt 21000;do sleep 12;done
    flock tmp/gpu.lock env PYTHONPATH="$R/tmp:$R/$P" envs/video/bin/python -u "$P/key20_video.py" video "$split" "$k"
  done
done
