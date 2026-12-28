#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code
D=results/key20
for split in "$@";do
  for k in $(python "$P/key20_video.py" list "$split");do
    while ! test -s "$D/$k/sweep/video/complete.json";do sleep 2;done
    flock tmp/gpu.lock python -u "$P/key20_sweep.py" "$split" "$k"
  done
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$P" python -u -c "from key20_score import score,anchors0;from key20_sweep import groups;score('$split'=='test',anchors0+groups,'sweep_$split')"
done
