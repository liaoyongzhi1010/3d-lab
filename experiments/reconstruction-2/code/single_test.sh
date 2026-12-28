#!/bin/bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
D=results/single15/reports
lock="$D/level.txt"
for n in $(seq 1 180);do
  if test -s "$D/held_dev_macro.csv" && test -s "$D/chosen.txt";then break;fi
  sleep 10
done
if ! test -f "$lock";then CUDA_VISIBLE_DEVICES="" python "$P/single_freeze.py";fi
level=$(cat "$lock")
for n in $(cat "$D/chosen.txt");do
  k=$(CUDA_VISIBLE_DEVICES="" python -c "import json;print(json.load(open('$D/scenes.json'))[$n]['scene'])")
  echo "Waiting on video $n $k"
  for j in $(seq 1 240);do
    if test -s "results/single15-frontpoints-v1/$k/video/complete.json";then break;fi
    sleep 10
  done
  CUDA_VISIBLE_DEVICES="" python -u "$P/single_fit.py" prepare test "$n"
  CUDA_VISIBLE_DEVICES="" python -u "$P/single_extra.py" separate "$n" "$level"
  flock tmp/gpu.lock python -u "$P/single_extra.py" run "$n" "$level"
done
CUDA_VISIBLE_DEVICES="" python -u "$P/single_score.py" test
