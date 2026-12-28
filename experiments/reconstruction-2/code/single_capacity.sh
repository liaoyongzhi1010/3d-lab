#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code
Q=results/single15/reports
for n in $(cat "$Q/chosen.txt");do
  k=$(CUDA_VISIBLE_DEVICES="" python -c "import json;print(json.load(open('$Q/scenes.json'))[$n]['scene'])")
  echo "Capacity $k"
  for i in $(seq 1 240);do
    if test -s "results/single15/$k/single/NoColor_$(cat $Q/level.txt)/stats.json";then break;fi
    sleep 10
  done
  flock tmp/gpu.lock python -u "$P/single_capacity.py" "$n"
done
while ! test -s "$Q/held_test_deltas.csv";do sleep 5;done
CUDA_VISIBLE_DEVICES="" python -u "$P/single_capacity_score.py"
