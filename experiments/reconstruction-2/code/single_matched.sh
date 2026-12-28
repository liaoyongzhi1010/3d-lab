#!/bin/bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=2 LC_ALL=C
P=code/ch4/code/single_matched.py
Q=results/single15/reports
if ! test -s "$Q/matched_lock.json";then CUDA_VISIBLE_DEVICES="" python "$P" lock;fi
for n in $(cat "$Q/chosen.txt");do
  k=$(CUDA_VISIBLE_DEVICES="" python -c "import json;print(json.load(open('$Q/scenes.json'))[$n]['scene'])")
  while ! test -s "results/single15/$k/single/KHalf_60/stats.json";do sleep 10;done
  flock tmp/gpu.lock python -u "$P" "$n"
done
while ! test -s "$Q/held_key_deltas.csv";do sleep 10;done
CUDA_VISIBLE_DEVICES="" python -u "$P" score
