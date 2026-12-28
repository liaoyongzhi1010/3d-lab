#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2
Q=results/single15/reports
P=code/ch4/code/single_target.py
if ! test -s "$Q/target_lock.json";then CUDA_VISIBLE_DEVICES="" python "$P" lock;fi
flock tmp/gpu.lock bash -ec 'for i in 0 1 3 4 5 7 8;do python -u code/ch4/code/single_target.py dev "$i";done'
CUDA_VISIBLE_DEVICES="" python code/ch4/code/single_score.py dev 0,1,3,4,5,7,8 keytarget KTarget_60
for n in $(cat "$Q/chosen.txt");do
 k=$(CUDA_VISIBLE_DEVICES="" python -c "import json;print(json.load(open('$Q/scenes.json'))[$n]['scene'])")
 while ! test -s "results/single15/$k/single/KHalf_60/stats.json";do sleep 12;done
 flock tmp/gpu.lock python -u "$P" test "$n"
done
while ! test -s "$Q/held_key_deltas.csv";do sleep 15;done
CUDA_VISIBLE_DEVICES="" python "$P" score
