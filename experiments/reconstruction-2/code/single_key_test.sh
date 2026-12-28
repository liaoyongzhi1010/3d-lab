#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code
Q=results/single15/reports
if ! test -f "$Q/key_lock.json";then
  CUDA_VISIBLE_DEVICES="" python -c 'import sys;sys.path.insert(0,"code/ch4/code");import single_key as k, json;assert not (k.f.root/"data/evaluation/single15").exists();(k.rep/"key_lock.json").open("x").write(json.dumps(dict(spec=k.spec(),groups=k.variants,main="KHalf",evaluation="Supplementary, all scenes; D supervision throughout. KBase controls geometry, KVideo and KBand bound the colour correction."),indent=2)+"\n")'
fi
for n in $(cat "$Q/chosen.txt");do
  k=$(CUDA_VISIBLE_DEVICES="" python -c "import json;print(json.load(open('$Q/scenes.json'))[$n]['scene'])")
  echo "Key $k"
  while ! test -f "results/single15/$k/single/NoColor_60/stats.json";do sleep 10;done
  flock tmp/gpu.lock python -u "$P/single_key.py" test "$n"
done
while ! test -s "$Q/held_test_deltas.csv";do sleep 12;done
CUDA_VISIBLE_DEVICES="" python -u "$P/single_key_review.py"
CUDA_VISIBLE_DEVICES="" python -u "$P/single_plate.py" all KHalf
