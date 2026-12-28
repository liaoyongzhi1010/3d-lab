#!/bin/bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
RPT=results/single15/review
review() { CUDA_VISIBLE_DEVICES="" python -u "$P/freq_review.py" "$1"; }
test -s "$RPT/cameras.json" || review select
for run in $(seq 1 180); do
  if grep -q DONE logs/freq_dev.log && grep -q DONE logs/freq_maps.log; then break; fi
  sleep 5
done
grep -q DONE logs/freq_dev.log && grep -q DONE logs/freq_maps.log || exit 2
test -s "$RPT/held_dev_macro.csv" || review dev
test -s "$RPT/lock.json" || review lock
tags=$(python -c "import json;print(' '.join(json.load(open('$RPT/lock.json'))['groups']))")
flock tmp/gpu.lock python -u "$P/freq_fit.py" fit test $tags
flock tmp/gpu.lock python -u "$P/freq_review.py" render
review decode
review outer
review recheck
echo DONE
