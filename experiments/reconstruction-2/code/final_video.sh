#!/bin/bash
set -eo pipefail
source env.sh
P=code/ch4/code/final_video.py
export OMP_NUM_THREADS=3 LC_ALL=C
list=results/single15/reports/chosen.txt
while ! test -s "$list";do sleep 10;done
test "$(wc -w < "$list")" = 10
for n in $(cat "$list"); do
  echo "Condition $n $(date -u)"
  flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$P" points "$n"
  flock tmp/gpu.lock envs/video/bin/python -u "$P" video "$n"
done
