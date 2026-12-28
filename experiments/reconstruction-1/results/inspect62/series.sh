#!/bin/bash
set -eo pipefail
first="X214 H17 H07 H02 X212 X162 G09 X106 X082 N24 R00 X210"
extra="H19 H20 X216 X217 X211 X206 X174 G06 G08 N05 N30 N18 N04 N10 N12 N01 H04 H14 N03 X080 N15 H15 H08 T10 R09 R12 R05 R03"
ready(){
  for i in "$@"; do test -s "cases/$i/robust.json" || return 1;done
}
wait_file(){
  for count in $(seq 1 900); do
    if grep -q "$2" "$1";then return 0;fi
    if grep -qE '^Traceback|^RuntimeError|^ValueError|^AttributeError|^TypeError' "$1";then return 1;fi
    sleep 8
  done
  return 75
}
wait_file pending.log GAUSS_DONE
echo FIRST_DONE
(source env.sh; nice -n 19 /home/3d-lab/envs/geometry/bin/python -uB consume2.py > consume2.log 2>&1) &
worker=$!
bash experiment.sh $extra
wait "$worker"
wait_file consume.log COMPLETED
ready $first $extra
bash score.sh $first $extra
echo SERIES_DONE
