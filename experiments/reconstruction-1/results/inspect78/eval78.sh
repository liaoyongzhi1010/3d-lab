#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env78.sh
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$LAB/envs/metrics41:$PYTHONPATH"
for part in . transfer side; do
  mkdir -p "$part"
  for f in plan.json gt;do
    test -e "$part/$f" || ln -s "$HERE78/../inspect77/$part/$f" "$part/$f"
  done
  (cd "$part" && nice -n 19 "$P" -B "$HERE78"/../inspect77/score77.py "$@") &
done
wait
