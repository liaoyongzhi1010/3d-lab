#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source ../inspect77/env.sh
export PYTHONPATH="$PWD/../inspect72:$PYTHONPATH" PYTORCH_NVML_BASED_CUDA_CHECK=1
if [[ "$1" != score ]]; then
  flock ../inspect72/pilot.lock nice -n 19 python3 ../inspect77/launch.py "$P" -B render82.py "$@"
fi
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$LAB/envs/metrics41:$PYTHONPATH"
scorer="$PWD/score82.py"
for path in . center; do
  (cd "$path"
   for item in plan.json gt; do
       if [[ ! -e "$item" ]]; then ln -s "$LAB/results/pilot-v1/report/inspect77/$item" "$item"; fi
   done
   nice -n 19 "$P" -B "$scorer" --once)
done
