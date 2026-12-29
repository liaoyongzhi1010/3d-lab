#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../inspect77/env.sh
export PYTHONPATH="$PWD/pkgs$1:$PWD/../inspect72:$PYTHONPATH"
export PYTORCH_NVML_BASED_CUDA_CHECK=1 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [[ "$1" = check ]]; then
  CUDA_VISIBLE_DEVICES="" "$P" -B run80.py check
elif [[ "$1" = score ]]; then
  export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$LAB/envs/metrics41:$PYTHONPATH"
  nice -n 18 "$P" -B score80.py
else
  case "$1" in geo|splat) ;; *) exit 1;; esac
  flock ../inspect72/pilot.lock nice -n 19 python3 ../inspect77/launch.py "$P" -B run80.py "$@"
fi
