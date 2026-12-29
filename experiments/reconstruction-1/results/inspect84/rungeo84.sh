#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
if (( $# == 0 )); then
  echo "Usage: bash rungeo84.sh H05-123-O [H05-42-O ...]" >&2
  exit 2
fi
source ../inspect77/env.sh
export PYTORCH_NVML_BASED_CUDA_CHECK=1 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.6
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
stage="${GEO84_STAGE:-all}"
case "$stage" in all|mask|reconstruct|score) ;; *) exit 2;; esac
exec 8>.geo84.lock
flock 8
if [[ "$stage" == all || "$stage" == mask ]]; then
  CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" -B geo84.py mask "$@"
fi
if [[ "$stage" == all || "$stage" == reconstruct ]]; then
  PYTHONPATH="$PWD/../inspect80/pkgsgeo:$PWD/../inspect72:$PYTHONPATH" \
    flock ../inspect72/pilot.lock nice -n 19 python3 ../inspect77/launch.py "$P" -B geo84.py reconstruct "$@"
fi
if [[ "$stage" == all || "$stage" == score ]]; then
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$LAB/envs/metrics41:$PWD/../inspect72:$PYTHONPATH" \
    nice -n 19 "$P" -B geo84.py score "$@"
fi
