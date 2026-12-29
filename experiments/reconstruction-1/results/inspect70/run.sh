#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
exec 9>lab70.lock
flock -n 9 || exit 0
source ./env.sh
export PYTORCH_NVML_BASED_CUDA_CHECK=1
export MAX_JOBS=1
nice -n 19 python3 launch.py "$P" predict.py
test "$(find data -name 'meta.json' | wc -l)" = 26
