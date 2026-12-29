#!/bin/bash
# The last ablation runs serially after the first two, behind the same GPU guard.
set -eo pipefail
cd "$(dirname "$0")"
exec 9>pilot.lock
flock 9
export PYTORCH_NVML_BASED_CUDA_CHECK=1 PILOT72=1
source ./env.sh
test "$(find runs -name 'score_[BPU].json' | wc -l)" = 18
nice -n 19 python3 launch.py "$Z" generate.py 0 6 G
gpu "$P" metrics.py 0 6 G
echo "DONE $(date -u)"
