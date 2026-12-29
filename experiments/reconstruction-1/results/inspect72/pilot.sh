#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
exec 9>pilot.lock
flock -n 9 || exit 0
export PYTORCH_NVML_BASED_CUDA_CHECK=1 PILOT72=1
source ./env.sh
echo "START $(date -u)"
nice -n 19 python3 launch.py "$Z" generate.py 0 6 PB
gpu "$P" metrics.py 0 6 PB
echo "DONE $(date -u)"
