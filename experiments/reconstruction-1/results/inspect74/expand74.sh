#!/bin/bash
# Execute from inspect72 after repeat74.sh. Uses cached G where available.
set -eo pipefail
cd "$(dirname "$0")"
exec 9>pilot.lock
flock 9
unset PILOT72
export PYTORCH_NVML_BASED_CUDA_CHECK=1
source ./env.sh
echo "START G26 $(date -u)"
nice -n 19 python3 launch.py "$Z" generate.py 0 26 G
gpu "$P" metrics.py 0 26 G
echo "DONE G26 $(date -u)"
