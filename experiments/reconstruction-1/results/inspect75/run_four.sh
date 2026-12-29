#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
exec 9>../inspect72/pilot.lock
echo "QUEUED four $(date -u)"
flock 9
export PYTORCH_NVML_BASED_CUDA_CHECK=1
source ./env.sh
echo "START four $(date -u)"
nice -n 19 python3 launch.py "$Z" intervention75.py
gpu "$P" score75.py
echo "DONE four $(date -u)"
