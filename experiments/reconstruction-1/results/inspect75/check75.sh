#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
exec 9>../inspect72/pilot.lock
flock 9
export PYTORCH_NVML_BASED_CUDA_CHECK=1
source ./env.sh
echo "START check $(date -u)"
nice -n 19 python3 launch.py "$Z" check75.py
echo "DONE check $(date -u)"
