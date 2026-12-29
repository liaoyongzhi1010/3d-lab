#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
root="$PWD"
source ../inspect75/env.sh
cd "$root"
export PYTHONPATH="$PWD/../inspect75:$PYTHONPATH" PYTORCH_NVML_BASED_CUDA_CHECK=1
exec 9>../inspect72/pilot.lock
flock 9
echo "START $(date -u)"
nice -n 19 python3 ../inspect75/launch.py "$Z" -B gen83.py "$@"
echo "END $(date -u)"
