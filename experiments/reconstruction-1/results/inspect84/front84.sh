#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
here84=$PWD
source ../inspect75/env.sh
cd "$here84"
export PYTHONPATH="$PWD/../inspect75:$PYTHONPATH" PYTORCH_NVML_BASED_CUDA_CHECK=1
exec 9>../inspect72/pilot.lock
flock 9
for tag in "$@"; do
   echo "START $tag $(date -u)"
   nice -n 19 python3 ../inspect75/guard.py "$P" -B front84.py "$tag"
done
echo FINISHED
