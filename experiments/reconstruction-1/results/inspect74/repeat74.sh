#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
exec 9>pilot.lock
flock -n 9 || exit 0
export PYTORCH_NVML_BASED_CUDA_CHECK=1 PILOT72=1
source ./env.sh
for arm in G U; do
    echo "START $arm $(date -u)"
    nice -n 19 python3 launch.py "$Z" generate.py 6 18 "$arm"
    gpu "$P" metrics.py 6 18 "$arm"
    echo "DONE $arm $(date -u)"
done
