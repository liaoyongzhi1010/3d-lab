#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ../env.sh
export PYTHONPATH="$PWD/../../inspect72:$PYTHONPATH" PYTORCH_NVML_BASED_CUDA_CHECK=1
"$P" -B infer77.py check
"$P" -B backend77.py
# Same field renderer and scoring script as on the original 26 objects.
cp ../pilot.py ../score77.py .
nice -n 19 "$P" -B prepare.py
flock ../../inspect72/pilot.lock nice -n 19 python3 ../launch.py "$P" -B pilot.py
export PYTHONPATH="$LAB/envs/metrics41:$PYTHONPATH"
CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" -B score77.py --once
test "$(find novel -name metrics.json | wc -l)" = 6
echo FIELDS_COMPLETE
