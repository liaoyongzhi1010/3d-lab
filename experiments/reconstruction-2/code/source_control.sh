#!/usr/bin/env bash
set -e
source env.sh
set -uo pipefail
export OMP_NUM_THREADS=2 LC_ALL=C
P=code/ch4/code
# Fixed 12 scenes. Primary R vs A. S and T isolate source and frozen multiview information.
# L changes only the target relative to R. All groups have 120 updates.
sha256sum "$P/source_control.py" "$P/source_control_metrics.py" code/ch4/configs/{pilot,opt}.json
flock tmp/gpu.lock python -u "$P/source_control.py" test S T L R
CUDA_VISIBLE_DEVICES="" python -u "$P/source_control_metrics.py" test S T L R
echo "All matched controls checked"
