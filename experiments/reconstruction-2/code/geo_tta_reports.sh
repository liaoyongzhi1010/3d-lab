#!/usr/bin/env bash
set -e
source env.sh
export OMP_NUM_THREADS=2
P=code/ch4/code
for c in open sofa; do flock tmp/gpu.lock python -u "$P/geo_tta_control.py" "$c"; done
python "$P/geo_tta_metrics.py"
python "$P/geo_tta_panels.py"
echo done
