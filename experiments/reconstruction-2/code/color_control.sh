#!/usr/bin/env bash
set -e
source env.sh
export OMP_NUM_THREADS=2 LC_ALL=C
P=code/ch4/code
flock tmp/gpu.lock python -u "$P/color_control.py" dev S T L R
CUDA_VISIBLE_DEVICES="" COLOR_ONLY=1 python -u "$P/control_score.py" validation S T L R
