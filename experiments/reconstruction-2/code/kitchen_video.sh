#!/usr/bin/env bash
# Run from the dedicated chapter root.
set -e
source env.sh
set -uo pipefail
export LC_ALL=C
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
df -h .
p=code/ch4/code/kitchen20.py
flock tmp/gpu.lock python -u "$p" render
flock tmp/gpu.lock envs/video/bin/python -u "$p" video
