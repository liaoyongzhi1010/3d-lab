#!/usr/bin/env bash
set -e
source env.sh
set -uo pipefail
export LC_ALL=C
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
df -h .
p=code/ch4/code/kitchen_soft.py
python -u "$p" condition
flock tmp/gpu.lock envs/video/bin/python -u "$p" generate
