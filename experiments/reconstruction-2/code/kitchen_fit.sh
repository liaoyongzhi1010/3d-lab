#!/usr/bin/env bash
set -e
source env.sh
set -uo pipefail
export LC_ALL=C
p=code/ch4/code
d=results/kitchen20-v1/21e794f71e31becb
python -u "$p/kitchen_local.py" masks
test -s "$d/video/complete.json"
flock tmp/gpu.lock python -u "$p/kitchen_local.py" fit
