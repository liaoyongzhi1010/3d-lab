#!/usr/bin/env bash
# From the dedicated chapter directory with env.sh sourced.
set -euo pipefail
k=$1
p=code/ch4/code
d=results/re10k-pilot-01/$k
export LC_ALL=C
nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv
df -h .
if [[ ! -f "$d/A.json" ]]; then
    flock tmp/gpu.lock python -u "$p/initialize.py" "$k"
fi
if [[ ! -f "$d/video/complete.json" ]]; then
    flock tmp/gpu.lock envs/video/bin/python -u "$p/video.py" "$k"
fi
if [[ ! -f "$d/gates/timing.json" ]]; then
    python -u "$p/gate.py" "$k"
fi
if python -c 'import json,sys;sys.exit(sys.argv[1] not in {s[0] for s in json.load(open("code/ch4/configs/pilot.json"))["validation"]})' "$k"; then
    python -u "$p/validate.py" "$k"
fi
flock tmp/gpu.lock python -u "$p/optimize.py" "$k"
CUDA_VISIBLE_DEVICES="" python -u "$p/score.py" "$k" A B C D fixed_source fixed_neighbor
cat "$d/means.csv"
