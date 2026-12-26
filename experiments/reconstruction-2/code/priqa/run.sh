#!/usr/bin/env bash
set -e
source env.sh
export PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages:$R/envs/priqa/packages:$R/code/priqa/PR-IQA:$R/code/priqa/vggt:$R/code/priqa/loftup"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1

exec 9>tmp/gpu.lock
flock 9
for stage in "${@}"; do
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -gt 1200 ]; do sleep 20; done
  python -u code/ch4/code/priqa/score.py "$stage"
done
