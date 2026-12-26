#!/usr/bin/env bash
set -eo pipefail
cd /home/3d-lab/results/pilot-v1/report/chapter47
source plan.sh
export PRE="$PWD/raw" PYTHONPATH="$PWD/code:$PYTHONPATH" CUDA_VISIBLE_DEVICES=""
cd ../inspect53
nice -n 16 "$P" inspect_depth.py
