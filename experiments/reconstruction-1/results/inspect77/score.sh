#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
export PYTHONPATH="$LAB/envs/metrics41:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=""
nice -n 19 "$P" -B score77.py "$@"
