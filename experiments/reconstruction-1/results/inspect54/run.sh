#!/usr/bin/env bash
set -eo pipefail
cd /home/3d-lab/results/pilot-v1/report/chapter47
source plan.sh
export PRE="$PWD/raw" PYTHONPATH="$PWD/code:$PYTHONPATH" OMP_NUM_THREADS=1
cd ../inspect54
nice -n 16 python3 idle.py "$P" probe.py

CUDA_VISIBLE_DEVICES="" nice -n 16 "$P" targets.py
