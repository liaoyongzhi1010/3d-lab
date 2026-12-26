#!/usr/bin/env bash
set -e
source env.sh
export OMP_NUM_THREADS=2
export LC_ALL=C
P=code/ch4/code
flock tmp/gpu.lock envs/video/bin/python -u "$P/frontpoints_dev.py" video 1
flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$P/frontpoints_open.py" points
flock tmp/gpu.lock envs/video/bin/python -u "$P/frontpoints_open.py" video
python -u "$P/frontpoints_open.py" audit
echo done
