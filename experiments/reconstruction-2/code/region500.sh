#!/usr/bin/env bash
set -e
source env.sh
set -uo pipefail
export LC_ALL=C OMP_NUM_THREADS=2
P=code/ch4/code
echo "26017c0d7350e7a0656e3a352a722a9a5f1ef0f551fad06d8793856ba4e8d40f  $P/region500.py" | sha256sum -c -
sha256sum code/ch4/configs/{pilot,opt,region500}.json
flock tmp/gpu.lock python -u "$P/region500.py" dev P
CUDA_VISIBLE_DEVICES="" python -u "$P/region500_metrics.py" dev V P
flock tmp/gpu.lock python -u "$P/region500.py" test B V P
CUDA_VISIBLE_DEVICES="" python -u "$P/region500_metrics.py" test B V P
echo "Verified all results"
