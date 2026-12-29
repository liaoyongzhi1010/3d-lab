#!/bin/bash
set -eu
export LD_LIBRARY_PATH="/home/3d-lab/envs/sys/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
cd "$(dirname "$0")"
exec 9>mono.lock
flock -n 9 || exit 0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TORCH_HOME="$PWD/torch" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MOGE="${MOGE:-/home/3d-lab/chapter3/models/moge-vitl/model.pt}"
export PYTORCH_NVML_BASED_CUDA_CHECK=1
bin=/home/3d-lab/chapter3/sam3d-69/venv/bin/python
if python3 -c 'import guard,sys;sys.exit(int(bool(guard.unsafe())))'; then
  timeout 140 nice -n 19 python3 launch.py "$bin" mono.py cuda && exit 0
fi
export CUDA_VISIBLE_DEVICES=""
nice -n 19 "$bin" mono.py cpu
