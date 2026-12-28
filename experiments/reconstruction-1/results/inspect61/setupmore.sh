#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/setup.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cpu(){ CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" "$@"; }
gpu(){ nice -n 18 python3 guard.py "$@"; }
cpu expand.py prepare
cpu expand.py truth
echo PREPARED
