#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/setup.sh"
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
cpu(){ CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" "$@"; }
gpu(){ nice -n 18 python3 guard.py "$@"; }
warm(){ nice -n 18 python3 launch.py "$Z" warm.py "$@"; }
grep -q PREPARED more2.log
cpu variants.py first repeat
warm FKJ first repeat
gpu "$P" evaluate.py first repeat
gpu "$P" expand.py depth
warm A counts scans
cpu variants.py counts scans
warm FKJ counts scans
gpu "$P" evaluate.py counts scans
echo FINISHED61
