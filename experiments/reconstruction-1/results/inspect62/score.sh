#!/bin/bash
set -eo pipefail
where="$(cd "$(dirname "$0")" && pwd)"
cd ../chapter47
source plan.sh
cd "$where"
export PYTHONPATH="$PWD/../chapter47/code:$PYTHONPATH" MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
export TORCH_EXTENSIONS_DIR="$LAB/cache/extensions"
nice -n 19 python3 guard.py "$P" evaluate62.py "$@"
echo SCORE_DONE
