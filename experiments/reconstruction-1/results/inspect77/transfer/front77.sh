#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
transfer=$PWD
report=$(cd ../.. && pwd)
export DEST47="$transfer/bases"
source "$report/chapter47/plan.sh"
export PYTHONPATH="$PWD/code:$report/inspect72:$report:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 MAX_JOBS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1
cd "$transfer"
exec 9>"$report/inspect72/pilot.lock"
flock 9
nice -n 19 python3 "$report/inspect72/guard.py" "$P" -B front77.py "$@"
