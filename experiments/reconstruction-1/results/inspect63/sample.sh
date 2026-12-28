#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
here63="$PWD"
cd ../chapter47
source plan.sh
export PYTHONPATH="$PWD/code:$PYTHONPATH" PRE="$PWD/raw" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1
cd "$here63"
export MV41="$PWD/diagnosis"
if [ "${1:-}" = queue ];then
  for x in $(seq 1 1300);do if grep -q FINAL_GS_DONE final.log;then break;fi;sleep 5;done
  grep -q FINAL_GS_DONE final.log
  shift
fi
python3 launch.py "$Z" sample.py "$@"
echo LOCAL_DONE
