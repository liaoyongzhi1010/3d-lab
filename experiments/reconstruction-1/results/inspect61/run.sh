#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/setup.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cpu(){ CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" "$@"; }
gpu(){ nice -n 18 python3 guard.py "$@"; }
cpu stage.py
for batch in first repeat;do
 if [ "$batch" = repeat ];then gpu "$Z" generate.py "$batch" A;fi
 cpu control.py "$batch"
 gpu "$Z" generate.py "$batch" FK
 echo "DONE generation $batch"
done
echo GENERATED61
