#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/setup.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cpu(){ CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" "$@"; }
gpu(){ nice -n 18 python3 guard.py "$@"; }
grep -q '^PREPARED$' setupmore.log
cpu variants.py first repeat
for j in $(seq 1 350);do
 if grep -q '^SCORED61$' score.log;then break; fi
 sleep 4
done
grep -q '^SCORED61$' score.log
gpu "$P" expand.py depth
gpu "$Z" extra.py A counts scans
cpu variants.py counts scans
gpu "$Z" extra.py FKJ counts scans first repeat
gpu "$P" evaluate.py counts scans first repeat
echo FINISHED61
