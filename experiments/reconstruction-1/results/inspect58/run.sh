#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c frozen.sha256
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" gate.py
nice -n 18 python3 idle.py "$Z" infer.py
nice -n 18 python3 idle.py "$P" measure.py
echo DONE58
