#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source setup.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_NVML_BASED_CUDA_CHECK=1 PYTHONUNBUFFERED=1
if [ "$1" = prepare ]; then CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" pixel.py prepare;exit;fi
if [ "$1" = queued ];then
  for x in $(seq 1 1000);do
    if grep -q SERIES_DONE ../inspect62/series.log;then break;fi
    sleep 10
  done
  grep -q SERIES_DONE ../inspect62/series.log
fi
nice -n 19 python3 launch.py "$Z" pixel.py sample
nice -n 19 python3 guard.py "$P" pixel.py score
echo PIXEL_DONE
