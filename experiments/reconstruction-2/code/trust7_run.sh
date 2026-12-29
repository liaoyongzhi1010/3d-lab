#!/usr/bin/env bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 WIDTH_PROTOCOL=padded
P=code/ch4/code
quality(){
    export PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages:$R/envs/priqa/packages:$R/code/priqa/PR-IQA:$R/code/priqa/vggt:$R/code/priqa/loftup"
    export HF_HUB_OFFLINE=1
    for step in partial score; do
        flock tmp/gpu.lock nice -n 15 python -u "$P/trust7_iqa.py" "$step"
    done
}
case "$1" in
  quality) quality ;;
  all)
    (quality)
    for part in freeze score tracks extra tracks_eval report recall preflight; do
        CUDA_VISIBLE_DEVICES="" python -u "$P/trust7_$part.py"
    done ;;
  freeze|score|tracks|extra|tracks_eval|report|preflight|recall) CUDA_VISIBLE_DEVICES="" python -u "$P/trust7_$1.py" ;;
  *) echo "usage: $0 {quality|freeze|score|tracks|extra|tracks_eval|report|preflight|recall|all}" >&2; exit 2 ;;
esac
