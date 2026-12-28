#!/bin/bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=2 LC_ALL=C
P=code/ch4/code
for n in 4 8 0 1 3 5 7;do
  flock tmp/gpu.lock python -u "$P/single_key.py" dev "$n"
done
export CUDA_VISIBLE_DEVICES=""
python "$P/single_preview.py" key_dev.jpg A KBase_60 KVideo_60 KBand_60 KHalf_60 GT
python "$P/single_score.py" dev 0,1,3,4,5,7,8 detail D_60 B_32 KBase_60 KVideo_60 KBand_60 KHalf_60
