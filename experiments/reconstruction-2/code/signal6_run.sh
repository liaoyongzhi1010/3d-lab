#!/usr/bin/env bash
# In the isolated A6000 chapter 4 directory, reusing focus4 + axis5 caches.
set -eo pipefail
source env.sh
export LC_ALL=C WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
P=code/ch4/code
cpu(){ CUDA_VISIBLE_DEVICES="" python -u "$@"; }
gpu(){ flock tmp/gpu.lock nice -n 15 python -u "$@"; }
cpu "$P/signal6_maps.py"
gpu "$P/signal6_fit.py" Equal Both Photo Flow Edge
cpu "$P/signal6_score.py" calibration
cpu "$P/signal6_score.py" pilot W Equal Both F4Uniform512 F4Complete
cpu "$P/signal6_score.py" fixed Edge Photo Flow
cpu "$P/signal6_fig.py" first
run_groups(){
    local name="$1"
    shift
    gpu "$P/signal6_fit.py" "$@"
    cpu "$P/signal6_score.py" "$name" "$@"
}
run_groups grow Equal_Grow Both_Grow Equal_Seed Both_Seed Both_Seed_Grow Equal_Seed_Grow
cpu "$P/signal6_fig.py" second W,Equal,Equal_Grow,Equal_Seed,Equal_Seed_Grow,GT Flash3D,等权优化,动态增密与剪枝,深度补点,补点和动态增密,同机位实拍
run_groups rim Keep Rim RimFlat Rim_Seed Rim_Seed_Grow
run_groups detail Equal_Detail Equal_Detail_Grow Rim_Detail Rim_Detail_Grow
run_groups long Equal_Long Rim_Long Rim_Detail_Grow_Long
run_groups factor Rim_Grow
cpu "$P/signal6_review.py" long
python "$P/signal6_audit.py" results/signal6
