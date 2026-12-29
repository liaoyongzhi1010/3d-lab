#!/usr/bin/env bash
# From the chapter root: bash code/ch4/code/choice_extend_hq.sh all [n ...]
# Use render, video or post separately to interleave other GPU work.
set -eo pipefail
source env.sh
set -u
cd "$R"
export WIDTH_PROTOCOL=padded LC_ALL=C OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
worker="$R/code/ch4/code/choice_extend_hq.py"
stage=${1:-check}
if (( $# )); then shift; fi
case "$stage" in
    check|render|video|post|all) ;;
    *) echo 'Expected check, render, video, post or all [n ...]' >&2; exit 2 ;;
esac
ids=$(CUDA_VISIBLE_DEVICES="" python -u "$worker" check "$@")
echo "HQ25 $stage scenes $ids"
if [[ "$stage" == check ]]; then exit 0; fi
if [[ "$stage" == video || "$stage" == all ]]; then
    echo '5676e29d8f9d5b6c9bebdaaf6c2fa048c79fd31486937adfb10cc58c918ce422  models/viewcrafter_25_1024.ckpt' | sha256sum -c -
fi

run_gpu_stage() (
    local mode=$1 n=$2 minimum=4400 interpreter=python free
    if [[ "$mode" == video ]]; then
        minimum=20500
        interpreter="$R/envs/video/bin/python"
        export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
    fi
    exec 8>>"$R/tmp/gpu.lock"
    while true; do
        flock 8
        free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
        echo "$(date -u) $mode $n free=$free MiB"
        if (( free >= minimum )); then break; fi
        flock -u 8
        sleep 30
    done
    nice -n 12 "$interpreter" -u "$worker" "$mode" "$n"
)

for n in $ids; do
    if [[ "$stage" == all || "$stage" == render ]]; then run_gpu_stage render "$n"; fi
    if [[ "$stage" == all || "$stage" == video ]]; then run_gpu_stage video "$n"; fi
    if [[ "$stage" == all || "$stage" == post ]]; then
        CUDA_VISIBLE_DEVICES="" nice -n 12 python -u "$worker" post "$n"
    fi
done
