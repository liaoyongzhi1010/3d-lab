#!/usr/bin/env bash
# Run at the chapter 4 root, strictly sequential model loads.
set -euo pipefail
source env.sh
export LC_ALL=C PYTHONPATH="$R/code/GenRec:$R/envs/genrec/compat" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false XFORMERS_FORCE_DISABLE_TRITON=1
export TRITON_CACHE_DIR="$R/cache/genrec_triton" TORCHINDUCTOR_CACHE_DIR="$R/cache/genrec_inductor"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$R/code/GenRec"
run(){ "$R/envs/genrec/bin/python" -u "$R/code/ch4/code/choice_genrec.py" "$@"; }
if [[ "$1" == check ]]; then export CUDA_VISIBLE_DEVICES="";run check;exit; fi
exec 8>"$R/tmp/gpu.lock"
flock 8
limit=37500
if [[ "${CHOICE_EXTRA:-0}" == 1 ]]; then limit=30100; fi
for mode in depth generate; do
    if [[ "$1" != all && "$1" != "$mode" ]];then continue;fi
    [[ -s "$R/models/genrec/da3/model.safetensors" && -s "$R/models/genrec/genrec.safetensors" ]]
    # Standalone depth and chunked GenRec are each capped below 29 GiB.
    while true; do
        free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
        echo "$(date -u) $mode free=$free MiB"
        if (( free >= limit ));then break;fi
        sleep 40
    done
    nice -n 12 "$R/envs/genrec/bin/python" -u "$R/code/ch4/code/choice_genrec.py" "$mode" "${@:2}"
done
