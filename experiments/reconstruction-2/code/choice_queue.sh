#!/usr/bin/env bash
set -euo pipefail
source env.sh
export LC_ALL=C HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=3 TRITON_CACHE_DIR="$R/cache/choice3c_triton" TORCHINDUCTOR_CACHE_DIR="$R/cache/choice3c_inductor"
export PYTHONPATH="$R/code/ch4/code"
mode=$1; shift
case "$mode" in
  encode|warp) minfree=30400;cap=0.44;;
  full) minfree=33300;cap=0.54;;
  *) exit 2;;
esac
for n in "$@";do
    # Give the second six-scene group its turn between two 121-frame videos.
    # The other process holds the scheduling lock only while it needs priority.
    if [[ "$mode" == full && "${CHOICE_EXTRA:-0}" != 1 ]];then
        flock "$R/tmp/choice8-prep.lock" true
    fi
    exec 8>>"$R/tmp/gpu.lock"
    while true;do
        flock 8
        if (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) >= minfree ));then break;fi
        flock -u 8
        date -u
        sleep 45
    done
    echo "$(date -u) launch $mode $n"
    nice -n 12 envs/gen3c/runtime/bin/python -u -c '
import sys,torch,runpy
cap=float(sys.argv.pop(1))
torch.cuda.set_per_process_memory_fraction(cap)
runpy.run_path("code/ch4/code/choice_gen3c.py",run_name="__main__")
' "$cap" "$n" --stage "$mode"
    exec 8>&-
done
