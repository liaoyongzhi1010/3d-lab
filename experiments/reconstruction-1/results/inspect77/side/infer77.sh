#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
transfer=$PWD
report=$(cd ../.. && pwd)
export DEST47="$transfer/bases"
source "$report/chapter47/plan.sh"
export PYTHONPATH="$PWD/code:$report/inspect72:$report:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 MAX_JOBS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_NVML_BASED_CUDA_CHECK=1
cd "$transfer"
exec 9>"$report/inspect72/pilot.lock"
flock 9
if (( $# == 0 )); then
    mapfile -t selected < <(find bases -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | grep -E '^Q[0-9]+$' | sort)
    if (( ${#selected[@]} == 0 )); then echo 'No Q cases in bases/' >&2; exit 1; fi
    set -- "${selected[@]}"
fi
for stage in depth A F; do
    interpreter=$Z
    if [[ $stage == depth ]]; then interpreter=$P; fi
    nice -n 19 python3 "$report/inspect72/launch.py" "$interpreter" -B infer77.py "$stage" "$@"
done
"$P" -B infer77.py check "$@"
