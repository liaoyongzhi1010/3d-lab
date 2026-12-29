set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
root70=$PWD
source ../chapter47/plan.sh
export PYTHONPATH="$PWD/code:$PYTHONPATH" PRE="$PWD/raw" MV41="$root70/../inspect65/bases"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
cd "$root70"
gpu(){ nice -n 18 python3 guard.py "$@"; }
