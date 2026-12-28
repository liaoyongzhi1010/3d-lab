set -eo pipefail
export LAB=/home/3d-lab
source "$LAB/chapter3/env.sh"
export PYTHONPATH="$LAB/chapter3:$LAB/repos/FreeSplatter:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export P="$LAB/envs/geometry/bin/python" PYTHONUNBUFFERED=1
