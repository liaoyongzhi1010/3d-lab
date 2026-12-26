#!/usr/bin/env bash
set -eo pipefail
here56="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd /home/3d-lab/results/pilot-v1/report/chapter47
source plan.sh
export PRE="$PWD/raw" PYTHONPATH="$PWD/code:$PYTHONPATH" OMP_NUM_THREADS=1
cd "$here56"
export MV41="$PWD/data"
mkdir -p data figures
