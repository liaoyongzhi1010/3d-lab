#!/usr/bin/env bash
set -euo pipefail
unset EXISTING_OTHER_PIDS
export PYTHONPATH="${PYTHONPATH:-}"
set +u
source "$(dirname "$0")/setup.sh"
set -u
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
targets=$(python3 -B - "$@" <<'PY'
from tables import wanted
import sys,json
pool={(i+'-'+str(n)):(i,n) for b,i,n in wanted()}
keys=sys.argv[1:] or ['X106-42']
print(json.dumps([pool[k] for k in keys]))
PY
)
export REPLAY
REPLAY=$(mktemp -d "$PWD/../run61-XXXXXXXX")
echo "$REPLAY"
echo "$targets" > "$REPLAY/targets.json"
cpu(){ CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" replay.py "$1"; }
gpu(){ nice -n 18 python3 guard.py "$1" replay.py "$2"; }
cpu inputs
gpu "$Z" A
cpu mask
gpu "$Z" FKJ
gpu "$P" score
cpu compare
