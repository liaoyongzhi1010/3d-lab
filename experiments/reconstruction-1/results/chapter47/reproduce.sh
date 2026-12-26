#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export DEST47=$(mktemp -d /home/3d-lab/results/pilot-v1/report/cached47.XXXXXX)
source plan.sh
export PYTHONPATH="$here/code/upstream:$PYTHONPATH"
echo "$MV41"
"$Z" code/reproduce.py "$@"
