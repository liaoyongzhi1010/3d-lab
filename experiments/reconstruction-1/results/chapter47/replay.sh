#!/usr/bin/env bash
# Run on the existing archived A6000 installation.
set -eo pipefail
cd "$(dirname "$0")"
export DEST47=$(mktemp -d /home/3d-lab/results/pilot-v1/report/replay47.XXXXXX)
source plan.sh
echo "$MV41"
"$P" code/stage.py $extra
"$P" /home/3d-lab/chapter3/mv41_gt.py $scans
"$Z" /home/3d-lab/chapter3/ch42_base.py H02 H04
"$Z" code/run.py $dev $extra $repeat
"$P" code/score.py $dev $extra $repeat
"$Z" code/swap.py run
"$P" code/swap.py score
"$P" code/audit.py $dev $extra $repeat
"$P" code/stats.py "$MV41" "$MV41/tables"
