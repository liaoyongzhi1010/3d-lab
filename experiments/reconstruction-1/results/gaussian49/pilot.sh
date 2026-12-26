#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env49.sh
ids="N10 X082 N18 H05"
"$P" risk.py $ids
"$Z" pilot.py $ids > "$OUT/pilot.log" 2>&1
"$P" evaluate.py GU $ids > "$OUT/score_pilot.log" 2>&1
