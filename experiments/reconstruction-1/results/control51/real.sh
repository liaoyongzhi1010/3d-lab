#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env51.sh
export PRE="$PWD/real" OUT="$PWD/real"
nice -n 12 "$P" stage_real.py
nice -n 12 python3 idle.py "$Z" run_real.py
nice -n 12 python3 idle.py "$P" eval_real.py
