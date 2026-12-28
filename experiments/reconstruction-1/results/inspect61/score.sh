#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/setup.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for j in $(seq 1 360);do
 if grep -q '^GENERATED61$' gen.log; then
    nice -n 18 python3 guard.py "$P" score61.py first repeat
    exit $?
 fi
 sleep 5
done
exit 75
