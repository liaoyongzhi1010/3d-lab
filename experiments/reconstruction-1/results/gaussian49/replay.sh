#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env49.sh
if [ "$#" -gt 0 ]; then cases="$*"; fi
for key in ${ARMS:-O R}; do
    "$P" correct.py "$key" $cases
    "$Z" generate.py "$key" $cases > "$OUT/generate_$key.log" 2>&1 &
    gen=$!
    "$P" evaluate.py "$key" $cases > "$OUT/score_$key.log" 2>&1 &
    ev=$!
    wait "$gen"
    wait "$ev"
done
