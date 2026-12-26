#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source env50.sh
if [ "$#" -gt 0 ]; then cases="$*"; fi
"$Z" generate.py ZLM $cases > "$OUT/inference.log" 2>&1 &
gen=$!
"$P" evaluate.py LM $cases > "$OUT/score.log" 2>&1 &
ev=$!
if ! wait "$gen"; then
    tail -25 "$OUT/inference.log"
    kill "$ev" 2>/dev/null || true
    exit 1
fi
wait "$ev" || { tail -25 "$OUT/score.log"; exit 1; }
tail -4 "$OUT/score.log"
