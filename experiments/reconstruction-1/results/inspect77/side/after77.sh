#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
for iter in $(seq 1 3600);do
    if [ "$(find runs -name 'F.json' 2>/dev/null |wc -l)" = 6 ];then break;fi
    sleep 4
done
python3 -B infer77.py check
bash backend77.sh >backend.log 2>&1 &
pid=$!
bash front77.sh >front.log 2>&1
wait "$pid"
echo TRANSFER_COMPLETE
