#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
export PYTORCH_NVML_BASED_CUDA_CHECK=1
for turn in $(seq 1 900); do
    ready=$(find fields -name '*-input.json' | wc -l)
    done_count=$(find fields -name '*-field.json' | wc -l)
    if (( done_count == 156 )); then break; fi
    if (( ready-done_count >= 18 || ready == 156 )); then
        echo "BEGIN $ready $done_count $(date -u)"
        flock ../inspect72/pilot.lock nice -n 19 python3 launch.py "$P" -B pilot.py
    else
        sleep 5
    fi
done
test "$(find fields -name '*-field.json'|wc -l)" = 156
echo "DONE $(date -u)"
