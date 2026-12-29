#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
exec 9>lab69.lock
flock -n 9 || exit 0
export PYTORCH_NVML_BASED_CUDA_CHECK=1
source ./env.sh
if [ ! -f verified.done ]; then
    CUDA_VISIBLE_DEVICES="" nice -n 19 "$P" -B oracle.py --remote --out conditions
    test "$(find conditions -name 'meta.json'|wc -l)" = 26
    touch verified.done
fi
phase69() {
    echo "START $*" "$(date -u)"
    nice -n 19 python3 launch.py "$Z" generate.py "$@"
    if [ "$3" != F ]; then
        gpu "$P" metrics.py "$@"
    fi
    echo "DONE $*" "$(date -u)"
}
phase69 0 1 F
phase69 0 26 O
phase69 0 26 D
phase69 26 78 O
phase69 26 78 D
test "$(find runs -name 'score_[OD].json' | wc -l)" = 156
echo COMPLETE
