#!/usr/bin/env bash
# Run only after validation jobs are in progress. No repeated external writes.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
source "$code/env.sh"
cd "$LAB"
export OPENBLAS_NUM_THREADS=1 OMP_THREAD_LIMIT=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
geom=$LAB/envs/geometry/bin/python
zero=$LAB/envs/zero/bin/python
results=$LAB/results/pilot-v1
cd "$code"
wait_for_fold() {
    local fold=$1 target=$2
    local last=-1 stall=0 count
    while true; do
        count=$(find "$results/$fold" -path '*/fusion48/scores.json' | wc -l)
        if [[ "$count" -ge "$target" ]]; then return; fi
        if [[ "$count" -eq "$last" ]]; then
            ((stall+=1))
            if (( stall >= 100 )); then echo "No progress on $fold at $count"; exit 1; fi
        else
            echo "$fold $count/$target"; stall=0
        fi
        last=$count
        sleep 20
    done
}
wait_for_fold validation 126
choice=$("$geom" -c 'from summarize import select; select()' | tail -1 | cut -d ' ' -f2)
arms=(B C)
case "$choice" in
  B) ;;
  weak|strong|shared) arms+=("$choice");;
  *) exit 1;;
esac
echo "Selected $choice"
"$geom" worker.py 0 1 evaluation "${arms[@]}" > "$LAB/logs/workerBC.log" 2>&1 &
mesh_pid=$!
"$zero" suite.py generate evaluation "${arms[@]}" > "$LAB/logs/synthE.log" 2>&1
wait "$mesh_pid"
"$geom" score.py
wait_for_fold evaluation "$((54*(1+${#arms[@]})))"
"$geom" summarize.py
echo COMPLETE
