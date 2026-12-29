#!/usr/bin/env bash
# Serial execution after the conditioning jobs. Safe to resume from encoded.pt/sample.pt.
set -euo pipefail
source env.sh
export LC_ALL=C
exec 7>>"$R/tmp/choice8-chain.lock"
flock -n 7
dir=results/choice8
if [[ "${1:-}" == waitenc ]];then
    while [ "$(find "$dir" -name encoded.pt -path '*/gen3c/*'|wc -l)" -lt 6 ];do sleep 15;done
fi
for n in 030 038 123 013 078 102;do
    if [[ ! -s "$dir/$n/gen3c/final.png" ]];then
        date -u;echo "Starting $n"
        bash code/ch4/code/choice_queue.sh full "$n" >>"logs/choice_gen3c_full_$n.log" 2>&1
    fi
    test -s "$dir/$n/gen3c/final.png"
    echo "Generated $n"
    if [[ ! -s "$dir/preview/flash_view_genrec_gen3c/$n.jpg" ]];then
        CUDA_VISIBLE_DEVICES="" python code/ch4/code/choice_preview.py "$n" flash view genrec gen3c
    fi
done
bash code/ch4/code/choice_tables.sh flash view genrec gen3c
CUDA_VISIBLE_DEVICES="" python code/ch4/code/choice_viewer.py flash view genrec gen3c
echo "Choice8 complete"
