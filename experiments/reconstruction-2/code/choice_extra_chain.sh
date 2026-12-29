#!/usr/bin/env bash
# One extra cohort, no overlap between GPU jobs. Other cohort can finish its
# first sample and continue as soon as the faster generators are complete.
set -euo pipefail
source env.sh
export LC_ALL=C CHOICE_EXTRA=1 WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3
c=code/ch4/code
dir=results/choice8
exec 9>>"$R/tmp/choice8-extra.lock"
flock -n 9
ids=(032 211 225 069 129 224)
if [[ "${1:-}" != full ]]; then
    exec 6>>"$R/tmp/choice8-prep.lock"
    flock 6
    if [[ "${1:-}" == waitrender ]]; then
        while [[ ! -s "$dir/extra/calibration.csv" ]];do
            if ! kill -0 "$2" 2>/dev/null;then echo 'Check render log';exit 1;fi
            sleep 12
        done
    else
        bash "$c/choice_extend_hq.sh" render
        CUDA_VISIBLE_DEVICES="" python "$c/choice_extra_lock.py" prep
    fi
    CUDA_VISIBLE_DEVICES="" envs/gen3c/runtime/bin/python "$c/choice_gen3c.py" --preflight
    bash "$c/choice_genrec_run.sh" all
    date -u
    echo 'GenRec complete'
    bash "$c/choice_extra_tables.sh" flash genrec >logs/choice_extra_first_tables.log 2>&1 6>&- &
    tables=$!
    bash "$c/choice_extend_hq.sh" video
    bash "$c/choice_extend_hq.sh" post
    exec 6>&-
    date -u
    echo 'ViewCrafter complete'
    wait "$tables" || echo 'Check early evaluation log'
    bash "$c/choice_extra_tables.sh" flash view genrec >logs/choice_extra_three_tables.log 2>&1 || echo 'Check three-method evaluation log'
fi
for n in "${ids[@]}";do
    if [[ ! -s "$dir/$n/gen3c/encoded.pt" && ! -s "$dir/$n/gen3c/final.png" ]]; then
        bash "$c/choice_queue.sh" encode "$n" >>"logs/choice_gen3c_enc_$n.log" 2>&1
    fi
done
echo 'Conditioning complete'
for n in "${ids[@]}";do
    if [[ ! -s "$dir/$n/gen3c/final.png" ]];then
        date -u;echo "Starting $n"
        bash "$c/choice_queue.sh" full "$n" >>"logs/choice_gen3c_full_$n.log" 2>&1
    fi
    test -s "$dir/$n/gen3c/final.png"
    echo "Generated $n"
done
bash "$c/choice_extra_tables.sh" flash view genrec gen3c
date -u;echo 'Extra complete'
