#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C CUDA_VISIBLE_DEVICES=""
P=code/ch4/code
J=results/hq25
for n in 102 123 38 30 78 13;do
 k=$(PYTHONPATH=$P python -c "from hq25_render import rows;print(next(r['scene'] for r in rows if r['n']==$n))")
 while ! test -s "$J/$k/video/complete.json";do sleep 10;done
 if ! test -s "$J/audit/$(printf '%03d' "$n").csv";then
    python -u "$P/hq25_post.py" "$n"
    python -u "$P/hq25_score.py" "$n"
 fi
 echo EVALUATED "$n" "$(date -u)"
done
python -u "$P/hq25_score.py" summary
cd "$J"
tar -cf ../../tmp/hq25tables.tar audit/*.csv audit/*.jpg */video/complete.json */condition.json */poses.npz */post/ready.json
sha256sum ../../tmp/hq25tables.tar

