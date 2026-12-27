#!/bin/bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3 INDICES=7,8
P=code/ch4/code
F=$P/facade_fit.py
E=$P/facade_eval.py
D=results/facade15/reports
x=$(cat "$D/choice.txt")
flock tmp/gpu.lock python -u "$F" fit 7,8 B Ponly Duo "$x"
flock tmp/gpu.lock python -u "$F" export 7,8 B Ponly Duo "$x"
export CUDA_VISIBLE_DEVICES=""
python "$E" ref held
python "$E" score reserve_check A B Ponly Duo "$x"
python "$P/facade_reserve_eval.py" "$x"
python "$P/facade_feature.py" "$x" reserve
python "$E" panel reserve_detail A B "$x" GT
python "$P/facade_side.py" heldreserve A B "$x" GT
cd "$D"
sha256sum *lines.jpg *.csv *.json selected.txt choice.txt held*.jpg views*.jpg extra_full.jpg overview.jpg reserve_{detail,full}.jpg > CHECKSUMS
tar czf all.tar.gz *.csv *.json selected.txt choice.txt CHECKSUMS
cat reserve_check_macro.csv combined_seven.csv
sha256sum all.tar.gz reserve_detail.jpg heldreserve.jpg
