#!/bin/bash
set -e
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3
P=code/ch4/code
F=$P/facade_fit.py
E=$P/facade_eval.py
D=results/facade15/reports
x=$1
all=0,1,3,4,5
export INDICES=$all,2
if [ -f "$D/choice.txt" ]; then test "$(cat "$D/choice.txt")" = "$x"; else echo "$x" >"$D/choice.txt"; fi
(
flock 9
python -u "$F" fit "$INDICES" B "$x"
python -u "$F" export "$INDICES" B "$x"
python -u "$F" export "$all" Ponly Duo
) 9>tmp/gpu.lock
export CUDA_VISIBLE_DEVICES=""
python "$E" ref held
python "$E" score held A B "$x"
INDICES=$all python "$E" score held_controls A B Ponly Duo "$x"
python "$P/facade_review.py" "$x"
export INDICES=3,4,5
python "$P/facade_feature.py" "$x" detail
python "$E" panel heldextra A B "$x" GT
python "$P/facade_side.py" heldside A B "$x" GT
python "$E" panel heldcontrols A B Ponly Duo "$x" GT
INDICES=0,1 python "$E" panel heldfirst A B "$x" GT
cd "$D"
sha256sum *lines.jpg *.csv *.json selected.txt choice.txt held*.jpg views*.jpg extra_full.jpg overview.jpg > CHECKSUMS
tar czf metrics.tar.gz *.csv *.json selected.txt choice.txt CHECKSUMS
cat all_macro.csv extra_macro.csv
sha256sum metrics.tar.gz heldextra.jpg heldside.jpg
