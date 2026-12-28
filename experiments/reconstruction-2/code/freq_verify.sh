#!/bin/bash
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
RPT=results/single15/review
for step in $(seq 1 200); do
  if test -s "$RPT/held_gray_paired.csv" && test -s "$RPT/held_recheck_paired.csv" && test -s "$RPT/edge_macro.csv"; then break; fi
  sleep 5
done
CUDA_VISIBLE_DEVICES="" python "$P/freq_audit.py" "$RPT" | tee "$RPT/validation.txt"
cd "$RPT"
sha256sum *.csv *.json validation.txt plates/*.jpg > CHECKSUMS
tar -cf ../../../tmp/review20.tar *.csv *.json validation.txt CHECKSUMS plates/*.jpg
echo DONE
