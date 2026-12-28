#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
J=results/detail20
cpu(){ CUDA_VISIBLE_DEVICES="" python -u "$@"; }
if ! test -s "$J/lock.json";then cpu "$P/detail20_final.py" freeze;fi
for k in $(python "$P/detail20_run.py" list);do
 while ! test -s "$J/$k/Uniform.json";do sleep 6;done
 if ! test -s "$J/$k/second/verify.json";then
    flock tmp/gpu.lock python -u "$P/detail20_final.py" fit
 fi
 echo VERIFIED "$k"
done
cpu "$P/detail20_ref.py" reference
cpu "$P/detail20_plates.py" final
cpu "$P/detail20_prior.py" main
cpu "$P/detail20_summary.py" run
cd "$J"
tar -cf ../../tmp/detail20results.tar *.json *.csv *.jpg plates/*_small.jpg plates/*_line.jpg new/before.jpg shelves/before.jpg
sha256sum ../../tmp/detail20results.tar

