#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3
P=code/ch4/code
F=$P/key20_final.py
D=results/key20
if ! test -s "$D/decision.json"; then CUDA_VISIBLE_DEVICES="" python -u "$F" freeze;fi
while true;do
  pending=0
  for split in dev structure review;do
    test ! -f "$D/${split}_complete" || continue
    pending=1
    read -r ready remain <<< "$(python -c 'import pathlib,sys,json;d=pathlib.Path("results/key20");sc=[d/k for k in json.loads((d/"decision.json").read_text())[sys.argv[1]] if not (d/k/"done20.json").exists()];print(sum((p/"Key.json").exists() and (p/"reliability/timer.json").exists() for p in sc),len(sc))' "$split")"
    if test "$ready" -gt 0; then
      echo "Writing $split $ready / $remain $(date -u)"
      flock tmp/gpu.lock python -u "$F" run "$split"
    fi
    if test "$ready" -eq "$remain";then
      echo "Scoring $split $(date -u)"
      CUDA_VISIBLE_DEVICES="" python -u "$F" score "$split"
    fi
  done
  if test "$pending" = 0;then break;fi
  sleep 10
done
