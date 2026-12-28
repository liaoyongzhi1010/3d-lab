#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3
P=code/ch4/code
F=$P/key20_visual.py
D=results/key20
if ! test -f "$D/visual.json";then CUDA_VISIBLE_DEVICES="" python "$F" freeze;fi
for split in dev structure review;do
 test ! -f "$D/vision_${split}_complete" || continue
 while ! python -c 'import pathlib,sys,json;d=pathlib.Path("results/key20");sys.exit(not all((d/k/"done20.json").is_file() for k in json.loads((d/"decision.json").read_text())[sys.argv[1]]))' "$split";do sleep 10;done
 flock tmp/gpu.lock python -u "$F" fit "$split"
 while ! test -s "$D/${split}_complete";do sleep 12;done
 CUDA_VISIBLE_DEVICES="" python -u "$F" draw "$split"
done
