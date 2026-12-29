#!/usr/bin/env bash
set -euo pipefail
source env.sh
export LC_ALL=C CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 WIDTH_PROTOCOL=padded
id=$(IFS=_;echo "$*")
c=code/ch4/code
python -u "$c/choice_extra_geom.py"
python -u "$c/choice_extra_refs.py" --methods "$@"
python -u "$c/choice_extra_eval.py" --methods "$@"
cd "results/choice8/extra/tables/$id"
sha256sum *.csv *.jpg *.json compare.html >files.sha256
tar czf "../../../extra_$id.tar.gz" *.csv *.jpg *.json compare.html files.sha256
sha256sum "../../../extra_$id.tar.gz"
