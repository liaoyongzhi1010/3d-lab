#!/usr/bin/env bash
# Usage: bash code/ch4/code/choice_tables.sh flash view genrec [gen3c]
set -euo pipefail
source env.sh
export LC_ALL=C CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3
names=("$@")
id=$(IFS=_; echo "${names[*]}")
base=results/choice8
for m in "${names[@]}"; do
    case "$m" in
    flash|view) continue ;;
    genrec|gen3c) for n in 102 123 038 030 078 013; do test -s "$base/$n/$m/final.png"; done ;;
    *) exit 2 ;;
    esac
done
python -u code/ch4/code/choice_eval.py --methods "${names[@]}"
python -u code/ch4/code/choice_roi.py "${names[@]}"
cd "$base/tables/$id"
sha256sum *.csv *.jpg manifest.json >files.sha256
tar czf "../../$id.tar.gz" *.csv *.jpg manifest.json files.sha256
sha256sum "../../$id.tar.gz"
