#!/usr/bin/env bash
set -euo pipefail
source env.sh
export LC_ALL=C CUDA_VISIBLE_DEVICES="" WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3
id=twelve_flash_view_genrec
if [[ ${1:-} == full ]];then id=${id}_gen3c;fi
python -u code/ch4/code/choice_assess.py "$@"
cd "results/choice8/$id"
sha256sum *.csv *.jpg index.html {first,extra}/* >files.sha256
tar czf "../$id.tar.gz" *.csv *.jpg index.html first extra files.sha256
sha256sum "../$id.tar.gz"
