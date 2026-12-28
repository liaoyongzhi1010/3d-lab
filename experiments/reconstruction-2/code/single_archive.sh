#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
P=code/ch4/code
Q=results/single15/reports
for f in held_test_deltas held_capacity_deltas held_key_deltas held_matched_deltas held_target_deltas per_scene input_audit album_dev album_test edges_macro key_edges_macro;do
  while ! test -s "$Q/$f.csv";do sleep 15;done
done
python "$P/single_bundle.py"
python "$P/single_edge_complete.py"
cd "$Q"
test $(ls album/*.jpg |wc -l) -eq 60
sha256sum *.csv *.json level.txt chosen.txt img/*.jpg album/*.jpg ?_test.jpg ?_dev.jpg >verified.sha256
tar czf tables.tar.gz *.csv *.json level.txt chosen.txt verified.sha256
tar czf primary.tar.gz img/case* img/overview* img/cohort.jpg K_test.jpg T_test.jpg
tar czf detail.tar.gz img/key* img/terminal* img/all* img/dense* img/process* img/end*
sha256sum tables.tar.gz primary.tar.gz detail.tar.gz
ls -lh tables.tar.gz primary.tar.gz detail.tar.gz
