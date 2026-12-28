#!/usr/bin/env bash
set -eo pipefail
cd /home/3d-lab/chapter4-flash3d
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3 INDICES=4
P=code/ch4/code
D=results/facade15/reports
O=$D/bar_edge_v1
mkdir -p "$O"
nvidia-smi --query-gpu=name,memory.free,memory.total,utilization.gpu --format=csv
df -h .
flock tmp/gpu.lock python -u "$P/bar_edge.py"
export CUDA_VISIBLE_DEVICES=""
python "$P/facade_eval.py" score held_bar_edge_v1 A B Trace Anchor BarNative1 BarWarp1 BarNarrow1
python "$P/bar_edge_review.py"
cp "$D"/held_bar_edge_v1_*.csv "$O"/
cp results/facade15/8b760ac05c93a6bb/fit/BarWarp1/depth_scan.csv "$O"/
sha256sum "$P"/bar_edge{.py,_review.py,.sh} > "$O"/code_sha256.txt
cd "$O"
grep -E '^held,(new|visible|full),' held_bar_edge_v1_macro.csv
sha256sum *.csv *.png code_sha256.txt > CHECKSUMS
tar czf results.tar.gz *.csv *.png code_sha256.txt CHECKSUMS
sha256sum results.tar.gz
