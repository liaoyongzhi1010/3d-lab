set -e
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
E=$P/facade_eval.py
F=$P/facade_fit.py
D=results/facade15/reports
export INDICES=4,3,5,0,1
flock tmp/gpu.lock python -u "$F" fit "$INDICES" Anchor
CUDA_VISIBLE_DEVICES="" INDICES=4,3,5 python "$E" panel anchored PC Lock Trace Anchor GT
CUDA_VISIBLE_DEVICES="" python "$E" score anchor_dev A B Lock Trace Anchor
export INDICES=0,1,3,4,5,7,8
flock tmp/gpu.lock python -u "$F" fit 7,8 Trace Anchor
flock tmp/gpu.lock python -u "$F" export "$INDICES" Trace Anchor
export CUDA_VISIBLE_DEVICES=""
python "$E" score held_trace A B Ponly Duo Lock Trace Anchor
python "$P/facade_trace_report.py" report
INDICES=4,3,5 python "$P/facade_feature.py" Anchor anchor
INDICES=4,3,5 python "$E" panel heldanchor A B Lock Trace Anchor GT
INDICES=7,8 python "$E" panel heldrepeat A B Lock Trace Anchor GT
python "$E" panel heldseven A B Trace GT
cd "$D"
sha256sum trace*csv held_trace*csv anchor*csv anchor*.jpg trace_diag.jpg held{anchor,repeat,seven}.jpg >TRACES
tar czf trace.tar.gz TRACES trace*csv held_trace*csv anchor*csv
tar czf tracepics.tar.gz anchor*.jpg held{anchor,repeat,seven}.jpg
cat held_trace_macro.csv
sha256sum trace.tar.gz tracepics.tar.gz
