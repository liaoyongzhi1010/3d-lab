set -e
source env.sh
export OMP_NUM_THREADS=2
for c in hard kitchen hall sofa; do
  if [ "$c" = hall ] || [ "$c" = sofa ]; then
    key=20d86cff490c0c42
    if [ "$c" = sofa ]; then key=34b0658a5c200cdf; fi
    for i in $(seq 1 120); do
      if test -f "results/re10k-pilot-01-frontpoints-v1/$key/video/complete.json"; then break; fi
      sleep 5
    done
    python code/ch4/code/frontpoints_eval.py "$c"
  fi
  python code/ch4/code/frontpoints_metrics.py "$c"
  echo "$c done"
done
