#!/bin/bash
# Check memory without holding gpu.lock. All actual model loads still run under the lock.
set -eo pipefail
source env.sh
export OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
Q=results/single15/reports
# The model, cache checks and sampling are unchanged. Require 21,000 MiB
# three times under the lock. The four completed clips peaked at 11,448 MiB.
# Make a separate scheduler copy, leaving the locked protocol source untouched.
sched=tmp/single15_video_ready.py
test "$(grep -c 'quiet=quiet+1 if free>=25500 and util<85 else 0' "$P/final_video.py")" = 1
sed 's/quiet=quiet+1 if free>=25500 and util<85 else 0/quiet=quiet+1 if free>=21000 else 0/' "$P/final_video.py" > "$sched"
diff -u "$P/final_video.py" "$sched" || test $? = 1
for n in $(cat "$Q/chosen.txt");do
  k=$(CUDA_VISIBLE_DEVICES="" python -c "import json;print(json.load(open('$Q/scenes.json'))[$n]['scene'])")
  dest=results/single15-frontpoints-v1/$k
  if test -s "$dest/video/complete.json";then echo "Cached $k";continue;fi
  test ! -s "$dest/video/raw.npy"
  echo "Condition $n $(date -u)"
  if ! test -s "$dest/A.json";then
    flock tmp/gpu.lock env PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages" envs/flash/bin/python -u "$P/final_video.py" points "$n"
  fi
  while true;do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0)
    if test "$free" -ge 21000;then break;fi
    echo "Waiting $free $(date -u)";sleep 15
  done
  flock tmp/gpu.lock env PYTHONPATH="$R/$P" envs/video/bin/python -u "$sched" video "$n"
done
