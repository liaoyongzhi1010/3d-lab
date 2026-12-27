#!/usr/bin/env bash
# Called from inspect59. GPU dispatch follows the last completed supplemental score.
set -eo pipefail
cd "$(dirname "$0")"/..
sha256sum -c frozen.sha256
test -e supplement/add.log
out=../inspect59x
mkdir -p "$out"/data
cp common.py control.py generate.py setup.sh idle.py contrast/{angle.py,plan.json,pool.json,plan.md,protocol.sha256,prospect.py,start.sh,run.sha256} "$out"/
cd "$out"
sha256sum -c protocol.sha256
sha256sum -c run.sha256
for i in N03 H17;do if [ ! -e data/$i ];then ln -s ../../inspect59/data/$i data/$i;fi; done
source setup.sh
until grep -q '^DONE_ADD' ../inspect59/supplement/add.log;do sleep 5;done
gpu(){ nice -n 18 python3 idle.py "$@"; }
gpu "$Z" generate.py repeat A
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" control.py repeat
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" prospect.py lock
gpu "$Z" prospect.py predict
gpu "$P" prospect.py evaluate
echo FINAL5903
