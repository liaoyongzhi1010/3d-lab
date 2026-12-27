#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
cp ../{common.py,control.py,generate.py,score59.py,idle.py,setup.sh} .
source ./setup.sh
sha256sum -c add.sha256
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" stage_add.py
until grep -q '^ALL_DONE59' ../main.log;do sleep 4;done
gpu(){ nice -n 18 python3 idle.py "$@"; }
gpu "$P" depth_add.py
gpu "$Z" generate.py repeat A
# Control uses the same A and TGS inputs as the first batch.
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" -c 'from common import *;[stage(i,42) for i in read("pool.json")]'
for a in screen repeat;do
    CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" control.py "$a"
    gpu "$Z" generate.py "$a" FK
done
gpu "$P" score59.py screen repeat
echo DONE_ADD
