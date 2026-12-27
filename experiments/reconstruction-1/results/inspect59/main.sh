#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
sha256sum -c frozen.sha256
cpu(){ CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" control.py "$1"; }
gpu(){ nice -n 18 python3 idle.py "$@"; }
cpu screen
until grep -q '^DONE screen F' fixed.log; do sleep 4; done
gpu "$Z" generate.py screen K
gpu "$P" score59.py screen
echo SCREEN_DONE
for batch in repeat anchor; do
    gpu "$Z" generate.py "$batch" A
    cpu "$batch"
    gpu "$Z" generate.py "$batch" FK
    gpu "$P" score59.py "$batch"
    echo "DONE_$batch"
done
echo ALL_DONE59
