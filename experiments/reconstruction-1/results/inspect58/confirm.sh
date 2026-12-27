#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
sha256sum -c confirm.sha256
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" support.py
while ! grep -q '^DONE_EXTRA' extra.log; do sleep 3; done
nice -n 18 python3 idle.py "$Z" infer_k.py
nice -n 18 python3 idle.py "$P" score_k.py
echo DONE_K
