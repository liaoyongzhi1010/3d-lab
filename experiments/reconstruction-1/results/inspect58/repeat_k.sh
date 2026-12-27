#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
sha256sum -c confirm.sha256
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" repeat_k.py prep
nice -n 18 python3 idle.py "$Z" repeat_k.py test
nice -n 18 python3 idle.py "$P" repeat_k.py score
echo DONE_REPEAT_K
