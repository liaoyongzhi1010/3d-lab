#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
sha256sum -c before.sha256
nice -n 16 python3 idle.py "$P" reliability.py
CUDA_VISIBLE_DEVICES="" nice -n 16 "$P" evaluate.py
CUDA_VISIBLE_DEVICES="" nice -n 16 "$P" rank_check.py
bash trial.sh
bash direct.sh
