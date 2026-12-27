#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" rank_trial.py prepare
nice -n 16 python3 idle.py "$Z" rank_trial.py generate
nice -n 16 python3 idle.py "$P" rank_trial.py score
echo 'R test complete'
