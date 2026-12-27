#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
CUDA_VISIBLE_DEVICES="" nice -n 18 "$P" direct.py prepare
nice -n 16 python3 idle.py "$Z" direct.py generate
nice -n 16 python3 idle.py "$P" direct.py score
echo 'D test complete'
