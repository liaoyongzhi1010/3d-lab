#!/usr/bin/env bash
# Run from a fresh archive copy on the lab server. Prior archives remain read only.
source "$(dirname "$0")/setup.sh"
sha256sum -c before-test.sha256
cpu55() { CUDA_VISIBLE_DEVICES="" nice -n 16 "$P" "$@"; }
gpu55() { nice -n 16 python3 idle.py "$P" detect.py "$1"; }
gpu55 dev
cpu55 dev.py
cpu55 stage.py
gpu55 test
cpu55 truth.py dev test
cpu55 check.py
cpu55 score.py dev test
cpu55 summarize.py
