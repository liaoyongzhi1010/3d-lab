#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
sha256sum --check before.sha256 before-surface.sha256 before-edge.sha256
for file in input_gap.py surface.py edge.py; do
    nice -n 16 python3 idle.py "$P" "$file"
done
CUDA_VISIBLE_DEVICES="" nice -n 16 "$P" audit.py
