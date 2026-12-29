#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=""
sha256sum -c engine.sha256
nice -n 19 "$P" -B prepare.py
