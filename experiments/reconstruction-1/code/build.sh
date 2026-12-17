#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$LAB"
source envs/geometry/bin/activate
for path in repos/diff-surfel-rasterization repos/diff-gaussian-rasterization; do
    uv pip install --no-build-isolation --no-deps "$path"
done
