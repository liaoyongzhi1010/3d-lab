#!/usr/bin/env bash
set -euo pipefail
umask 027
code=$(cd "$(dirname "$0")" && pwd)
source "$code/env.sh"
input=${1:-"$LAB/repos/splatter-image/demo_examples/10_triposr_teapot.png"}
out=${2:-"$LAB/results/teapot-$(date -u +%Y%m%dT%H%M%SZ)"}
seed=${3:-42}
[[ -f "$input" && ! -e "$out" ]] || { echo "Check input path or choose a fresh run directory" >&2; exit 1; }
mkdir -p "$out"
git -C "$code" rev-parse HEAD > "$out/commit.txt"
args=("$code/pipeline.py" --image "$input" --out "$out" --seed "$seed")
"$LAB/envs/geometry/bin/python" "${args[@]}" predict
for arm in A B; do
  "$LAB/envs/zero/bin/python" "${args[@]}" generate --arm "$arm"
  "$LAB/envs/geometry/bin/python" "${args[@]}" mesh --arm "$arm"
done
echo "Outputs saved to $out"
