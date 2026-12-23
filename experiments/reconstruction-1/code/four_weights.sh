#!/usr/bin/env bash
set -euo pipefail
dir="$LAB/checkpoints/depth-anything-v2-small-hf"
rev=5426e4f0f36572d16453bbda7a8389317b1bef99
sha=3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70
mkdir -p "$dir"
cd "$dir"
for f in config.json preprocessor_config.json model.safetensors; do
    if [[ ! -s "$f" ]]; then
        curl -fLsS --connect-timeout 15 --retry 3 --retry-all-errors \
          "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/$rev/$f" -o "$f.tmp"
        if [[ $f == model.safetensors ]]; then
            echo "$sha  $f.tmp" | sha256sum -c -
        fi
        mv "$f.tmp" "$f"
    fi
done
echo "$sha  model.safetensors" | sha256sum -c -
