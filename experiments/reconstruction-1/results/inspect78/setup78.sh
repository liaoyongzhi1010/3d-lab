#!/bin/bash
# Requires the chapter 3 CUDA + geometry environment used in inspect77.
set -eo pipefail
cd "$(dirname "$0")"
source env78.sh
mkdir -p vendor/da3
rev=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
curl -fsSL --retry 3 "https://codeload.github.com/ByteDance-Seed/Depth-Anything-3/tar.gz/$rev" -o vendor/da3.tgz
echo '98aa2dd53ab44b96cef5190ae4841c6ae51797d099b784e08e12a1a55bd3a69b  vendor/da3.tgz' | sha256sum -c -
tar -xzf vendor/da3.tgz --strip-components=1 -C vendor/da3 --wildcards '*/src/*' '*/pyproject.toml'
bash fetch78.sh
echo '1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001  weights/model.safetensors' | sha256sum -c -
echo '74626a50d6dee2a11820291a4305c1a34aa5adc4f7260908bbdbc9a939ba8e93  weights/config.json' | sha256sum -c -
"$P" -m pip install --no-deps --target "$PWD/pkgs" evo==1.31.1 e3nn==0.5.5 opt_einsum_fx==0.1.4 natsort==8.4.0 opt_einsum==3.4.0
