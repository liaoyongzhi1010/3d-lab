#!/usr/bin/env bash
# Run from the chapter root with R set. Requires Linux, Python 3.10, uv, Git.
#   source env.sh
#   bash code/ch4/code/choice_gen3c_install.sh setup
#   bash code/ch4/code/choice_gen3c_install.sh check
# "check" is CPU only, offline, and makes no package or model changes.
set -euo pipefail
: "${R:?Source the chapter environment first}"
cd "$R"
here="$(cd "$(dirname "$0")" && pwd)"
export HOME="$R/home" TMPDIR="$R/tmp/gen3c" UV_CACHE_DIR="$R/cache/gen3c/uv"
export XDG_CACHE_HOME="$R/cache" HF_HOME="$R/cache/gen3c/hf" PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 UV_HTTP_TIMEOUT=300
unset PYTHONPATH
mkdir -p "$HOME" "$TMPDIR" "$UV_CACHE_DIR" "$HF_HOME"
venv="$R/envs/gen3c/runtime"
py="$venv/bin/python"
repo="$R/code/GEN3C"
sha=db2ffe12ced12ddafcec5e0422ee46ce8520746b
uv="${UV_BIN:-$R/envs/uv}"
if [[ ! -x "$uv" ]]; then uv="$(command -v uv)"; fi
if [[ ${1:-check} == setup ]]; then
    if [[ ! -d "$repo" ]]; then
        git init -q "$repo"
        git -C "$repo" remote add origin https://github.com/nv-tlabs/GEN3C.git
        git -C "$repo" fetch --depth 1 --no-tags origin "$sha"
        git -C "$repo" checkout --detach "$sha"
    fi
    test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
    if [[ ! -x "$py" ]]; then "$uv" venv "$venv" --python python3.10; fi
    "$uv" pip install --python "$py" --torch-backend cu126 --link-mode copy \
        -r "$here/choice_gen3c_requirements.txt"
    # Import only Megatron parallel_state and MoGe inference. Skip optional
    # distributed training, web demo, gradio and desktop OpenGL dependencies.
    "$uv" pip install --python "$py" --link-mode copy --no-deps \
        'megatron-core==0.10.0' \
        'utils3d @ https://github.com/EasternJournalist/utils3d/archive/3fab839f0be9931dac7c8488eb0e1600c236e183.zip' \
        'moge @ https://github.com/microsoft/MoGe/archive/9642cf99a13fd829a4f7934fd8dab17e7091da9d.zip'
    HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=100 "$py" "$here/choice_gen3c_fetch.py"
elif [[ ${1:-check} != check ]]; then
    echo "Expected: setup or check" >&2
    exit 2
fi
test "$(git -C "$repo" rev-parse HEAD)" = "$sha"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$py" - "$here/choice_gen3c_requirements.txt" <<'PYCHECK'
import sys
from importlib.metadata import version
from pathlib import Path
assert sys.version_info[:2] == (3, 10)
for line in Path(sys.argv[1]).read_text().splitlines() + [
        "megatron-core==0.10.0", "moge==2.0.0", "utils3d==1.3"]:
    if line.startswith("#") or not line:
        continue
    package, expected = line.split("==")
    assert version(package) == expected, (package, expected, version(package))
print("Pinned direct dependencies OK")
PYCHECK
"$py" "$here/choice_gen3c.py" --preflight
"$py" "$here/choice_gen3c_runtime.py"
