set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export HERE78=$PWD
source ../inspect77/env.sh
cd "$HERE78"
export PYTHONPATH="$PWD/vendor/da3/src:$PWD/pkgs:$PWD/../inspect72:$PYTHONPATH"
export PYTORCH_NVML_BASED_CUDA_CHECK=1 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.6
