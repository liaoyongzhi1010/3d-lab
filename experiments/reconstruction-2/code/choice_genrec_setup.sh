#!/usr/bin/env bash
# From the chapter 4 root. No changes to the system or existing environments.
set -euo pipefail
source env.sh
export LC_ALL=C CUDA_VISIBLE_DEVICES="" UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=5 UV_CONCURRENT_DOWNLOADS=3 UV_CONCURRENT_BUILDS=2
export UV_LINK_MODE=copy UV_NO_PROGRESS=1 UV_PYTHON_DOWNLOADS=never
mkdir -p models/genrec/da3 logs results/choice8
p="$R/envs/genrec/bin/python"
if [[ ! -f "$p" ]];then envs/uv venv --python /usr/bin/python3 envs/genrec;fi
[[ "$(git -C code/GenRec rev-parse HEAD)" == 8e6ae6fe1631b46cb6a1dca4d40289eca4ab4513 ]]
# Keep the CUDA wheels isolated. The paper's data reader is not used by custom inference.
envs/uv pip install --python "$p" --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match 'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126' 'numpy==1.26.4'
grep -Ev '^(pytorch3d |clip @|torch_fidelity|kiui|torchmetrics|lpips|open-clip-torch)' code/GenRec/requirements.txt | sed 's/^opencv-python==.*/opencv-python-headless==4.11.0.86/' > tmp/choice_deps.txt
envs/uv pip install --python "$p" -r tmp/choice_deps.txt 'torch==2.8.0+cu126' 'torchvision==0.23.0+cu126' setuptools==78.1.1 'moviepy==1.0.3' 'addict==2.4.0' 'evo==1.31.0'
envs/uv pip freeze --python "$p" >results/choice8/genrec-freeze.txt
cd code/GenRec
PYTHONPATH="$PWD" "$p" -c 'import torch; print(torch.__version__);from genrec.models.model import GenerativeReconstructionDiffusionModel; print("inference import OK")'
