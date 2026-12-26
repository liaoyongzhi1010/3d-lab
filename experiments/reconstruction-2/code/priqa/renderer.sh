set -e
source env.sh
pkg=pytorch3d-0.7.8-py310_cu121_pyt222.tar.bz2
curl -fsSL --retry 3 "https://conda.anaconda.org/pytorch3d/linux-64/$pkg" -o "cache/priqa/$pkg"
echo "2f54508c631a80eaaf054b06501ad5c1  cache/priqa/$pkg" | md5sum -c -
tar -xjf "cache/priqa/$pkg" -C envs/priqa lib/python3.10/site-packages
export PYTHONPATH="$R/envs/priqa/lib/python3.10/site-packages:$R/envs/priqa/packages:$R/code/priqa/PR-IQA:$R/code/priqa/vggt:$R/code/priqa/loftup"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1

python -c 'import torch, pytorch3d, inference; from pytorch3d import _C; from pr_iqa.partial_map.feature_metric import _import_vggt,_import_pytorch3d; _import_vggt(); _import_pytorch3d(); print(pytorch3d.__version__)'
