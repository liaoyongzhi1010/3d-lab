export LAB=/home/3d-lab
export HOME=$LAB XDG_CACHE_HOME=$LAB/cache HF_HOME=$LAB/checkpoints/huggingface TMPDIR=$LAB/tmp TORCH_HOME=$LAB/checkpoints/torch PIP_CACHE_DIR=$LAB/cache/pip
export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4 UV_HTTP_TIMEOUT=240 UV_LINK_MODE=clone
export PATH=$LAB/envs/bootstrap/bin:$CUDA_HOME/bin:$PATH
export U2NET_HOME=$LAB/checkpoints/rembg
export OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH=$LAB/envs/sys/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TORCH_EXTENSIONS_DIR=$LAB/cache/extensions
export PATH="$PATH:$LAB/envs/geometry/bin"
