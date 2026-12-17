#!/usr/bin/env bash
# Ubuntu 22.04 x86_64, Python 3.10, CUDA 12.2. No system package changes.
set -euo pipefail
umask 027
code=$(cd "$(dirname "$0")" && pwd)
mkdir -p /home/3d-lab/{envs,repos,checkpoints,datasets,logs,cache,tmp,results}
source "$code/env.sh"
cd "$LAB"
if [[ ! -x envs/bootstrap/bin/uv ]]; then
  python3 -m pip install --target "$LAB/envs/bootstrap" uv==0.13.17
fi
clone_pinned() {
  local path="repos/${1##*/}"
  if [[ ! -d "$path/.git" ]]; then
    git clone --no-checkout --filter=blob:none "https://github.com/$1.git" "$path"
    git -C "$path" checkout --detach "$2"
  fi
  [[ $(git -C "$path" rev-parse HEAD) == "$2" ]] || { echo "Check revision of $path" >&2; exit 1; }
  [[ -z $(git -C "$path" status --porcelain --untracked-files=no) ]] || { echo "Local edits in $path"; exit 1; }
  if [[ -f "$path/.gitmodules" ]]; then git -C "$path" submodule update --init --recursive; fi
}
clone_pinned szymanowiczs/splatter-image 78a6ad098e0cdc40c59c8ec98ca4fa439870fabd
clone_pinned SUDO-AI-3D/zero123plus 7d0315c31be6eb906b34cf07d91310f8e12e9b95
clone_pinned TencentARC/FreeSplatter 70ef1ff0a8b618d80aab6eaad3cc580536da2ece
clone_pinned hbb1/diff-surfel-rasterization e0ed0207b3e0669960cfad70852200a4a5847f61
clone_pinned ashawkey/diff-gaussian-rasterization 8829d14f814fccdaf840b7b0f3021a616583c0a1
mkdir -p envs/sys
if [[ ! -e envs/sys/usr/lib/x86_64-linux-gnu/libGL.so.1 ]]; then
  (cd envs/sys
   apt-get download libgl1 libglx0 libglvnd0 libxext6 libxrender1 libsm6 libice6 libxfixes3 libxi6 libxrandr2 libxcursor1 libxinerama1
   for f in *.deb; do dpkg-deb -x "$f" .; done)
fi
for e in geometry zero; do
  if [[ ! -x envs/$e/bin/python ]]; then uv venv --python /usr/bin/python3 "envs/$e"; fi
  uv pip install --python "envs/$e/bin/python" -r "$code/../configs/$e.txt"
done
bash "$code/build.sh"
for e in geometry zero; do uv pip check --python "envs/$e/bin/python"; done
python3 "$code/weights.py"
envs/geometry/bin/python -c "import rembg; rembg.new_session('u2net')"
echo "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491  checkpoints/rembg/u2net.onnx" | sha256sum -c -
