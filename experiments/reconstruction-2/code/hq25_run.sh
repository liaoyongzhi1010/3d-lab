#!/bin/bash
set -eo pipefail
source env.sh
export WIDTH_PROTOCOL=padded OMP_NUM_THREADS=3 LC_ALL=C
P=code/ch4/code
J=results/hq25
if ! test -s models/viewcrafter_25_1024.ckpt;then
(
set -e
cd models
name=viewcrafter_25_1024.ckpt
if ! test -f "$name";then
curl -fLsS --connect-timeout 25 --retry 4 -C - -o "$name.part" https://huggingface.co/Drexubery/ViewCrafter_25/resolve/35af104d9781e9ed5cdaddfcfbbdca5835e1c36f/model.ckpt
echo '5676e29d8f9d5b6c9bebdaaf6c2fa048c79fd31486937adfb10cc58c918ce422  viewcrafter_25_1024.ckpt.part'|sha256sum -c -
mv -n "$name.part" "$name"
fi
sha256sum "$name"
)
fi
echo '5676e29d8f9d5b6c9bebdaaf6c2fa048c79fd31486937adfb10cc58c918ce422  models/viewcrafter_25_1024.ckpt' | sha256sum -c -
flock tmp/gpu.lock python -u "$P/hq25_render.py"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256; for n in 102 123 38 30 78 13; do while [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 20500 ]; do sleep 20;done; echo RUN "$n" "$(date -u)";flock tmp/gpu.lock envs/video/bin/python -u $P/hq25_video.py "$n";done

