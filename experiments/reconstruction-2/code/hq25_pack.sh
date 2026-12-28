#!/bin/bash
set -eo pipefail
source env.sh
export LC_ALL=C OMP_NUM_THREADS=3 WIDTH_PROTOCOL=padded CUDA_VISIBLE_DEVICES=""
P=code/ch4/code
J=results/hq25
while ! test -s "$J/audit/timeline.jpg";do sleep 15;done
python -u "$P/hq25_distance.py"
(cd "$P"; sha256sum hq25*py hq25*.sh) > "$J/audit/code.sha256"
cd "$J"
mkdir -p videos
for id in 102:2bd7cee1fa9c8996 123:0f2197967bb7fa43 038:96a7bdbfc462408d 030:4ce58504b055463e 078:ce42e1a9588440c8 013:01a628e2c509b823;do
  n=${id%:*}
  k=${id#*:}
  cp "$k/video/preview.mp4" "videos/${n}_raw.mp4"
  cp "$k/post/gated.mp4" "videos/${n}_fusion.mp4"
done
tar -cf ../../tmp/hq25review.tar audit/*.csv audit/*.jpg audit/code.sha256 */video/complete.json */condition.json */poses.npz */post/ready.json
tar -cf ../../tmp/hq25media.tar videos/*.mp4
sha256sum ../../tmp/hq25{review,media}.tar
while ! test -s audit/support_123.jpg;do sleep 15;done
for id in 123:0f2197967bb7fa43 038:96a7bdbfc462408d;do
  cp "support/${id#*:}/video/preview.mp4" "videos/${id%:*}_support.mp4"
done
tar -cf ../../tmp/hq25extra.tar audit/support_* videos/*_support.mp4 support/*/video/complete.json support/*/condition.json
sha256sum ../../tmp/hq25extra.tar
