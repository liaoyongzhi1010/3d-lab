#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
REV=72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19
src=https://huggingface.co/depth-anything/DA3-GIANT-1.1/resolve/$REV
mkdir -p weights
curl -fsSL --retry 3 "$src/config.json" -o weights/config.json
curl -fsSL --retry 3 https://huggingface.co/api/models/depth-anything/DA3-GIANT-1.1/revision/$REV?blobs=true -o manifest78.json
if [ ! -f weights/model.safetensors ]; then
  curl --retry 4 -fLsS --connect-timeout 15 --speed-time 70 --speed-limit 2048 -C - "$src/model.safetensors" -o weights/model.safetensors.part
  python3 - <<'PY'
import json,hashlib
m=next(r for r in json.load(open('manifest78.json'))['siblings'] if r['rfilename']=='model.safetensors')
h=hashlib.sha256()
with open('weights/model.safetensors.part','rb') as f:
    for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
assert h.hexdigest()==m['lfs']['sha256']
print('OK',h.hexdigest())
PY
  mv weights/model.safetensors.part weights/model.safetensors
fi
