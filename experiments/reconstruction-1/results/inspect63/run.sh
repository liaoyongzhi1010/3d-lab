#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
export ARMS63=AFJ  # historical comparison queue, including archived J
sha256sum "$LAB"/checkpoints/FreeSplatter/freesplatter-object.safetensors "$LAB"/repos/FreeSplatter/configs/freesplatter-object.yaml "$LAB"/checkpoints/rembg/u2net.onnx "$LAB"/chapter3/pipeline.py > engine.sha256
for x in $(seq 1 800);do
  READY=$(find fields -name '[AFJ]-input.json' |wc -l)
  N=$(find fields -name '[AFJ]-field.json' |wc -l)
  if [ "$N" = 18 ];then echo FINAL_GS_DONE;exit;fi
  if [ "$READY" -gt "$N" ];then
     PYTORCH_NVML_BASED_CUDA_CHECK=1 python3 launch.py "$P" pilot.py
  else
     sleep 6
  fi
done
exit 75
