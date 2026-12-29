#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
r="$PWD"
source ../inspect75/env.sh
cd "$r"
export PYTHONPATH="$PWD/../inspect75:$PYTHONPATH" PYTORCH_NVML_BASED_CUDA_CHECK=1
exec 9>../inspect72/pilot.lock
flock 9
nice -n 19 python3 ../inspect75/launch.py "$Z" -B flat84.py
flock -u 9
bash scores84.sh $(python3 -c 'import json;print(" ".join(d["id"]+"-"+str(d["seed"])+"-FL" for d in json.load(open("flat-plan.json"))))')
echo FL84_DONE
