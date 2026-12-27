#!/usr/bin/env bash
source "$(dirname "$0")/setup.sh"
sha256sum -c frozen.sha256
CUDA_VISIBLE_DEVICES="" "$P" ablate.py stage
while ! grep -q '^DONE58' job.log;do sleep 5;done
nice -n 18 python3 idle.py "$Z" ablate.py base
CUDA_VISIBLE_DEVICES="" "$P" ablate.py prep
nice -n 18 python3 idle.py "$Z" ablate.py test
nice -n 18 python3 idle.py "$P" ablate.py score
echo DONE_EXTRA
