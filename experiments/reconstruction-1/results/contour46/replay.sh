#!/usr/bin/env bash
# Use the pinned source crops/GS arrays and GT already on the A6000.
# No GT is read by code/infer46.py or code/controls46.py.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd /home/3d-lab/chapter3
source env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$LAB/envs/metrics41:$LAB/repos/met3r:$LAB/repos/FeatUp:$LAB/envs/depth35:$LAB/repos/ml-sharp/src:${PYTHONPATH:-}"
P=$LAB/envs/geometry/bin/python
Z=$LAB/envs/zero/bin/python
export PREV=$LAB/results/pilot-v1/report/final42 OLD=$LAB/results/pilot-v1/report/paired43
export MV41=$(mktemp -d "$LAB/results/pilot-v1/report/replay46.XXXXXX")
echo "$MV41"
cd "$here"
export PINNED_46="$here/raw"
if [ ! -d "$PINNED_46" ];then export PINNED_46="$here";fi
if [ "$#" -eq 0 ];then set -- H05 T10 X214 H14 X082 H19 X080 N18 X106 N24 X212 X206 H01 H13 H15 H05s123 H14s123 T10s2718 H05s2026 H14s2026;fi
controls=()
for i in "$@";do
   case " H05 T10 X214 H14 X082 H19 X080 N18 X106 N24 X212 X206 H01 H13 H15 H05s123 H14s123 T10s2718 H05s2026 H14s2026 " in
     *" $i "*) ;;
     *) echo "Unknown case $i";exit 2;;
   esac
   keys=Q
   if [[ "$i" == H05 ]];then keys=VQ;fi
   case " H05 X214 H14 X082 H19 X080 N18 X106 N24 X212 X206 H01 H13 H15 " in *" $i "*) keys=${keys}M;;esac
   case " H05 X214 X082 H14 " in *" $i "*) keys=${keys}LU;;esac
   controls+=("$keys:$i")
done
"$P" - "$@" <<'PY'
from pathlib import Path
import os,json,hashlib,sys
for i in sys.argv[1:]:
    d=Path(os.environ['OLD'])/i
    target=json.loads((Path(os.environ['PINNED_46'])/i/'D.json').read_text())
    for k,f in [('reference','reference.png'),('input','input.png'),('depth','raw.png'),('weights','raw.npz')]:
        assert hashlib.sha256((d/f).read_bytes()).hexdigest()==target[k]
    assert json.loads((d/'source.json').read_text())['seed']==target['seed']
print('Validated archived inputs')
PY
if [ "${PREPARE_ONLY:-0}" = 1 ];then exit 0;fi
"$Z" code/infer46.py DF "$@"
"$Z" code/controls46.py "${controls[@]}"
"$P" code/eval46.py DF "$@"
"$P" code/check46.py "${controls[@]}"
"$P" - "$@" <<'PY'
from pathlib import Path
import os,json,sys
def read(p):return json.loads(p.read_text())
for i in sys.argv[1:]:
    d=Path(os.environ['MV41'])/i
    for p in sorted(d.glob("measure_*.json")):
        a=read(p);b=read(Path(os.environ['PINNED_46'])/i/p.name)
        print(i,a['key'],'same_png',a['sha']==b['sha'],'metric_deltas',{k:a['means'][k]-b['means'][k] for k in ('met3r','lpips')})
    if i=='H05':
        print('delta=0 reproduces fixed control:',read(d/'V.json')['rgb']==read(Path(os.environ['PREV'])/i/'B.json')['rgb'])
PY
