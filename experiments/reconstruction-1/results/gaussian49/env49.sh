set -eo pipefail
cd /home/3d-lab/results/pilot-v1/report/chapter47
source plan.sh
export PRE="$PWD/raw"
export PYTHONPATH="$PWD/code:$PYTHONPATH"
cd ../conflict49
export OUT=${OUT:-$PWD/outputs}
mkdir -p "$OUT"
cases="X082 N10 N18 X080 N04 X106 N12 X214 H05 H19 N24 X212 X206 H01 H13 H14 H15 X210 X211 X216 X217 X162 X174 N15 H02 H04"
