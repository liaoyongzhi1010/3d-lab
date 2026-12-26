#!/usr/bin/env bash
set -eu
p=code/ch4
exec 9>tmp/test-pilot-01.lock
flock -n 9 || exit 1
python - <<'PY'
import json,pathlib,hashlib
base=pathlib.Path("code/ch4/configs")
for f,v in [("pilot.json","736591e215ed69cd6727c6825ad078786626b12f3f05059e5b245f6c16423244"),("opt.json","2d4459b73106f281fc9d0648a6bb7c369616224363dae9c7114f1e474243432d")]:
    assert hashlib.sha256((base/f).read_bytes()).hexdigest()==v
cfg=json.loads((base/"pilot.json").read_text())
assert all((pathlib.Path("results")/cfg["version"]/key/"means.csv").exists() for key,*_ in cfg["validation"])
PY
list=$(python -c 'import json;print(" ".join(a[0] for a in json.load(open("code/ch4/configs/pilot.json"))["test"]))')
for k in $list; do
    d=results/re10k-pilot-01/$k
    if [[ -s "$d/means.csv" ]]; then continue; fi
    echo "$(date -Is) start $k"
    if bash "$p/code/run_scene.sh" "$k" >"logs/$k.log" 2>&1; then
        echo "$(date -Is) done $k"
    else
        echo "$(date -Is) failed $k"
    fi
done
python "$p/code/summarize.py" results/re10k-pilot-01 results/re10k-pilot-01/test test
