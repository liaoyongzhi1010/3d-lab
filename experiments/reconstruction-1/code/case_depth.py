"""Post-hoc check of shape along the input optical axis. For diagnostics only."""
from pathlib import Path
import sys
import csv
import json
from functools import lru_cache
import numpy as np
from score import ROOT, LAB, sample


@lru_cache(maxsize=None)
def extent(path):
    points = sample(path)
    if path.name == 'mesh.obj':
        r = json.loads(path.with_name('scores.json').read_text())['rotation']
        points = points @ np.asarray(r).T
    x, y, z = np.ptp(np.quantile(points,[.01,.99],axis=0),axis=0)
    return float(x / max(y,z))


def run(case):
    fold, name, seed, arm, tag = case.split(':')
    assert arm in ('weak','B')
    ref = extent(LAB/'datasets/gso'/name/'model.obj')
    widths = [extent(ROOT/fold/name/a/seed/'fusion48/mesh.obj') for a in ('A',arm)]
    return dict(figure=tag,split=fold,object=name,seed=seed,arm=arm,
                reference=ref,baseline=widths[0],guided=widths[1],
                error_A=abs(widths[0]-ref),error_guided=abs(widths[1]-ref))


if __name__ == '__main__':
    rows = [run(x) for x in sys.argv[1:]]
    with (ROOT/'report/case-depth.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['figure'],*(round(r[m],3) for m in ['reference','baseline','guided']))
