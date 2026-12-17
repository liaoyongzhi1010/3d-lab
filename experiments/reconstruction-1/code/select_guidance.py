"""Exploratory inference-only selection. No GT masks, scores, mesh or object ID as features."""
from pathlib import Path
import csv
import os
import numpy as np
from PIL import Image

ROOT = Path(os.environ['LAB'])/'results/pilot-v1'
SEEDS = (42,123,2026)
THRESHOLD = 1.5


def aspect(mask):
    y,x = np.nonzero(mask)
    if len(x) < 2:
        return float('nan')
    return float((np.ptp(np.quantile(x,[.01,.99]))+1)/(np.ptp(np.quantile(y,[.01,.99]))+1))


def choose(folder, seed):
    with np.load(folder/'r18/geometry.npz') as data:
        predicted = data['mask']
    ratios = []
    for v in [1,4]:
        with Image.open(folder/'A'/str(seed)/'fusion48'/f'view-{v}.png') as im:
            baseline = np.array(im.getchannel('A')) > 127
        ratios.append(aspect(predicted[v]) / aspect(baseline))
    arm = 'weak' if all(np.isfinite(x) and x > THRESHOLD for x in ratios) else 'A'
    return arm, ratios


def freeze(split):
    names = sorted(p.parent.name for p in (ROOT/split).glob('*/predict.json'))
    assert len(names) == {'validation':6,'evaluation':18,'vehicles':6}[split]
    rows = []
    for name in names:
        for seed in SEEDS:
            pick, ratios = choose(ROOT/split/name,seed)
            rows.append(dict(split=split,object=name,seed=seed,ratio90=ratios[0],
                             ratio270=ratios[1],chosen=pick))
    dest = ROOT/'report'/(split+'-gate.csv')
    with dest.open('w') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(split,len(rows),sum(r['chosen']=='weak' for r in rows))


if __name__ == '__main__':
    import sys
    for fold in sys.argv[1:]:
        freeze(fold)
