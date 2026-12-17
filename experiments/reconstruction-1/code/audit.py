"""Offline checks for all released pairs. Run in Python 3.10+ without model or GPU access."""
from pathlib import Path
import csv
import itertools
import json
import math
from statistics import mean, median

BASE = Path(__file__).resolve().parents[1]
REPORT = BASE/'results/pilot-v1'
METRICS = ('consistency','iou','cd','fscore')
SEEDS = ('42','123','2026')
ARMS = {'validation': ('A','B','C','shift','weak','strong','shared'),
        'evaluation': ('A','B','C','weak'), 'vehicles': ('A','B','weak')}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def emit(name, rows):
    with (REPORT/name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def keyed(rows, *keys):
    d = {tuple(r[k] for k in keys):r for r in rows}
    assert len(rows) == len(d), 'duplicate entry'
    return d


def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-10), (a,b)


def improvement(m,a,b):
    return (b-a)*(-1 if m=='cd' else 1)


def audit(fold, names):
    arms = ARMS[fold]
    records = keyed(read(REPORT/(fold+'.csv')), 'object','arm','seed')
    assert set(records) == set(itertools.product(names,arms,SEEDS))
    objects = keyed(read(REPORT/(fold+'-objects.csv')),'object','arm')
    summary = keyed(read(REPORT/(fold+'-summary.csv')),'arm')
    assert set(objects) == set(itertools.product(names,arms))
    assert set(summary) == set(itertools.product(arms))
    for r in records.values():
        assert r['split'] == fold and 0 <= float(r['cd']) < math.inf
        for m in ('consistency','iou','precision','recall','fscore'):
            assert 0 <= float(r[m]) <= 1
        p,q = float(r['precision']),float(r['recall'])
        close(r['fscore'],2*p*q/max(p+q,1e-12))
    for (n,a),row in objects.items():
        for m in METRICS:
            close(row[m],mean(float(records[n,a,s][m]) for s in SEEDS))
    for (a,),row in summary.items():
        assert int(row['objects']) == len(names)
        for m in METRICS:
            close(row[m],mean(float(objects[n,a][m]) for n in names))
        for stage in ('generate','mesh'):
            close(row[stage+'_median_s'],median(float(r[stage+'_seconds'])
                  for r in records.values() if r['arm']==a))
    for r in read(REPORT/(fold+'-paired.csv')):
        a,b = r['comparison'].split('-')
        m = r['metric']
        differences = [float(objects[n,a][m])-float(objects[n,b][m]) for n in names]
        close(r['delta'],mean(differences))
        assert int(r['improved']) == sum(improvement(m,0,d)>0 for d in differences)
        assert int(r['total']) == len(names) and float(r['ci_low'])<=float(r['ci_high'])
    print(fold,len(records),'verified')
    gate = keyed(read(REPORT/(fold+'-gate.csv')), 'object','seed')
    assert set(gate)==set(itertools.product(names,SEEDS))
    for row in gate.values():
        ratios = [float(row[k]) for k in ('ratio90','ratio270')]
        assert row['split']==fold
        assert row['chosen']==('weak' if all(math.isfinite(v) and v>1.5 for v in ratios) else 'A')
    cases, totals = [], []
    for arm in ('B','weak','gate'):
        changes = []
        for n in sorted(names):
            for s in SEEDS:
                pick = gate[n,s]['chosen'] if arm=='gate' else arm
                a,b = records[n,'A',s],records[n,pick,s]
                delta = {m:float(b[m])-float(a[m]) for m in METRICS}
                better = all(improvement(m,0,delta[m])>0 for m in ('fscore','cd','iou'))
                row = dict(split=fold,object=n,seed=s,method=arm,chosen=pick,three_improve=int(better),
                           **{'delta_'+k:v for k,v in delta.items()})
                changes.append(row)
                cases.append(row)
        obj = {n:[r for r in changes if r['object']==n] for n in names}
        totals.append(dict(split=fold,method=arm,pairs=len(changes),
            three_improve=sum(r['three_improve'] for r in changes),
            F_improved_objects=sum(mean(r['delta_fscore'] for r in group)>0 for group in obj.values()),
            F_all_three_seeds=sum(all(r['delta_fscore']>0 for r in group) for group in obj.values()),
            guided=sum(r['chosen']!='A' for r in changes),
            **{m:mean(float(summary['A',][m])+r['delta_'+m] for r in changes) for m in METRICS}))
    return cases,totals


def main():
    rows = read(BASE/'data/split.csv')+read(BASE/'data/vehicles.csv')
    assert len({r['object_id'] for r in rows}) == len(rows)==30
    cases, totals = [], []
    for fold,count in [('validation',6),('evaluation',18),('vehicles',6)]:
        names = [r['object_id'] for r in rows if r['split']==fold]
        assert len(names) == count
        c,t = audit(fold,names)
        cases.extend(c)
        totals.extend(t)
    vals = read(REPORT/'validation-summary.csv')
    val_arm = max((r for r in vals if r['arm'] in ('B','weak','strong','shared')),
                  key=lambda r:float(r['fscore']))['arm']
    assert val_arm == json.loads((REPORT/'selection.json').read_text())['arm'] == 'weak'
    emit('case-deltas.csv',cases)
    emit('case-counts.csv',totals)


if __name__=='__main__':
    main()
