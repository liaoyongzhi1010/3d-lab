"""Only complete object x seed blocks can contribute to a paired summary."""
import csv
import json
from pathlib import Path
import os
import numpy as np

ROOT=Path(os.environ['LAB'])/'results/pilot-v1'
SEEDS=(42,123,2026)
VAL=['A','B','C','shift','weak','strong','shared']
METRICS=('consistency','iou','cd','fscore')
OUTPUT=ROOT/'report'
OUTPUT.mkdir(exist_ok=True)


def read(split,arms):
    src=Path(os.environ['LAB'])/'datasets/gso'/('vehicles.csv' if split=='vehicles' else 'split.csv')
    with src.open() as f:
        names=[r['object_id'] for r in csv.DictReader(f) if r['split']==split]
    assert len(names)=={'validation':6,'evaluation':18,'vehicles':6}[split]
    paths=[ROOT/split/n/a/str(s)/'fusion48/scores.json' for n in names for a in arms for s in SEEDS]
    missing=[p for p in paths if not p.exists()]
    if missing: raise FileNotFoundError(f'{len(missing)}/{len(paths)} missing, e.g. {missing[0]}')
    rows=[]
    values=np.zeros((len(names),len(arms),len(SEEDS),4))
    for idx,path in enumerate(paths):
        row=json.loads(path.read_text())
        i,j,k=np.unravel_index(idx,values.shape[:3])
        assert (row['split'],row['object'],row['arm'],row['seed'])==(split,names[i],arms[j],SEEDS[k])
        row.pop('rotation')
        rows.append(row)
        values[i,j,k]=[row[m] for m in METRICS]
    assert np.isfinite(values).all()
    assert (values>=0).all() and (values[:,:,:,[0,1,3]]<=1).all()
    return rows,names,values


def write(name,rows):
    with (OUTPUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def summarize(split,arms):
    rows,names,x=read(split,arms)
    write(split+'.csv',rows)
    per=x.mean(axis=2)
    write(split+'-objects.csv',[dict(object=n,arm=a,**dict(zip(METRICS,per[i,j])))
                for i,n in enumerate(names) for j,a in enumerate(arms)])
    table=[]
    pairs=[]
    resample=np.random.default_rng(1712).integers(0,len(names),(10000,len(names)))
    for j,arm in enumerate(arms):
        current=[r for r in rows if r['arm']==arm]
        timing={stage+'_median_s':float(np.median([r[stage+'_seconds'] for r in current]))
                for stage in ('generate','mesh')}
        table.append(dict(arm=arm,objects=len(names),**dict(zip(METRICS,per[:,j].mean(0))),**timing))
        for baseline in ('A','B'):
            if arm==baseline: continue
            changes=per[:,j]-per[:,arms.index(baseline)]
            intervals=np.quantile(changes[resample].mean(axis=1),[.025,.975],axis=0)
            for k,m in enumerate(METRICS):
                improved=(changes[:,k]*(-1 if m=='cd' else 1)>0)
                pairs.append(dict(comparison=arm+'-'+baseline,metric=m,delta=changes[:,k].mean(),
                            improved=int(improved.sum()),total=len(names),ci_low=intervals[0,k],ci_high=intervals[1,k]))
    write(split+'-summary.csv',table)
    write(split+'-paired.csv',pairs)
    for r in table:
        print(split,r['arm'],' '.join('%0.5f'%r[k] for k in METRICS),flush=True)
    return table


def select():
    table=summarize('validation',VAL)
    best=max([r for r in table if r['arm'] in ('B','weak','strong','shared')],key=lambda r:r['fscore'])
    marker=OUTPUT/'selection.json'
    if marker.exists() and json.loads(marker.read_text())!=best:
        raise RuntimeError('Validation results changed after freezing')
    marker.write_text(json.dumps(best,indent=2))
    print('selected',best['arm'],flush=True)
    return best['arm']


if __name__=='__main__':
    chosen=select()
    summarize('evaluation',list(dict.fromkeys(['A','B','C',chosen])))
