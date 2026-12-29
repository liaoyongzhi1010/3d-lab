"""Validate immutable experiment inputs and paired RGB scores, then average by object."""
import csv,json,os,hashlib
from pathlib import Path
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('CH3_PROJECT',HERE.parent))
PREV=PROJECT/'inspect72'
ARCH=PROJECT/'inspect69/archive'
BASE=ARCH/'inspect65'
PILOT=['H05','X214','X082','N10','X212','X162']
METRICS=['met3r','lpips','overlap','iou']
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan={t['id']:t for t in read(PREV/'plan.json')}
assert len(plan)==26

def save(name,rows):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sample(i,s,a):
    n=plan[i]['seeds'][s]
    tag=f'{i}-{n}'
    b=BASE/'bases'/i
    c=PREV/'conditions'/i
    ref=read(c/'meta.json')
    if a in 'AF':
        d=BASE/'runs'/tag
        if not (d/(a+'.json')).exists():d=ARCH/'inspect66/runs'/tag
    else:
        d=(PREV if i in PILOT and s==0 else HERE)/'runs'/tag
    score=d/f'score_{a}.json'
    if not score.exists() and a in 'GU':return
    m,q=read(d/(a+'.json')),read(score)
    p=d/(a+'.png')
    assert m['seed']==q['seed']==n and q['arm']==m['arm']==a and m['steps']==36
    assert q['id'] in (i,tag,f'{i}s{n}')
    assert m['reference']==ref['reference']==sha(b/'reference.png')
    assert q['sha']==m['rgb']==sha(p) and q['gt']==sha(b/'GT.png')
    assert m.get('input',sha(b/'input.png'))==sha(b/'input.png')
    with Image.open(p) as im:
        assert im.size==(640,960)
        im.verify()
    if a=='A':
        assert not m.get('depth')
    elif a=='F':
        assert m['depth']==ref['depth']==sha(b/'raw.png')
        if 'scale' in m or 'base' in m: assert m.get('scale',m.get('base'))==.75 and m.get('delta',0)==0
        elif 'amp' in m:assert m['amp']==[0,0,0] and m['trace']==[] and m['weights']==ref['raw']
        else:assert i=='N10' and n in (123,2026) and m['strength'] is None and m['origin']==f'../inspect58/extra/N10-{n}/F.json'
    else:
        assert 'A6000' in m['device'] and m['scale']==.75 and m['script']==sha(PREV/'generate.py')
        assert m['id']==i and m['F_sha']==sha(BASE/'runs'/tag/'F.png')
        assert m['depth']==ref[a]==sha(c/(a+'.png'))
    assert [v['v'] for v in q['views']]==list(range(1,7))
    assert all(0<v['overlap']<=1 for v in q['views'])
    for k in METRICS:assert abs(np.mean([v[k] for v in q['views']])-q['avg'][k])<1e-6
    return q

def analyze():
    pairs,views,manifest=[],[],[]
    for i,t in plan.items():
        for s,n in enumerate(t['seeds'] if i in PILOT else t['seeds'][:1]):
            subset=('repeat' if s else 'first') if i in PILOT else 'extra'
            r=dict(id=i,label=t['label'],seed=n,subset=subset)
            for a in 'AFGU':
                q=sample(i,s,a) if a!='U' or i in PILOT else None
                for k in METRICS:r[f'{a}_{k}']=q['avg'][k] if q else ''
                if not q:continue
                manifest.append(dict(id=i,seed=n,arm=a,subset=subset,rgb=q['sha'],gt=q['gt']))
                for v in q['views']:
                    views.append(dict(id=i,seed=n,arm=a,view=v['v'],next=v['v']%6+1,
                                      **{k:v[k] for k in METRICS}))
            pairs.append(r)
    save('observations.csv',pairs)
    save('views.csv',views)
    save('manifest.csv',manifest)
    assert len(pairs)==38
    tables=[];byobject=[];totals=[]
    for group,types in [('first',['first']),('repeat',['repeat']),('all3',['first','repeat']),
                        ('extra',['extra']),('all26',['first','extra'])]:
        entries=[r for r in pairs if r['subset'] in types]
        ids=sorted(set(r['id'] for r in entries))
        cols={}
        for a in 'AFGU':
            if any(r[a+'_met3r']=='' for r in entries):continue
            per_id=[]
            for i in ids:
                vals=np.array([[r[a+'_'+k] for k in METRICS] for r in entries if r['id']==i])
                assert len(vals)=={'all3':3,'repeat':2}.get(group,1)
                per_id.append(vals)
            cols[a]=np.array(per_id)
            totals.append(dict(group=group,arm=a,objects=len(ids),pairs=len(entries),
                               **dict(zip(METRICS,cols[a].mean(1).mean(0)))))
        for a,b in ('AF','FG','AG','FU','GU','AU'):
            if not {a,b}<=cols.keys():continue
            diff=cols[b]-cols[a]
            delta=diff.mean(axis=1)
            both=np.all(diff[:,:,:2]<0,axis=2)
            bootstrap=delta[np.random.default_rng(7401).integers(len(ids),size=(10000,len(ids)))].mean(1)
            low,high=np.quantile(bootstrap,[.025,.975],axis=0)
            r=dict(group=group,ref=a,variant=b,objects=len(ids),pairs=len(entries),
                   pair_wins=both.sum(),object_wins=np.all(delta[:,:2]<0,axis=1).sum(),
                   all_seeds_win=both.all(1).sum())
            for k,j in enumerate(METRICS):
                for key,value in [('delta',delta[:,k].mean()),('low',low[k]),('high',high[k]),
                                   ('lower',sum(delta[:,k]<0)),('higher',sum(delta[:,k]>0))]:
                    r[j+'_'+key]=value
            for index,i in enumerate(ids):
                byobject.append(dict(group=group,id=i,label=plan[i]['label'],ref=a,variant=b,
                                     seeds=both.shape[1],pair_wins=both[index].sum(),
                                     **dict(zip(METRICS,delta[index]))))
            tables.append(r)
            if a+b in ('FG','FU','GU'):
                print(group,a+b,'object',r['object_wins'],'/',len(ids),'paired',r['pair_wins'],'/',len(entries),
                      'all seeds',r['all_seeds_win'],'diff',np.round(delta.mean(0)[:2],6))
    save('summary.csv',tables)
    save('objects.csv',byobject)
    save('means.csv',totals)
    print('scored',len(manifest),'/ 132. Views',len(views),'/ 792.')
    if len(manifest)==132:
        assert len(views)==792 and len(tables)==24

if __name__=='__main__':analyze()
