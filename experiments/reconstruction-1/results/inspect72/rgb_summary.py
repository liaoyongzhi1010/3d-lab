"""Score only matched pilot outputs. A/F are the original archived baselines."""
from assess import compare,save,here,read,sha,project,PILOT
import numpy as np
import csv
plan={t['id']:t for t in read(here/'plan.json')}
fields=('met3r','lpips','iou','overlap')
def check(i):
    t=plan[i]
    n=t['seeds'][0]
    d=here/'runs'/f'{i}-{n}'
    prev=project/'inspect69/archive/inspect65'
    c=read(here/'conditions'/i/'meta.json')
    gt=sha(prev/'bases'/i/'GT.png')
    r=dict(id=i,label=t['label'],seed=n)
    for a in 'AFGBUP':
        root=prev/'runs'/d.name if a in 'AF' else d
        p=root/(a+'.png')
        m=root/('score_'+a+'.json')
        if not m.exists():return None
        s=read(m)
        assert s['id']==i and s['seed']==n and s['sha']==sha(p) and s['gt']==gt
        assert len(s['views'])==6
        if a not in 'AF':
            info=read(root/(a+'.json'))
            assert info['depth']==c[a] and info['reference']==c['reference']
            assert info['scale']==.75 and info['steps']==36 and info['seed']==n and info['rgb']==s['sha']
            assert info['F_sha']==sha(prev/'runs'/d.name/'F.png')
        for key in fields:
            v=s['avg'][key]
            assert abs(v-np.mean([u[key] for u in s['views']]))<1e-5
            r[a+'_'+key]=v
    return r
rows=[r for i in PILOT if (r:=check(i)) is not None]
if len(rows)!=len(PILOT):raise SystemExit(f'Incomplete pilot ({len(rows)}/{len(PILOT)})')
save('rgb.csv',rows)
compare(rows,'rgb',[(k,['AF','FG','FB','FU','FP','GB','GU','BP','UP']) for k in fields[:3]])
for r in rows:print(r['id'],*[round(r[a+'_met3r'],4) for a in 'AFGBUP'],*[round(r[a+'_lpips'],4) for a in 'AFGBUP'])
