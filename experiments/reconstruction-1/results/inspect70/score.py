"""Measures on six projected masks. Call only after prediction. Never alters a candidate."""
from common import *
import csv
from statistics import mean
def csvwrite(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def readmask(p):
    return cut(np.asarray(Image.open(p).convert('RGBA')))[...,3]>127
def evaluate(mode):
    rows=[];views=[];stats=[]
    for t in plan:
        i=t['id']
        d=home/mode/i
        if not (d/'meta.json').exists():continue
        m=read(d/'meta.json')
        # Uses the binary mask from the original evaluated view. GT never enters inference.
        target=home.parent/'inspect69/archive/inspect65/bases'/i/'gt-mask.png'
        g=cut(np.asarray(Image.open(target).convert('RGB')))[...,0]>0
        for arm in 'FKCB':
            if arm not in m:continue
            test=d/(arm+'.png')
            assert sha(test)==m[arm]
            mask=readmask(test)
            ref=m[('F' if arm in 'FK' else 'C')+'_fit']
            tau=ref['t'] if arm in 'KB' else .5
            rows0=[]
            for v,(y,p) in enumerate(zip(g,mask)):
                tp=int((y&p).sum())
                rows0.append(dict(id=i,label=t['label'],view=v+1,arm=arm,tau=tau,iou=iou(y,p),precision=tp/int(p.sum()),recall=tp/int(y.sum()),fp=int((p&~y).sum()),fn=int((y&~p).sum())))
            views+=rows0
            rows.append(dict(id=i,label=t['label'],arm=arm,tau=tau,source_iou=ref['after'] if arm in 'KB' else ref['before'],**{k:mean([r[k] for r in rows0]) for k in ['iou','precision','recall','fp','fn']}))
    if not rows:return
    csvwrite(home/(mode+'-objects.csv'),rows)
    csvwrite(home/(mode+'-views.csv'),views)
    for a,b in ['KF','CF','BF','BC','BK']:
        m={(r['id'],r['arm']):r for r in rows}
        ids=[t['id'] for t in plan if (t['id'],a) in m and (t['id'],b) in m]
        if not ids:continue
        for k in ('source_iou','iou','precision','recall','fp','fn'):
            x=np.array([m[i,a][k] for i in ids]);y=np.array([m[i,b][k] for i in ids])
            e=x-y
            lo,hi=np.quantile(np.random.default_rng(6901).choice(e,(10000,len(e))).mean(1),[.025,.975])
            stats.append(dict(pair=a+'-'+b,metric=k,objects=len(ids),left=x.mean(),right=y.mean(),delta=e.mean(),lo=lo,hi=hi,up=int((e>0).sum()),down=int((e<0).sum())))
            if k in ('iou','source_iou','precision','recall'):
                print(mode,a+b,k,*map(lambda z:round(z,5),(y.mean(),x.mean(),e.mean(),lo,hi)),int((e>0).sum()),int((e<0).sum()))
    csvwrite(home/(mode+'-summary.csv'),stats)
if __name__=='__main__':
    for mode in sys.argv[1:] or ['cpu','data']:evaluate(mode)
