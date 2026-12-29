"""Only an audit. Uses fixed ROIs from the F diagnostic, never used to sample RGB."""
from compare75 import *
import numpy as np,csv
def audit():
    rows=[]
    for i in ('H05','H01','H19','X082','X162','N24'):
        for n in (42,123,2026):
            inp=load(i,n)
            if not inp: continue
            base,dep,g=inp
            for v,(x,y,w,h) in regions(i).items():
                sub={a:np.asarray(col[v-1],dtype=np.float32)[y:y+h,x:x+w] for a,col in g.items()}
                for a,tile in sub.items():
                    r=dict(id=i,seed=n,view=v,arm=a,mean_abs_F=np.abs(tile-sub['F']).mean(),
                           mean_abs_GT=np.abs(tile-sub['GT']).mean())
                    lum=np.asarray(g[a][v-1].convert('L'))[y:y+h,x:x+w]
                    for l in [50,60,70]:
                        r[f'dark{l}']=100*(lum<l).mean() if i.startswith('H') else ''
                    rows.append(r)
    if rows:
        with (ROOT/'local.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        for a in 'FCO':
            inputs=[r for r in rows if r['id'].startswith('H') and r['arm']==a]
            if inputs:print(a,len(inputs),[sum(r[f'dark{l}']>=1 for r in inputs) for l in [50,60,70]],'dark% mean',np.mean([r['dark60'] for r in inputs]))
if __name__=='__main__':audit()
