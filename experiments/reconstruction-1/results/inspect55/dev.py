from detect import *
import csv
from scipy.stats import rankdata
def auc(s,t):
    a=int(t.sum());b=len(t)-a
    return (rankdata(s)[t].sum()-a*(a+1)/2)/(a*b)
def run():
    rows=[]
    for i,boxes in read('dev.json').items():
        d=Path('data')/i
        with np.load(d/'signals.npz') as f:A=dict(f)
        m=A['tgs']>0
        f=Path('../inspect53/data')/i/'fields.npz'
        if not f.exists():f=Path('../inspect54/data')/i/'fields.npz'
        with np.load(f) as z:bad=m&(z['gt']==0)
        roi=np.zeros_like(m)
        for j,(x,y,w,h) in boxes.items():roi[int(j)-1,y:y+h,x:x+w]=1
        for k in ['baseline','thick','spread']:
            pred=alarm(A[k],m);r=m&roi
            h=int((pred&bad&r).sum());p=int((pred&r).sum());n=int((bad&r).sum())
            a=np.mean([auc(v[q],t[q]) for v,q,t in zip(A[k],r,bad) if q.any()])
            rows.append(dict(id=i,rule=k,hits=h,flags=p,errors=n,precision=h/p,recall=h/n,F1=2*h/(p+n),AUROC=a))
    with open('dev.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    for k in ['baseline','thick','spread']:
        q=[r for r in rows if r['rule']==k]
        print(k,[round(r['F1'],3) for r in q],np.mean([r['F1'] for r in q]),np.mean([r['AUROC'] for r in q]))
if __name__=='__main__':run()
