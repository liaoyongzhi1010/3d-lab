"""Measure attenuation before and after pooling for the previous D arm, using only archived signals."""
from shared import *
import csv
from scipy.stats import rankdata
def audit(i):
    p=root.parent/'inspect57'
    f=p/'gen'/i/'confidence.npz'
    assert sha(f)==read(f.with_name('record.json'))['result']
    w=p/'rankgen'/i/'strength.npy'
    assert sha(w)==read(w.with_name('D.json'))['strength']
    with np.load(f) as x:a=x['alpha'];sd=x['dispersion']
    y=np.full_like(a,.75)
    for v in range(6):
        m=a[v]>.5
        y[v,m]=.5+.5*(rankdata(a[v,m])+rankdata(-sd[v,m])-1)/(2*m.sum())
    coarse=np.load(w)
    assert np.allclose(coarse,y.reshape(6,40,8,40,8).mean((2,4)),atol=1e-6)
    near=(np.abs(coarse-.75)<.05)
    cell=(a>.5).reshape(6,40,8,40,8).any((2,4))
    r=np.load(root/'data'/i/'strength.npy')
    return dict(id=i,fg_pixels=int((a>.5).sum()),occupied=int(cell.sum()),
        raw_mad=float(abs(y[a>.5]-.75).mean()),pool_mad=float(abs(coarse[cell]-.75).mean()),pool_near=float(near[cell].mean()),
        offnew=float((r[cell]<.375).mean()),mean_new=float(r[cell].mean()),min_new=float(r.min()))
if __name__=='__main__':
    q=[audit(i) for i in all_ids()]
    with open('old_strength.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=q[0],lineterminator='\n')
        w.writeheader();w.writerows(q)
    print([round(np.mean([x[k] for x in q]),4) for k in q[0] if k!='id'])
