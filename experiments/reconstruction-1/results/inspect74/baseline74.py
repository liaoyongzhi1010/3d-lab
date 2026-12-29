"""Recheck all archived A/F grids separately from the new G/U study."""
from stats74 import plan, sample, save, METRICS, np

def main():
    data=[]
    for oid,item in plan.items():
        for s,n in enumerate(item['seeds']):
            r=dict(id=oid,label=item['label'],seed=n)
            for a in 'AF':
                q=sample(oid,s,a)
                r[a+'_sha']=q['sha']
                for k in METRICS:
                    r[a+'_'+k]=q['avg'][k]
            data.append(r)
    assert len(data)==78
    save('baseline-pairs.csv',data)
    vals=np.array([[[r[a+'_'+k] for k in METRICS] for r in data] for a in 'AF']).reshape(2,26,3,len(METRICS))
    d=vals[1]-vals[0]
    wins=(d[:,:,:2]<0).all(-1)
    print('both',wins.sum(),'all',wins.all(-1).sum())
    mean=d.mean(1)
    draws=np.random.default_rng(7401).integers(len(mean),size=(10000,len(mean)))
    lo,hi=np.quantile(mean[draws].mean(1),[.025,.975],axis=0)
    rows=[]
    for j,k in enumerate(METRICS):
        rows.append(dict(metric=k,A=vals[0,:,:,j].mean(),F=vals[1,:,:,j].mean(),
                     delta=mean[:,j].mean(),lo=lo[j],hi=hi[j],lower=int((mean[:,j]<0).sum())))
    save('baseline.csv',rows)

if __name__=='__main__':main()
