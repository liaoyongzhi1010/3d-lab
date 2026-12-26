"""Bridge test on locked predictions. Labels and display crops never enter the detector."""
from detect import read,alarm,sha,Path,np,sys,json
from scipy import ndimage as nd
import csv
keys=['baseline','thick']
def spans(m,t):
    # Endpoints must be covered by the same contiguous TGS foreground run.
    y,x=np.nonzero(t[:,:-1]&t[:,1:]&m[:,:-1]&m[:,1:])
    anchor=np.zeros_like(t)
    anchor[y,x]=1
    # For each row, find the two adjacent GT foreground parts bounding an empty run.
    core=np.zeros_like(t)
    csum=np.cumsum(~m,axis=1)
    for r in range(len(t)):
        right=np.flatnonzero(t[r,1:]&~t[r,:-1])+1
        left=np.flatnonzero(t[r,:-1]&~t[r,1:])
        left=left[left>0]
        for l in left:
            if not anchor[r,l-1]:continue
            a=np.searchsorted(right,l+1)
            if a==len(right):continue
            h=right[a]
            if h-l<6 or not anchor[r,h] or csum[r,h]!=csum[r,l]:continue
            core[r,l+1:h]=1
    return core
def bridges(m,t):
    z=spans(m,t)|spans(m.T,t.T).T
    z&=nd.distance_transform_edt(~t)>2
    assert not (z&(~m|t)).any()
    ids,n=nd.label(z,np.ones((3,3)))
    size=np.bincount(ids.flatten());size[0]=0
    keep=size>=60
    assert read('lock.json')['minArea']==60
    if not keep.any():return z&False,0,None
    y,x=np.nonzero(ids==np.argmax(size))
    l=int(x.min());r=int(x.max());a=int(y.min());b=int(y.max())
    return keep[ids],int(size.max()),[l,a,r-l+1,b-a+1]
def div(a,b):return float(a)/b if b else None
def record(i,j,split,rule,z,clear):
    fg,error,nbridge,nflag,hit,bhit,bmax=map(int,z)
    return dict(id=i,split=split,view=j,rule=rule,clear=int(clear),foreground=fg,false_fg=error,bridge=nbridge,largest=bmax,flag=nflag,
         hit=hit,bridge_hit=bhit,precision=div(hit,nflag),recall=div(hit,error),F1=div(2*hit,error+nflag),
         bridge_precision=div(bhit,nflag),bridge_recall=div(bhit,nbridge),false_alarm=div(nflag-hit,fg-error))
def evaluate(i,group):
    d=Path('data')/i
    meta=read(d/'render.json');truth=read(d/'truth.json')
    assert meta['input']==truth['input']==sha(d/'input.png') and sha(d/'signals.npz')==meta['signals']
    assert meta['script']==sha(Path('detect.py')) and sha(d/'truth.npz')==truth['archive']
    with np.load(d/'signals.npz') as f:signals=dict(f)
    with np.load(d/'truth.npz') as f:gt=f['gt']
    M=signals['tgs']>0;T=gt>0
    out=[bridges(m,t) for m,t in zip(M,T)]
    B=np.stack([b for b,n,r in out])
    maxima=[n for b,n,r in out]
    clear=sum(v>=200 for v in maxima)>=2
    preview=dict(view=int(np.argmax(maxima))+1,boxes=[r for b,n,r in out],size=maxima,clear=clear)
    (d/'boxes.json').write_text(json.dumps(preview,indent=2)+'\n')
    rows=[];totals=[];a={'bridge':B}
    for key in keys:
        flags=alarm(signals[key],M);a[key]=flags
        counts=[]
        for j,(m,t,f,b,s) in enumerate(zip(M,T,flags,B,maxima),1):
            c=[m.sum(),(m&~t).sum(),b.sum(),f.sum(),(f&~t).sum(),(f&b).sum(),s]
            rows.append(record(i,j,group,key,c,clear));counts.append(c)
        total=np.sum(counts,0);total[-1]=max(maxima)
        totals.append(record(i,'all',group,key,total,clear))
    assert totals[0]['flag']==totals[1]['flag']
    np.savez_compressed(d/'masks.npz',**{k:np.ascontiguousarray(v,dtype=np.uint8) for k,v in a.items()})
    return rows,totals
def save(f,rows):
    with open(f,'w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':
    for group in sys.argv[1:]:
        views=[];stats=[]
        for i in read(group+'.json'):
            a,b=evaluate(i,group)
            views+=a;stats+=b
            print(i,b[0]['clear'],b[0]['bridge'],*[round(x[k] or 0,3) for k in ['bridge_recall','F1'] for x in b],flush=True)
        save(group+'_views.csv',views);save(group+'_cases.csv',stats)
