"""K from inspect58. Only the source for frozen depths differs for the new inputs."""
from common import *
from pipeline import cameras
import cv2
cv2.setNumThreads(1)
def disk(r):return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
def hull(m):
    q=np.zeros_like(m)
    p=cv2.findNonZero(m)
    if p is not None:cv2.fillConvexPoly(q,cv2.convexHull(p),1)
    return q
def foreground(x):
    b=np.concatenate([x[0],x[-1],x[:,0],x[:,-1]]).astype('f')
    mu=np.median(b,axis=0)
    def dist(a):return np.mean((a.astype('f')-mu)**2,axis=-1)**.5
    f=(dist(x)>max(12.,6*np.median(dist(b)))).astype('uint8')
    n,c,t,_=cv2.connectedComponentsWithStats(f,connectivity=8)
    keep=t[:,4]>=48;keep[0]=False
    return keep[c].astype('uint8')
def align(a,m):
    x,y,w,h=cv2.boundingRect(a);u,v,b,g=cv2.boundingRect(m)
    if min(w,h,b,g)<4:return np.zeros_like(m),0.
    z=cv2.warpAffine(a,np.array([[b/w,0,u-x*b/w],[0,g/h,v-y*g/h]],'f'),(320,320),flags=cv2.INTER_NEAREST)
    l= hull(z);r=hull(m)
    return z,float((l&r).sum()/max((l|r).sum(),1))
def relaxed(a,m):
    _,_,w,h=cv2.boundingRect(m)
    g=(cv2.morphologyEx(a,cv2.MORPH_CLOSE,disk(max(3,round(.10*max(w,h))))) & (1-a) & m)
    _,l,st,_=cv2.connectedComponentsWithStats(g,connectivity=8)
    keep=st[:,4]>=48
    keep[0]=False
    return keep[l]
def verify(i,candidates):
    p=base(i)/'raw.npz'
    assert sha(p)==read(base(i)/'depth.json')['archive']
    with np.load(p) as z:depth=z['depth']
    E,K=cameras()
    answer=np.zeros_like(candidates)
    # Half an 8px latent cell as projection tolerance.
    ex=[cv2.dilate(m.astype('uint8'),disk(4)) for m in candidates]
    for v,g in enumerate(candidates):
        y,x=np.where(g)
        if not len(x):continue
        d=depth[v,y,x]
        assert np.all(d>0)
        xyz=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K[v]).T
        xyz=(xyz*d[:,None]-E[v,:3,3])@E[v,:3,:3]
        hit=np.zeros(len(x),bool)
        for j in range(6):
            if j==v:continue
            uvz=(xyz@E[j,:3,:3].T+E[j,:3,3])@K[j].T
            u,t=np.floor(uvz[:,:2]/uvz[:,2:]).astype(int).T
            ok=(uvz[:,2]>.05)&(u>=0)&(u<320)&(t>=0)&(t<320)
            hit[ok]|=ex[j][t[ok],u[ok]]>0
        n,labels,st,_=cv2.connectedComponentsWithStats(g.astype('uint8'),connectivity=8)
        keep=np.bincount(labels[y,x],weights=hit,minlength=n)>=.35*st[:,4]
        keep[0]=False
        answer[v]=keep[labels]
    return answer
def prep(i,seed,d,check=True):
    assert read(d/'A.json')['seed']==seed and read(d/'A.json')['rgb']==sha(d/'A.png')
    # Same K projection test and gate as the 26-case run.
    m=(grid(np.array(Image.open(d/'raw.png').convert('RGBA')))[:,:,:,3]>127).astype('uint8')
    a=grid(np.array(Image.open(d/'A.png').convert('RGB')))
    pair=[align(foreground(img),t) for img,t in zip(a,m)]
    gaps=np.stack([relaxed(y,t) if s>=.7 else np.zeros_like(t,bool) for (y,s),t in zip(pair,m)])
    if check:gaps=verify(i,gaps)
    tag="" if check else "J-"
    tile=gaps.reshape(6,40,8,40,8).mean((2,4))>=.125
    tile=np.stack([cv2.dilate(z.astype('uint8'),disk(2)) for z in tile])
    gate=np.array([cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
    np.save(d/(tag+'strength.npy'),(.75*(1-gate)).astype('f'))

    dump(d/(tag+'mask.json'),dict(A=sha(d/'A.png'),strength=sha(d/(tag+'strength.npy')),gaps=gaps.sum((1,2)).tolist(),seed=seed))
    np.savez_compressed(d/(tag+'gate.npz'),gaps=gaps,gate=gate)
if __name__=='__main__':
    for batch in sys.argv[1:]:
        for i,n in items(batch):
            d=trial(i,n)
            if batch in ('counts','scans'):prep(i,n,d)
            if (d/'prior.npy').exists():assert sha(d/'strength.npy')==sha(d/'prior.npy')
            prep(i,n,d,False)
            match='K' if sha(d/'J-strength.npy')==sha(d/'strength.npy') else 'different'
            print(d.name,match,flush=True)
