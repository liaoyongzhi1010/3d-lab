"""One rule for every input, without GT. Keep the original depth and suppress inconsistent inner constraints."""
from shared import *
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
def find_gap(a,m):
    # Only enclosed holes or narrow notches in the unguided foreground.
    _,_,w,h=cv2.boundingRect(m)
    r=max(3,round(.10*max(w,h)))
    fill=cv2.morphologyEx(a,cv2.MORPH_CLOSE,disk(r))
    extra=(fill & (1-a) & m)
    inside=cv2.distanceTransform(m,cv2.DIST_L2,5)
    n,c,t,_=cv2.connectedComponentsWithStats(extra,connectivity=8)
    deep=np.bincount(c.ravel(),weights=(inside>6).ravel(),minlength=n)
    keep=(t[:,4]>=48)&(deep>=.35*t[:,4])
    keep[0]=False
    return keep[c]
def prepare(i):
    d=root/'data'/i;d.mkdir(exist_ok=True,parents=True)
    src,meta=reference(i)
    assert sha(src/'A.png')==read(src/'A.json')['rgb']
    assert meta['seed']==read(src/'A.json')['seed']
    cond=grid(np.array(Image.open(src/'raw.png').convert('RGBA')))
    m=(cond[:,:,:,3]>127).astype('uint8')
    a=grid(np.array(Image.open(src/'A.png').convert('RGB')))
    pair=[align(foreground(img),t) for img,t in zip(a,m)]
    masks=np.stack([p[0] for p in pair])
    reg=np.array([p[1] for p in pair])
    gaps=np.stack([find_gap(y,t) if s>=.7 else np.zeros_like(t,bool) for y,t,s in zip(masks,m,reg)])
    # Pool before dilation, so very fine openings still occupy a cell. One cell=8px.
    tile=gaps.reshape(6,40,8,40,8).mean((2,4))>=.125
    tile=np.stack([cv2.dilate(z.astype('uint8'),disk(2)) for z in tile])
    gate=np.array([cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
    coeff=.75*(1-gate)
    assert coeff.min()>=-1e-6 and coeff.max()<=.750001
    np.save(d/'strength.npy',coeff.astype('f'))
    np.savez_compressed(d/'gate.npz',gate=gate,aligned=masks,gaps=gaps)
    dump(d/'prep.json',dict(id=i,code=sha(Path(__file__)),raw=sha(src/'raw.png'),A=sha(src/'A.png'),seed=meta['seed'],
        strength=sha(d/'strength.npy'),occupancy=m.sum((1,2)).tolist(),gaps=gaps.sum((1,2)).tolist(),
        registration=reg.tolist(),avg=coeff.mean((1,2)).tolist(),affected=(gate>.5).sum((1,2)).tolist()))
if __name__=='__main__':
    for i in all_ids():prepare(i)
