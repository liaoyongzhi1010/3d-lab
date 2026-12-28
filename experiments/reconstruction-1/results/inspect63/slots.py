"""Post-hoc evaluation. Only GT and TGS define the tested region. No generator imports."""
from pathlib import Path
import cv2,csv,hashlib,numpy as np
from PIL import Image
from statistics import mean
cv2.setNumThreads(1)
base=Path('../inspect61')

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

def image(p,mode='RGB'):
    return np.array(Image.open(p).convert(mode)).reshape(3,320,2,320,-1).transpose(0,2,1,3,4).reshape(6,320,320,-1)
def measure():
    records=[]
    for b in sorted((base/'runs').iterdir()):
        i,s=b.name.split('-')
        q=base/'truth'/i/'masks.npz'
        if not q.exists():continue
        gt=np.load(q)['truth'].astype('uint8')
        depth=(image(base/'data'/i/'raw.png','RGBA')[...,3]>127).astype('uint8')
        pre={k:image(b/(k+'.png')) for k in 'AFJ'}
        for v,t in enumerate(gt):
            gap=relaxed(t,depth[v]) # Same width definition, measured from GT alone
            around=(cv2.dilate(gap.astype('uint8'),disk(8))>0)&(t>0)
            for a,img in pre.items():
                mask=foreground(img[v])
                for mode,m in [('camera',mask),('box',align(mask,t)[0])]:
                    records.append(dict(id=i,seed=s,view=v+1,arm=a,mode=mode,inside=int(gap.sum()),filled=int((gap & (m>0)).sum()),rim=int(around.sum()),missing=int((around & (m==0)).sum())))
    assert len(records)==1080,len(records)
    with open('slots.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    for n in sorted(set(r['id'] for r in records)):
        res=[n]
        for mode in ['camera','box']:
            for a in 'AFJ':
                sub=[r for r in records if r['id']==n and r['mode']==mode and r['arm']==a]
                t=lambda k:sum(z[k] for z in sub)
                res.append('/'.join(str(round(t(a)/t(b)*100,1)) if t(b) else '-' for a,b in [('filled','inside'),('missing','rim')]))
        print(*res)
if __name__=='__main__':measure()
