"""Local residual scale from a depth RGBA and a six-view preview. No class or truth inputs."""
from pathlib import Path
import cv2,numpy as np
from PIL import Image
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

def image(p,mode='RGB'):
    return np.array(Image.open(p).convert(mode)).reshape(3,320,2,320,-1).transpose(0,2,1,3,4).reshape(6,320,320,-1)

def weight(preview,depth):
    m=(image(depth,'RGBA')[...,3]>127).astype('uint8')
    pair=[align(foreground(v),t) for v,t in zip(image(preview),m)]
    gap=np.stack([relaxed(z,t) if score>=.7 else np.zeros_like(t,bool) for (z,score),t in zip(pair,m)])
    cell=gap.reshape(6,40,8,40,8).mean((2,4))>=.125
    tile=np.stack([cv2.dilate(a.astype('uint8'),disk(2)) for a in cell])
    g=np.stack([cv2.GaussianBlur(z.astype('f'),(5,5),.85) for z in tile])
    return (.75*(1-g)).astype('f'),gap
if __name__=='__main__':
    import csv
    base=Path('../inspect61')
    cases=sorted((base/'runs').glob('*/J-strength.npy'))
    assert len(cases)==42,len(cases)
    for path in cases:
        d=path.parent
        strength,gap=weight(d/'A.png',base/'data'/d.name.split('-')[0]/'raw.png')
        assert np.array_equal(strength,np.load(d/'J-strength.npy')),d
        assert np.array_equal(gap,np.load(d/'J-gate.npz')['gaps'])
    print('42/42 masks and spatial weights reproduced')
