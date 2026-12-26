"""Use only the real source and cached generated frames. No evaluation dependencies."""
from pathlib import Path
import os,sys,time,json
import cv2 as cv
import numpy as np
from prepare import root,cfg,gen,H,W

cv.setNumThreads(3)
yy,xx=np.mgrid[:H,:W].astype("f")
grid=np.dstack((xx,yy))
kernel=np.ones((3,3),np.uint8)

def read(p):
    x=cv.imread(str(p))
    if x is None:raise FileNotFoundError(p)
    return np.float32(x)/255

def point_project(src,depth,K0,K,T):
    # Pixel centres measured from the top-left edge. Four-neighbour splat, then z-test.
    rays=np.stack([xx.ravel()+.5,yy.ravel()+.5,np.ones(H*W)])
    xyz=(T[:3,:3]@np.linalg.inv(K0)@rays)*depth.reshape(1,-1)+T[:3,3:]
    u,v,z=K@xyz
    valid=(z>1e-4)&(depth.ravel()>0)&np.isfinite(xyz).all(0)
    u,v=u/np.maximum(z,1e-4)-.5,v/np.maximum(z,1e-4)-.5
    zb=np.full(H*W,np.inf)
    splats=[]
    for dx,dy in [(0,0),(1,0),(0,1),(1,1)]:
        x=np.floor(u).astype(int)+dx
        y=np.floor(v).astype(int)+dy
        w=(1-abs(u-x))*(1-abs(v-y))
        j=np.flatnonzero(valid&(x>=0)&(x<W)&(y>=0)&(y<H)&(w>1e-5))
        i=y[j]*W+x[j]
        np.minimum.at(zb,i,z[j])
        splats.append((i,j,w[j]))
    rgb=np.zeros((H*W,3))
    denom=np.zeros(H*W)
    for i,j,w in splats:
        good=z[j]<=1.015*zb[i]
        i,j,w=i[good],j[good],w[good]
        np.add.at(denom,i,w)
        np.add.at(rgb,i,src.reshape(-1,3)[j]*w[:,None])
    col=(rgb/np.maximum(denom[:,None],1e-8)).reshape(H,W,3).astype("f")
    Z=zb.reshape(H,W).astype("f")
    seen=np.isfinite(Z)
    Z[~seen]=0
    edge=(cv.dilate(Z,kernel)-cv.erode(Z,kernel))>.06*np.maximum(Z,.01)
    edge=cv.dilate(edge.astype("uint8"),kernel).astype(bool)
    return col,seen,edge

def project(src,depth,K0,K,T):
    import ctypes as ct
    src=np.ascontiguousarray(src,dtype="f")
    assert src.shape==(H,W,3) and depth.shape==(H,W) and np.isfinite(depth).all()
    rays=np.stack([xx.ravel()+.5,yy.ravel()+.5,np.ones(H*W)])
    xyz=(T[:3,:3]@np.linalg.inv(K0)@rays)*depth.reshape(1,-1)+T[:3,3:]
    u,v,z=K@xyz
    q=np.column_stack([u/np.maximum(z,.01)-.5,v/np.maximum(z,.01)-.5,z,depth.ravel()]).astype("d")
    assert q.flags.c_contiguous and np.isfinite(q).all()
    Z=np.full((H,W),np.inf,dtype="f")
    col=np.zeros_like(src)
    fn=ct.CDLL(str(root/"cache/zmesh.so")).zmesh
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4
    fn.restype=None
    fn(H,W,q.ctypes.data,src.ctypes.data,Z.ctypes.data,col.ctypes.data)
    # Retain isolated source samples where triangles were rejected at a depth jump.
    X,Y=np.rint(q[:,:2]).astype(int).T
    j=np.flatnonzero((X>=0)&(X<W)&(Y>=0)&(Y<H)&(z>.01)&(depth.ravel()>0)&(depth.ravel()<1.6*z))
    j=j[~np.isfinite(Z[Y[j],X[j]])]
    dst=Y[j]*W+X[j]
    order=np.lexsort((z[j],dst))
    sel=j[order[np.unique(dst[order],return_index=True)[1]]]
    Z[Y[sel],X[sel]]=z[sel]
    col[Y[sel],X[sel]]=src.reshape(-1,3)[sel]
    seen=np.isfinite(Z)
    Z[~seen]=0
    edge=(cv.dilate(Z,kernel)-cv.erode(Z,kernel))>.06*np.maximum(Z,.01)
    edge=cv.dilate(edge.astype("uint8"),kernel).astype(bool)
    return col,seen,edge

def blur(x):return cv.GaussianBlur(x,(5,5),1.)
def error(x,y):
    # Local colour and high-frequency residual, both in [0,1] RGB units.
    return blur(np.abs(x-y).mean(2))+.75*blur(np.abs((x-blur(x))-(y-blur(y))).mean(2))

def temporal(a,b):
    gray=lambda x:cv.cvtColor((x*255).round().astype("uint8"),cv.COLOR_BGR2GRAY)
    a8,b8=gray(a),gray(b)
    flow=lambda x,y:cv.calcOpticalFlowFarneback(x,y,None,.5,4,15,4,5,1.2,0)
    f=flow(a8,b8)
    q=grid+f
    inside=(q[:,:,0]>=0)&(q[:,:,0]<W-1)&(q[:,:,1]>=0)&(q[:,:,1]<H-1)
    warp=lambda x:cv.remap(x,q,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    cycle=np.linalg.norm(f+warp(flow(b8,a8)),axis=2)
    return np.where(inside&(cycle<=1.5),np.exp(-cycle**2-error(a,warp(b))/.06),0)

def main(k):
    t=time.monotonic()
    d=root/"results"/cfg["version"]/k
    v=d/"video"
    assert (v/"complete.json").exists()
    out=d/"gates";out.mkdir(exist_ok=True)
    source=read(d/"source.png")
    depth=np.load(d/"depth_layers.npy")[0]
    a=np.load(v/"cameras.npz")
    frames=[source]+[read(v/f"{i:02}.png") for i in gen[1:]]
    for n,i in enumerate(gen[1:],1):
        y=frames[n]
        ref,seen,edge=project(source,depth,a["K"][0],a["K"][n],a["T"][n])
        obs=np.exp(-error(ref,y)/.08)
        neighbors=[temporal(y,frames[m]) for m in (n-1,n+1) if 1<=m<len(gen)]
        new=.6*np.mean(neighbors,0)
        boundary=np.where(edge,.2,1.)
        valid=np.isfinite(y).all(2)
        def mix(a,b):return np.float32(valid*boundary*np.where(seen,a,b))
        maps=dict(B=valid.astype("f"),C=mix(1.,.5),D=mix(obs,new),
                  fixed_source=mix(1.,new),fixed_neighbor=mix(obs,.5))
        np.savez_compressed(out/f"{i:02}.npz",seen=seen,edge=edge,**maps)
        cv.imwrite(str(out/f"{i:02}.png"),cv.applyColorMap(np.uint8(maps["D"]*255),cv.COLORMAP_VIRIDIS))
        cv.imwrite(str(out/f"warp_{i:02}.png"),np.uint8(np.clip(ref*255,0,255)))
        print(i,seen.mean(),edge.mean(),maps["D"].mean(),flush=True)
    (out/"timing.json").write_text(json.dumps(dict(seconds=time.monotonic()-t,peak_alloc_MiB=0)))
if __name__=="__main__":main(sys.argv[1])
