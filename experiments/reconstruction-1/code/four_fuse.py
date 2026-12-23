"""Fuse the six predicted maps in a common frame. No target geometry or target pose files."""
from functools import lru_cache
import numpy as np
import torch
import cv2
from conflicts import project, expand
from pipeline import cameras

RES = 192
W = 320
EMPTY = 9.


@lru_cache(None)
def lattice():
    r = ((torch.arange(RES,device='cuda')+.5)/RES*2-1)*.9
    return torch.cartesian_prod(r,r,r),project(RES),torch.tensor(cameras()[0],device='cuda')


def render(points, idx, views):
    images=[]
    for p,v in zip(idx,views):
        z = points@v[2,:3]+v[2,3]
        buf = z.new_full((W*W+1,),EMPTY)
        buf.scatter_reduce_(0,p.long(),z,'amin')
        im = buf[:-1].view(W,W).cpu().numpy()
        # Close single-pixel sampling gaps in the front surface.
        im = cv2.morphologyEx(im,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        images.append(cv2.medianBlur(im,3))
    return np.stack(images)


def fit(d,z,mask):
    keep = (z<EMPTY)&mask
    assert keep.sum()>80
    x,y = d[keep],z[keep]
    # Match the two central quantiles instead of metric depth from a scan.
    a,b = np.quantile(x,[.1,.9])
    l,h = np.quantile(y,[.1,.9])
    scale = (h-l)/max(b-a,.1)
    offset = np.median(y-scale*x)
    return float(scale),float(offset)


@torch.inference_mode()
def fuse(a):
    cv2.setNumThreads(1)
    with np.load(a.out/'perview1'/str(a.seed)/'proxy.npz') as data:
        d,m = data['depth'],data['mask']
    xyz,pix,v = lattice()
    wide=expand(torch.as_tensor(m,device='cuda'),1)
    hits=torch.stack([torch.cat((mk.ravel(),mk.new_zeros(1)))[p] for mk,p in zip(wide,pix)])
    keep=hits.sum(0)>=5
    pts,ids=xyz[keep],pix[:,keep]
    rough=render(pts,ids,v)
    # Reject space in front of a measured surface. Require two independent votes.
    votes=torch.zeros(len(pts),device='cuda',dtype=torch.int16)
    params=[]
    for i,view in enumerate(v):
        s,b=fit(d[i],rough[i],m[i])
        params.append([s,b])
        target=np.where(m[i],s*d[i]+b,0).astype('f')
        front=torch.as_tensor(np.append(target.ravel(),np.float32(0)),device='cuda')
        votes += ((pts@view[2,:3]+view[2,3]) < front[ids[i]]-.035).short()
    ok=votes<2
    surface=render(pts[ok],ids[:,ok],v)
    mask=surface<EMPTY
    assert mask.any((1,2)).all()
    np.savez_compressed(a.dest/'proxy.npz',depth=np.where(mask,surface,0),mask=mask)
    return dict(affine=params, before=len(pts), after=int(ok.sum()),resolution=RES,
                foreground=mask.sum((1,2)).tolist())
