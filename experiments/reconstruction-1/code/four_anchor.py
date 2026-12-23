"""Use the measured input silhouette to constrain the common 3D field."""
import json
import sys
import numpy as np
from PIL import Image
import torch
from four_way import runs, record, verify


@torch.inference_mode()
def anchor(a):
    import cv2
    from pipeline import cameras
    from conflicts import expand
    from four_fuse import lattice, render
    cv2.setNumThreads(1)
    with np.load(a.out/'fused3'/str(a.seed)/'proxy.npz') as z:
        rel,mask=z['depth'],z['mask']
    affine=json.loads((a.out/'fused1'/str(a.seed)/'fuse.json').read_text())['affine']
    d=np.stack([s*r+b for (s,b),r in zip(affine,rel)]).astype('f')
    xyz,pix,views=lattice()
    wide=expand(torch.as_tensor(mask,device='cuda'),1)
    hits=torch.stack([torch.cat((mk.ravel(),mk.new_zeros(1)))[p] for mk,p in zip(wide,pix)])
    # Input camera is fixed by the pilot. No target silhouettes are read.
    mask0=np.asarray(Image.open(a.image).getchannel('A'))>127
    assert mask0.shape==(640,640)
    src=expand(torch.as_tensor(mask0[None],device='cuda'),6)[0]
    x,y,z=xyz.T
    f=2.*float(cameras()[1][0,0,0])
    u,v=(320+f*y/(2-x)).floor().long(),(320-f*z/(2-x)).floor().long()
    inside=(u>=0)&(v>=0)&(u<640)&(v<640)&src[v.clamp(0,639),u.clamp(0,639)]
    keep=(hits.sum(0)>=5)&inside
    pts,ids=xyz[keep],pix[:,keep]
    votes=torch.zeros(len(pts),device='cuda',dtype=torch.int16)
    for i,view in enumerate(views):
        target=np.where(mask[i],d[i],0).astype('f')
        front=torch.as_tensor(np.append(target.ravel(),np.float32(0)),device='cuda')
        votes+=((pts@view[2,:3]+view[2,3])<front[ids[i]]-.035).short()
    ok=votes<2
    z=render(pts[ok],ids[:,ok],views)
    new=z<8
    # Preserve local relief inside supported silhouettes. Use the common
    # surface for newly visible pixels and for boundary transitions.
    inside2d=np.stack([cv2.distanceTransform((m&n).astype('uint8'),cv2.DIST_L2,3)
                       for m,n in zip(mask,new)])
    weight=.75*np.clip(inside2d/6,0,1)
    depth=np.where(new,z+weight*np.clip(d-z,-.22,.22),0.)
    assert new.any((1,2)).all() and np.isfinite(depth).all()
    np.savez_compressed(a.dest/'proxy.npz',depth=depth,mask=new)
    return dict(occupied=len(pts),retained=int(ok.sum()),
                mask_iou=float((mask&new).sum()/(mask|new).sum()))


if __name__=='__main__':
    stage=sys.argv[1]
    for a in runs(['fused4']):
        if stage=='prepare':
            record(a,'anchor',anchor)
        elif stage=='generate':
            from repro_run import guided
            record(a,'generate',guided)
            verify(a)
        elif stage=='mesh':
            from cup_probe import reconstruct
            reconstruct(a)
        else:
            raise ValueError(stage)
