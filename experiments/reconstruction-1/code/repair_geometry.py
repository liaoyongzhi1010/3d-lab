"""Fuse the first pass and localize regions that lack a 3D explanation."""
import time
from functools import lru_cache
import numpy as np
import cv2
from conflicts import project, audit, read_masks, from_rgb
from four_way import estimate,verify
from four_fuse import fuse
from four_refine import refine
from four_anchor import anchor
from repair_cases import cases,record


@lru_cache(None)
def grid():
    return project(224)


def detect(a):
    src=a.out/'A'/str(a.seed)/'fusion48'
    m=from_rgb(src,12)
    m2=from_rgb(src,20)
    alpha=read_masks(src)
    with np.load(a.dest/'proxy.npz') as z:
        proj=z['mask']
    # Conservative conflicts are supported by two foreground estimates.
    # Additional candidates are discrepant with the reprojected surface.
    hard=audit(m,grid(),3)&audit(m2,grid(),3)
    loose=audit(m,grid(),1)
    weight=[]
    for i in range(6):
        common=m[i]&m2[i]
        def far(x):
            return cv2.distanceTransform((~x).astype('uint8'),cv2.DIST_L2,3)>4
        extra=common&far(proj[i])
        missing=proj[i]&far(m[i]|alpha[i])
        candidates=extra|missing
        # High confidence corrections receive a wider receptive field.
        w=np.zeros((320,320),'f')
        for seed,score,limit,r in [(candidates,.51,52,12),(loose[i],.78,18,18),(hard[i],1.,6,25)]:
            region=cv2.dilate(seed.astype('uint8'),np.ones((5,5),'uint8'))
            count,ids,_,_=cv2.connectedComponentsWithStats(region)
            keep=np.bincount(ids[seed],minlength=count)>=limit
            region=keep[ids]
            if region.any():
                dist=cv2.distanceTransform((~region).astype('uint8'),cv2.DIST_L2,3)
                w=np.maximum(w,score*np.clip((r+15-dist)/15.,0.,1.))
        weight.append(w)
    weight=np.stack(weight)
    assert np.isfinite(weight).all()
    np.savez_compressed(a.dest/'regions.npz',hard=hard,loose=loose,weight=weight)
    return dict(hard=hard.sum((1,2)).tolist(),max_weight=float(weight.max()),
                coverage=float((weight>0).mean()))


if __name__=='__main__':
    cv2.setNumThreads(1)
    for i,a in cases(['A']):
        for _ in range(300):
            if (a.dest/'fusion48/scores.json').exists():
                break
            time.sleep(2)
        verify(a)
        for arm,stage,fn in [('perview1','estimate',estimate),('fused1','fuse',fuse),
                             ('fused3','refine',refine),('repairG','anchor',anchor),
                             ('repairG','detect',detect)]:
            a.arm=arm
            a.dest=a.out/arm/str(a.seed)
            record(a,stage,fn)
