"""A second hypothesis for the six new cases and the prior horse failure.
Treat missing regions as occlusions when adjacent views corroborate the part.
"""
import sys
import json
import numpy as np
import torch
import cv2
from parts_cases import tasks,record,reconstruct
from parts_base import wait,verify,guided
from pipeline import cameras
from four_fuse import lattice,render
from conflicts import expand


def examples(arm):
    for i,a in tasks([arm]):
        if i<6 or (i==9 and a.seed==2026):
            yield i,a


@torch.inference_mode()
def complete(a):
    cv2.setNumThreads(1)
    folder=a.out
    s=str(a.seed)
    with np.load(folder/'keepRays'/s/'rays.npz') as r:
        source,observed=r['source'],r['depth']
    with np.load(folder/'fused3'/s/'proxy.npz') as r:
        rel,masks=r['depth'],r['mask']
    params=json.loads((folder/'fused1'/s/'fuse.json').read_text())['affine']
    aligned=np.stack([u*z+b for (u,b),z in zip(params,rel)]).astype('f')
    with np.load(folder/'repairG'/s/'proxy.npz') as r:
        original,common=r['depth'],r['mask']
    xyz,pix,views=lattice()
    f=float(cameras()[1][0,0,0])
    x,y,z=xyz.T
    u=(160+f*y/(2-x)).floor().long()
    v=(160-f*z/(2-x)).floor().long()
    inside=(u>=0)&(v>=0)&(u<320)&(v<320)
    proj=(v.clamp(0,319)*320+u.clamp(0,319))
    def arr(x):
        return torch.as_tensor(x,device='cuda')
    dist=cv2.distanceTransform((~source).astype('uint8'),cv2.DIST_L2,3)
    dt=arr(dist.ravel())[proj]
    # A small slack absorbs the mismatch between generated and input cameras.
    close=inside&(dt<=10.)
    p=xyz[close]
    ids=pix[:,close]
    depth=arr(observed.ravel())[proj[close]]
    src=(dt[close]<=3.)
    wide=expand(arr(masks),2)
    def gather(t,i):
        return torch.cat([t.ravel(),t.new_zeros(1)])[ids[i]]
    hit=torch.stack([gather(mk,i) for i,mk in enumerate(wide)])
    count=hit.sum(0)
    adjacent=(hit&torch.roll(hit,1,0)).any(0)
    # A pair plus the input, or three views including a pair. Require depth
    # support in at least one camera. Penalize rather than require unanimity.
    ok=adjacent&((count>=3)|((count>=2)&src))
    near=torch.zeros_like(count)
    free=torch.zeros_like(count)
    for i,view in enumerate(views):
        z=p@view[2,:3]+view[2,3]
        d=gather(arr(np.where(masks[i],aligned[i],0)),i)
        near+=((d>0)&((d-z).abs()<.13)).long()
        free+=((d-z)>.11).long()
    near+=((depth>0)&((2-p[:,0]-depth).abs()<.15)).long()
    ok&=(near>=1)&(free<=1)
    assert ok.sum()>100
    shell=render(p[ok],ids[:,ok],views)
    # Project the same surface into all six views. Discard small disconnected
    # islands introduced by the projection. Preserve the global core.
    depth=original.astype('f').copy()
    output=common.copy()
    for j,(z,base,m) in enumerate(zip(shell,common,masks)):
        shellmask=z<8
        _,labels,stats,_=cv2.connectedComponentsWithStats((shellmask|base).astype('uint8'))
        select=(stats[:,-1]>=80)
        select[0]=False
        new=shellmask&select[labels]&~base
        output[j]|=new
        depth[j][new]=z[new]
        stable=output[j]&m
        depth[j][stable]+=.45*np.clip(aligned[j][stable]-depth[j][stable],-.15,.15)
    assert np.isfinite(depth).all()
    np.savez_compressed(a.dest/'proxy.npz',depth=depth,mask=output)
    return dict(added=(output&~common).sum((1,2)).tolist(),points=int(ok.sum()))


if __name__=='__main__':
    mode=sys.argv[1]
    for i,a in examples('jointRays'):
        if mode=='fit':
            record(a,'parts',complete)
        elif mode=='gen':
            wait(a.dest/'parts.json')
            record(a,'generate',guided)
            verify(a)
        elif mode=='mesh':
            reconstruct(a)
