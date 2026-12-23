"""Fuse only observed surfaces. Empty space inside the visual hull is not filled."""
import cv2
import numpy as np
import torch
from pipeline import cameras
from four_fuse import W, render


@torch.inference_mode()
def surfaces(a):
    import json
    cv2.setNumThreads(1)
    # Reuse v1's scale fits. They came only from the baseline views.
    folder = a.out/'fused1'/str(a.seed)
    params = json.loads((folder/'fuse.json').read_text())['affine']
    v,k = cameras()
    with np.load(a.out/'perview1'/str(a.seed)/'proxy.npz') as z:
        m,rel=z['mask'],z['depth']
    depth = np.array([s*d+b for (s,b),d in zip(params,rel)],np.float32)
    samples=[]
    for view,intr,di,mask in zip(v,k,depth,m):
        y,x=np.nonzero(mask)
        rays=np.column_stack([x+.5,y+.5,np.ones_like(y)])@np.linalg.inv(intr).T
        samples.append(((rays*di[y,x,None]-view[:3,3])@view[:3,:3]).astype('f'))
    p=np.vstack(samples)
    # Keep points consistent with silhouettes and remove floating occluders.
    support=np.zeros(len(p),int)
    front=np.zeros(len(p),int)
    corrections=np.zeros_like(p)
    weight=np.zeros(len(p),'f')
    for view,intr,di,mask in zip(v,k,depth,m):
        cam=p@view[:3,:3].T+view[:3,3]
        uv=cam@intr.T
        x,y=np.floor(uv[:,:2]/uv[:,2:]).astype(int).T
        valid=(x>=0)&(y>=0)&(x<W)&(y<W)
        x,y=x.clip(0,W-1),y.clip(0,W-1)
        wide=cv2.dilate(mask.astype('uint8'),np.ones((5,5),'uint8'))
        er=cv2.erode(mask.astype('uint8'),np.ones((5,5),'uint8'))
        support+=valid & (wide[y,x]>0)
        gap=di[y,x]-cam[:,2]
        front+=valid & (er[y,x]>0) & (gap>.08)
        agree=valid & mask[y,x] & (np.abs(gap)<.06)
        corrections+=((gap*agree)[:,None]*view[2,:3])
        weight+=agree
    keep=(support>=4)&(front==0)
    assert keep.sum()>500
    pts=p[keep]+corrections[keep]/np.maximum(1,weight[keep,None])
    pix=[]
    for mat in k@v[:,:3]:
        uv=pts@mat[:,:3].T+mat[:,3]
        x,y=np.floor(uv[:,:2]/uv[:,2:]).astype(int).T
        pix.append(np.where((x>=0)&(y>=0)&(x<W)&(y<W),y*W+x,W*W))
    surface=render(torch.tensor(pts,device='cuda'),torch.tensor(np.stack(pix),device='cuda'),
                   torch.tensor(v,device='cuda'))
    # Close sampling gaps. Avoid admitting isolated splats at deep silhouettes.
    masks=[]
    for d in surface:
        buf=cv2.morphologyEx(d,cv2.MORPH_OPEN,np.ones((5,5),'uint8'))
        _,ids,stats,_=cv2.connectedComponentsWithStats((buf<8).astype('uint8'))
        use=stats[:,-1]>=48
        use[0]=False
        mask=use[ids]
        assert mask.sum()>500
        d[:]=np.clip(buf,*np.quantile(buf[mask],[.01,.99]))
        masks.append(mask)
    masks=np.stack(masks)
    np.savez_compressed(a.dest/'proxy.npz',depth=np.where(masks,surface,0),mask=masks)
    np.save(a.dest/'surface-points.npy',pts)
    return dict(points=len(pts),candidate=len(p),forecast=masks.sum((1,2)).tolist())
