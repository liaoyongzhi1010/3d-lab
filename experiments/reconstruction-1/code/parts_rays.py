"""Preserve every observed foreground ray in an additional common 3D surface."""
from pathlib import Path
import json
import torch
import numpy as np
import cv2
from PIL import Image
from four_way import predictor
from four_fuse import fit,render
from pipeline import cameras


@torch.inference_mode()
def source_depth(path):
    im=Image.open(path).convert('RGBA').resize((320,320),Image.Resampling.LANCZOS)
    valid=np.asarray(im.getchannel('A'))>127
    rgb=Image.new('RGB',im.size,(127,)*3)
    rgb.paste(im,mask=im.getchannel('A'))
    proc,model=predictor()
    val=proc(images=rgb,return_tensors='pt')['pixel_values'].cuda()
    disp=model(pixel_values=val).predicted_depth
    disp=torch.nn.functional.interpolate(disp[:,None],size=(320,320),
          mode='bicubic',align_corners=False)[0,0].cpu().numpy()
    lo,hi=np.quantile(disp[valid],[.01,.99])
    return valid,np.clip((hi-disp)/max(1.e-5,hi-lo),0,1).astype('f')


def tensor(x):
    return torch.as_tensor(x,device='cuda')


@torch.inference_mode()
def preserve(a):
    cv2.setNumThreads(1)
    from four_fuse import lattice
    mask,rel=source_depth(a.image)
    with np.load(a.out/'repairG'/str(a.seed)/'proxy.npz') as z:
        base,foreground=z['depth'],z['mask']
    with np.load(a.out/'fused3'/str(a.seed)/'proxy.npz') as z:
        images,m=z['depth'],z['mask']
    params=json.loads((a.out/'fused1'/str(a.seed)/'fuse.json').read_text())['affine']
    calibrated=np.stack([u*z+b for (u,b),z in zip(params,images)]).astype('f')
    views,intr=cameras()
    f=float(intr[0,0,0])
    # Estimate scale from the input-facing boundary of the rough 5/6 visual hull.
    xyz,pix,_=lattice()
    support=torch.zeros(len(xyz),device='cuda',dtype=torch.int8)
    for j,im in enumerate(m):
        support+=tensor(np.append(im.ravel(),False))[pix[j]].to(torch.int8)
    X,Y,Z=xyz[support>=5].T
    u=(160+f*Y/(2-X)).floor().long()
    v=(160-f*Z/(2-X)).floor().long()
    ok=(u>=0)&(u<320)&(v>=0)&(v<320)
    buf=X.new_full((320*320,),9.)
    buf.scatter_reduce_(0,v[ok]*320+u[ok],2-X[ok],'amin')
    rough=buf.view(320,320).cpu().numpy()
    scale,bias=fit(rel,rough,mask)
    scale=float(np.clip(scale,.15,.95))
    valid=mask&(rough<8)
    bias=float(np.median(rough[valid]-scale*rel[valid]))
    z0=np.clip(rel[mask]*scale+bias,1.2,2.8)
    # Along each input foreground ray, minimize robust projection disagreement
    # with the six independently observed masks and calibrated depth estimates.
    y,x=np.nonzero(mask)
    rays=tensor(np.stack([-np.ones(len(x)),(x+.5-160)/f,(160-y-.5)/f],-1).astype('f'))
    origin=tensor(np.array([2.,0,0],dtype='f'))
    offsets=torch.linspace(-.24,.24,33,device='cuda')
    costs=1.35*(offsets[None,:]/.24)**2
    points=origin+(tensor(z0)[:,None,None]+offsets[None,:,None])*rays[:,None,:]
    cost=costs.expand(len(x),-1).clone()
    for im,d,view in zip(m,calibrated,tensor(views)):
        cam=points@view[:3,:3].T+view[:3,3]
        q=(cam[:,:,:2]*f/cam[:,:,2:]+160).floor().long()
        idx=q[:,:,1].clamp(0,319)*320+q[:,:,0].clamp(0,319)
        dt=cv2.distanceTransform((~im).astype('uint8'),cv2.DIST_L2,3)
        miss=tensor(dt.ravel())[idx].sub(2).clamp(0,15)/15
        # Occluded samples behind another surface need no depth correction.
        front=(tensor(d.ravel())[idx]-cam[:,:,2]-.04).clamp(0,.14)/.14
        cost+=torch.where(tensor(im.ravel())[idx],front,miss)
        cost+=((q<0)|(q>=320)).any(-1)*2.
    pick=cost.argmin(1)
    z=np.zeros((320,320),np.float32)
    z[mask]=z0+offsets[pick].cpu().numpy()
    smooth=cv2.medianBlur(z,5)
    final=np.where(smooth[mask]>0,smooth[mask],z[mask])
    pts=origin+tensor(final)[:,None]*rays
    ids=[]
    for mat in tensor(intr@views[:,:3]):
        p=pts@mat[:,:3].T+mat[:3,3]
        col,row=(p[:,:2]/p[:,2:]).floor().long().T
        ids.append(torch.where((col>=0)&(col<320)&(row>=0)&(row<320),row*320+col,320*320))
    source=render(pts,torch.stack(ids),tensor(views))
    hit=source<8
    # Retain source-only foreground, and fuse depth on mutually visible surfaces.
    added=hit&~foreground
    fused=base.astype('f').copy()
    fused[added]=source[added]
    blend=hit&foreground&(source<base+.08)
    fused[blend]+=.6*np.clip(source[blend]-fused[blend],-.16,.08)
    assert np.isfinite(fused).all()
    np.savez_compressed(a.dest/'proxy.npz',depth=fused,mask=foreground|hit)
    np.savez_compressed(a.dest/'rays.npz',addition=added,depth=z,source=mask)
    return dict(input_points=len(x),added=added.sum((1,2)).tolist(),scale=scale,bias=bias,
          mean_abs_shift=float(np.mean(abs(final-z0))))
