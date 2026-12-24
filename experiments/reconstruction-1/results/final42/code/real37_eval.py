# Replay subset from real37_eval.py
from pipeline import LAB,cameras
from pathlib import Path
from PIL import Image
import json,time,hashlib,csv,sys
import torch,numpy as np,cv2
def mask(im):
    # For evaluation only. All channels enter equally. No color or class is specified.
    border=np.concatenate([im[0],im[-1],im[:,0],im[:,-1]])
    base=np.median(border,axis=0)
    dist=lambda x: np.mean((x.astype('f')-base)**2,axis=-1)**.5
    fg=dist(im)>max(12.,6*np.median(dist(border)))
    n,l,st,_=cv2.connectedComponentsWithStats(fg.astype('uint8'),connectivity=8)
    keep=st[:,4]>=48;keep[0]=False
    return keep[l]
def parts(m):
    _,_,st,_=cv2.connectedComponentsWithStats(m.astype('uint8'),connectivity=8)
    n=st[1:,4]; assert len(n)>0
    num,_,inside,_=cv2.connectedComponentsWithStats((~m).astype('uint8'),connectivity=4)
    holes=sum(1 for x,y,w,h,a in inside[1:] if x>0 and y>0 and x+w<320 and y+h<320 and a>=90)
    return dict(pixels=int(n.sum()),pieces=len(n),off_frac=float(1-n.max()/n.sum()),holes=holes)
def ft(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
@torch.inference_mode()
def agreement(masks):
    # For each foreground pixel: does a single position along its ray project into foreground
    # in >=4 of 5 other cameras? Use 144 samples covering the normalized object.
    e,k=map(ft,cameras())
    A=k@e[:,:3,:]
    depth=torch.linspace(.9,3.1,144,device='cuda')
    masks0=torch.as_tensor(np.stack(masks).astype("uint8"),device="cuda")
    masks1=torch.as_tensor(np.stack([cv2.dilate(m.astype('uint8'),np.ones((3,3),np.uint8)) for m in masks]),device='cuda')
    masks2=torch.as_tensor(np.stack([cv2.dilate(m.astype('uint8'),np.ones((7,7),np.uint8)) for m in masks]),device='cuda')
    diag=[];panels=[]
    for j,m in enumerate(masks):
        y,x=np.where(m)
        uv=ft(np.stack([x+.5,y+.5,np.ones_like(y)],1))
        rays=uv@torch.linalg.inv(k[j]).T@e[j,:3,:3]
        centre=-e[j,:3,3]@e[j,:3,:3]
        r0=[];r1=[];r2=[]
        for chunk in rays.split(4096):
            p=chunk[:,None,:]*depth[None,:,None]+centre
            h1=torch.zeros(p.shape[:2],dtype=torch.uint8,device='cuda')
            h0=torch.zeros_like(h1);h2=torch.zeros_like(h1)
            for i in range(6):
                if i==j:continue
                uvz=p@A[i,:,:3].T+A[i,:,3]
                idx=(uvz[...,:2]/uvz[...,2:3]).floor().long()
                u,v=idx.unbind(-1)
                valid=(uvz[...,2]>.05)&(u>=0)&(v>=0)&(u<320)&(v<320)
                u=u.clamp(0,319);v=v.clamp(0,319)
                h0+=masks0[i,v,u]*valid
                h1+=masks1[i,v,u]*valid
                h2+=masks2[i,v,u]*valid
            r0.append(h0.amax(1));r1.append(h1.amax(1));r2.append(h2.amax(1))
        t=torch.cat(r0).cpu().numpy();a=torch.cat(r1).cpu().numpy();b=torch.cat(r2).cpu().numpy()
        assert (t<=a).all() and (a<=b).all()
        diag.append(dict(err0=float((t<5).mean()),err1=float((a<5).mean()),err3=float((b<5).mean()),err1_relaxed=float((a<4).mean()),**parts(m)))
        out=np.zeros((320,320,3),dtype='uint8')+[20,37,53]
        out[y,x]=np.where((a>=5)[:,None],np.array([111,214,195]),np.array([255,110,92]))
        panels.append(out.astype('uint8'))
    grid=np.array(panels).reshape(3,2,320,320,3).transpose(0,2,1,3,4).reshape(960,640,3)
    return diag,grid
