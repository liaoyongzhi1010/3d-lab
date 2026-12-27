"""Depth-aware insertion with a source visibility check, using only frozen model outputs."""
import cv2
import numpy as np
import sys
from pathlib import Path
from unittest.mock import patch
import scene as sc
import structure_fit as sf
from structure_fit import torch, paths, R, rgb
from structure_band import base_seed,band


@torch.no_grad()
def old_depth(pc,K,T):
    fx,fy=sc.focal2fov(K[0,0],512),sc.focal2fov(K[1,1],320)
    P=sc.getProjectionMatrix(.01,100.,fx,fy,2*K[0,2]/512-1,2*K[1,2]/320-1).cuda().T
    V=torch.as_tensor(T,dtype=torch.float32,device="cuda").T
    C=-V[3,:3]@V[:3,:3].T
    z=pc["xyz"]@V[:3,2]+V[3,2]
    col=torch.stack([z,torch.ones_like(z),torch.zeros_like(z)],dim=-1)
    pz,alpha,_=sc.render_predicted(sc.render_cfg,pc,V,V@P,P,C,(fx,fy),(320,512),V.new_zeros((3,)),1,
                               override_color=col)["render"].cpu().numpy()
    return cv2.medianBlur(pz/np.maximum(alpha,.01),5)


def target(b,i,g):
    if g=="U":return band(b,i,"band")
    v=rgb(b/"video"/f"{i:02}.png")
    a=rgb(b/"A"/f"{i:02}.png")
    low=cv2.GaussianBlur(v-a,(0,0),7)
    mag=np.mean(np.abs(low),axis=2,keepdims=True)
    hp=v-a-low
    if g=="N":
        return np.clip(a+hp+low*np.exp(-np.square(mag/.12)),0,1)
    # A change shared over the image is less likely to be misplaced geometry.
    offset=np.median(low.reshape(-1,3),axis=0)
    err=np.abs(low-offset).mean(2,keepdims=True)
    score=np.exp(-np.square(err/.085))
    return np.clip(a+hp+low*score,0,1)


def make(b,d,a,gen,o,pc,g):
    i=gen[-1]
    K,T=a["K"][i],a["T"][i]
    z0=np.load(b/"depth_layers.npy")[0]
    initial=old_depth(pc,K,T)
    count=len(pc["xyz"])
    info=base_seed(b,d,a,gen,o,pc,g)
    m=np.load(o/"placement.npz")
    mask=m["mask"]
    y,x=np.where(mask)
    z=m["depth"][mask]
    near=z<.6*np.median(z0)
    new=z.copy()
    # Only move candidates that can still hide behind the measured source surface
    # or stay outside its field of view. No new photograph is consulted.
    rays=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T
    def back(depth):return (rays*depth[:,None]-T[:3,3])@T[:3,:3]
    proposal=np.minimum(z,np.maximum(.60*z,.93*initial[mask]))
    pt=back(proposal)
    q=pt@a["K"][0].T
    u,v=(q[:,:2]/np.maximum(q[:,2:],.01)).T
    off=(u<-2)|(u>514)|(v<-2)|(v>322)
    occ=pt[:,2]>1.06*z0[np.floor(v).astype(int).clip(0,319),np.floor(u).astype(int).clip(0,511)]
    good=(pt[:,2]>.05)&(off|occ)&(initial[mask]>.02)
    if g in ["U","N","X"]:good &= near
    new[good]=proposal[good]
    alpha=np.where(near,.76,.19)
    pc["opacity"][count:,0]=torch.as_tensor(alpha,device="cuda",dtype=torch.float32)
    pc["xyz"][count:]=torch.as_tensor(back(new),device="cuda",dtype=torch.float32)
    pc["scaling"][count:]*=torch.as_tensor(new/z,device="cuda")[:,None]
    np.savez_compressed(o/g/"insert.npz",y=y,x=x,original=z,updated=new,base=initial[mask])
    info["moved"]=int((new<z).sum())
    return info


def go(n,g):
    assert g in ["U","N","X","Y"]
    with patch.object(sf,"transfer",target),patch.object(sf,"seed",make):
        sf.fit(n,g,mode=g,insert=True,method=Path(__file__))


if __name__=="__main__":
    for n in range(3):
        for g in sys.argv[1:]:go(n,g)
