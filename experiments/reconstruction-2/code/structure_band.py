"""Controlled follow-up to structure_fit. All rules are shared across the three tracks."""
import numpy as np
from unittest.mock import patch
import cv2,sys
import structure_fit as sf
from structure_fit import torch, rgb, R, paths
from pathlib import Path


def band(b,i,mode):
    f=f"{i:02}.png"
    v=rgb(b/"video"/f)
    a=rgb(b/"A"/f)
    # Separate the low-frequency residual and the appearance of small structures.
    low=cv2.GaussianBlur(v-a,(0,0),6)
    hp=v-a-low
    if mode=="dc":
        y=a+hp
    else:
        # Preserve moderate changes shared across channels, reject very large local shifts.
        mag=np.mean(np.abs(low),axis=2,keepdims=True)
        y=a+low*np.exp(-np.square(mag/.12))+.75*hp
    return np.clip(y,0,1)


base_seed=sf.seed
def place(b,d,a,gen,o,pc,mode,g):
    count=len(pc["xyz"])
    stat=base_seed(b,d,a,gen,o,pc,mode)
    i=gen[-1]
    mask=np.load(o/"placement.npz")["mask"]
    depth=np.load(o/"placement.npz")["depth"]
    # Keep near structure crisp, downweight uncertain background surfaces.
    if g in ["E","P","L"]:
        src=np.load(b/"depth_layers.npy")[0]
        near=depth[mask]<.6*np.median(src)
        pc["opacity"][count:,0]=torch.as_tensor(np.where(near,.68,.19),device="cuda",dtype=torch.float32)
        stat["near_count"]=int(near.sum())
        if g in ["P","L"]:
            # Padding is synthetic. Attenuate only where an added surface can replace it.
            xyz=pc["xyz"][:count].cpu().numpy()
            uvz=xyz@a["K"][0].T
            u,v=(uvz[:,:2]/np.maximum(uvz[:,2:],.01)).T
            outside=(u<-3)|(v<-3)|(u>515)|(v>323)
            t=a["T"][i]
            pts=(xyz@t[:3,:3].T+t[:3,3])@a["K"][i].T
            x,y=np.floor(pts[:,:2]/np.maximum(pts[:,2:],.01)).astype(int).T
            ok=outside&(x>=0)&(y>=0)&(x<512)&(y<320)&(pts[:,2]>.01)
            x=x.clip(0,511)
            y=y.clip(0,319)
            replace=ok&mask[y,x]&(depth[y,x]<.6*np.median(src))
            pc["opacity"][torch.from_numpy(np.where(replace)[0]).cuda()]*=.03
            stat["padding"]=int(replace.sum())
    return stat


def go(n,g):
    mode={"D":"dc","E":"dc","P":"dc","L":"band","K":"band"}[g]
    def insert(b,d,a,gen,o,pc,unused):
        if g=="K":return dict(added=0)
        return place(b,d,a,gen,o,pc,mode,g)
    # Reuse the exact 120-step optimizer with only the placement and target changed.
    with patch.object(sf,"transfer",lambda b,i,_:band(b,i,mode)),patch.object(sf,"seed",insert):
        sf.fit(n,g,mode=mode,insert=True,method=Path(__file__))


if __name__=="__main__":
    for n in range(3):
        for g in sys.argv[1:]:go(n,g)
