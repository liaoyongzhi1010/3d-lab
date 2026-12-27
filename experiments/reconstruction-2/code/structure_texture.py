"""Control the amount of high frequency video supervision. Same camera schedule, no real target images."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import sys,cv2
from structure_front import sf,make,rgb,torch

def mixed(b,i,mode):
    a=rgb(b/"A"/f"{i:02}.png")
    v=rgb(b/"video"/f"{i:02}.png")
    low=cv2.GaussianBlur(v-a,(0,0),6)
    hp=v-a-low
    mag=np.mean(np.abs(low),axis=2,keepdims=True)
    offset=np.median(low.reshape(-1,3),axis=0)
    # Use the spatial median to remove the influence of uniform exposure shifts
    # in the confidence score, without directly shifting the image.
    err=np.mean(np.abs(low-offset),axis=2,keepdims=True)
    w=np.exp(-np.square(err/.085))
    if mode=="Q":
        w=np.exp(-np.square(mag/.12))
    return np.clip(a+.88*hp+w*low,0,1)


def place(b,d,a,gen,o,pc,mode):
    count=len(pc["xyz"])
    info=make(b,d,a,gen,o,pc,"U")
    m=np.load(o/"placement.npz")
    z=m["depth"][m["mask"]]
    near=z<.6*np.median(np.load(b/"depth_layers.npy")[0])
    # A coarse layer may affect source-hidden pixels only. Avoid hard cutouts.
    if mode in ["T1","T2"]:
        alpha=np.where(near,.85,.08)
        pc["opacity"][count:,0]=torch.as_tensor(alpha,device="cuda",dtype=torch.float32)
        v=rgb(b/"video"/f"{gen[-1]:02}.png")[m["mask"]]
        target=(v-.5)/.28209479177387814
        ix=torch.from_numpy(np.where(near)[0]).cuda()+count
        pc["features_dc"][ix,0,:]=torch.from_numpy(target[near]).cuda()
    return info


def go(n,g):
    assert g in ["Q","R","T1","T2"]
    # Only the auxiliary SSIM proportion changes in T2.
    def aux(a,b):
        return 2*sf.residual(a,b)-(a-b).abs().mean(0)
    with patch.object(sf,"transfer",lambda b,i,_:mixed(b,i,g)),patch.object(sf,"seed",place):
        sf.fit(n,g,mode=g,insert=True,method=Path(__file__),video_loss=aux if g=="T2" else None)

if __name__=="__main__":
    for n in range(3):
        for g in sys.argv[1:]:go(n,g)
