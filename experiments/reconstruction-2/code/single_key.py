"""One group of new Gaussians initialized from a generated key view; no held RGB."""
import hashlib,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch,cv2
from structure_front import old_depth
import single_fit as f
rep=f.root/"results/single15/reports"
variants=["KBase","KVideo","KBand","KHalf"]
def spec():
    return dict(mode="single endpoint, no photographic references",sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            alpha=.90,width=.58,depth_ratio=.72,lowpass=10.,variants=variants)

def colours(tag,b,i):
    suffix=f"{i:02}.png"
    A=f.rgb(b/"A"/suffix)
    if tag=="KBase":return A
    V=f.rgb(f.pcdir(b)/"video"/suffix)
    if tag=="KVideo":return V
    with np.load(f.folder(b)/"maps"/f"{i:02}.npz") as maps:
        R=maps["base"]
        target=R+.60*maps["nei"][...,None]*(V-R)
    residual=cv2.GaussianBlur(V-target,(0,0),spec()["lowpass"])
    return np.clip(V-residual*{"KBand":1.,"KHalf":.5}[tag],0,1)

@torch.no_grad()
def coords(pc,b,d,a,i):
    K,T=a["K"][i],a["T"][i]
    front=np.load(b/"depth_layers.npy")[0]
    depth=old_depth(pc,K,T)
    mask=np.load(d/f"{i:02}.npz")["new"]
    y,x=np.where(mask)
    valid=mask & (depth>.12) & np.isfinite(depth)
    plane=(np.median(depth[valid]) if valid.any() else np.median(front))*spec()["depth_ratio"]
    rays=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T
    xyz=(rays*plane-T[:3,3])@T[:3,:3]
    h=xyz@a["K"][0].T
    u,v=(h[:,:2]/np.maximum(h[:,2:],.001)).T
    outside=(u< -2)|(u>514)|(v< -2)|(v>322)
    behind=xyz[:,2]>1.05*front[np.floor(v).astype(int).clip(0,319),np.floor(u).astype(int).clip(0,511)]
    keep=(outside|behind)&(xyz[:,2]>.08)
    return x[keep],y[keep],xyz[keep],float(plane),float(spec()["width"]*plane/np.sqrt(K[0,0]*K[1,1]))

def fit(n,test,which):
    k,b,d,a,gen,held=f.paths(n,test)
    out=f.folder(b)
    assert (out/"D_60/stats.json").exists()
    assert all(g in variants for g in which)
    assert f.check(b,a,gen,held)
    if test:
        lock=json.loads((rep/"key_lock.json").read_text())
        assert lock["spec"]==spec() and which==lock["groups"]
    t=f.start("key",10500)
    original=torch.load
    pc=original(b/"layers.pt",weights_only=True,map_location="cuda")
    x,y,xyz,z,r=coords(pc,b,d,a,gen[-1])
    N=len(y)
    if not (out/"key.json").exists():
        np.savez_compressed(out/"key.npz",x=x,y=y,xyz=xyz,z=z,r=r)
        f.report(t,out/"key.json",scene=k,added=N,depth=z,radius=r,sha=spec()["sha"])
    info=json.loads((out/"key.json").read_text())
    assert info["sha"]==spec()["sha"] and info["added"]==N
    with np.load(out/"key.npz") as check:
        assert np.allclose(check["xyz"],xyz)
    target=f.supervise
    for tag in which:
        dest=out/(tag+"_60")
        dest.mkdir(exist_ok=True)
        if (dest/"stats.json").exists():continue
        color=colours(tag,b,gen[-1])
        extra=dict(xyz=xyz,opacity=np.full((N,1),spec()["alpha"]),scaling=np.full((N,3),r),
            rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((color[y,x]-.5)/.28209479177387814)[:,None,:],
            features_rest=np.zeros((N,3,3)))
        def same(file,*args,**kw):
            if isinstance(file,Path) and file==b/"layers.pt":
                return {k:torch.cat([v,torch.as_tensor(extra[k],device=v.device,dtype=v.dtype)],dim=0) for k,v in pc.items()}
            return original(file,*args,**kw)
        def supervise(which,*args):
            assert which==tag
            return target("D",*args)
        def report(t,path,**kw):
            kw.update(added=N,key_sha=spec()["sha"])
            real_report(t,path,**kw)
        real_report=f.report
        with patch.object(torch,"load",same),patch.object(f,"supervise",supervise),patch.object(f,"report",report):
            f.run(n,test,[tag+"_60"])
if __name__=="__main__":
    if sys.argv[1]=="dev":fit(int(sys.argv[2]),False,variants)
    else:fit(int(sys.argv[2]),True,json.loads((rep/"key_lock.json").read_text())["groups"])
