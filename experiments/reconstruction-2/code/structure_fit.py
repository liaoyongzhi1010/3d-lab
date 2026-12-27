"""Video detail transfer. Never load validation or held photographs."""
from wide15 import paths, torch, image, save, start, report, render, settings, decode, residual, root
from pathlib import Path
import numpy as np
import cv2, time, json, csv, sys, hashlib
from PIL import Image
from gate import project
from torch.nn import functional as F
R=root/"results/structure15"
W,H=512,320
cv2.setNumThreads(2)


def rgb(f):
    return np.asarray(Image.open(f).convert("RGB"),dtype="f")/255


def transfer(b,i,mode):
    f=f"{i:02}.png"
    v=rgb(b/"video"/f)
    if mode=="raw":
        return v
    x=rgb(b/"A"/f)
    # Preserve local detail but limit broad shifts in exposure/colour.
    err=cv2.GaussianBlur(v-x,(0,0),10)
    if mode=="detail":
        y=v-.70*err
    elif mode=="limit":
        y=v-err+.08*np.tanh(err/.08)
    else:
        raise ValueError(mode)
    return np.clip(y,0,1)


def seed(b,d,a,gen,o,pc,mode):
    i=gen[-1]
    z=np.load(o/f"z{i:02}.npy")
    Z=np.load(b/"depth_layers.npy")[0]
    K0=a["K"][0]
    K,T=a["K"][i],a["T"][i]
    s=np.load(d/f"{i:02}.npz")
    y,x=np.mgrid[:H,:W]
    xy=np.stack((x+.5,y+.5,np.ones_like(x)),2)
    zt=((xy@np.linalg.inv(K0).T)*Z[...,None])@T[2,:3]+T[2,3]
    proj,seen,edge=project(np.repeat(zt[...,None],3,2).astype("f"),Z,K0,K,T)
    assert np.array_equal(s["visible"],seen&~edge)
    src=proj[...,0]
    scale=np.median(src[s["visible"]]/z[s["visible"]])
    z=z*scale
    ray=xy@np.linalg.inv(K).T
    X=(ray*z[...,None]-T[:3,3])@T[:3,:3]
    q=X@K0.T
    u,v=(q[...,:2]/np.maximum(q[...,2:],.01)).transpose(2,0,1)
    a0=cv2.remap(Z,(u-.5).astype("f"),(v-.5).astype("f"),cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
    outside=(u<-2)|(u>W+2)|(v<-2)|(v>H+2)
    hidden=(X[...,2]>a0*1.06)
    closer=seen&(z<src*.85)
    ok=(outside|hidden)&((~seen)|edge|closer)&(X[...,2]>.05)
    ok=cv2.morphologyEx(ok.astype("uint8"),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
    assert ok.sum()>0
    points=X[ok]
    q=(points@T[:3,:3].T+T[:3,3])@K.T
    reproj=np.max(np.abs(q[:,:2]/q[:,2:]-xy[ok,:2]))
    assert reproj<1e-3
    colors=transfer(b,i,mode)[ok]
    scale_px=.68*z[ok]/np.sqrt(K[0,0]*K[1,1])
    N=len(points)
    extra=dict(xyz=points,opacity=np.full((N,1),.7),scaling=np.repeat(scale_px[:,None],3,axis=1),
         rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((colors-.5)/.28209479177387814)[:,None,:],
         features_rest=np.zeros((N,3,3)))
    for key,val in pc.items():
        pc[key]=torch.cat([val,torch.as_tensor(extra[key],device=val.device,dtype=val.dtype)],dim=0)
    np.savez_compressed(o/"placement.npz",mask=ok,closer=closer,depth=z,scale=scale)
    return dict(added=N,outside=int((ok&outside).sum()),nearer=int((ok&s["visible"]).sum()),
                scale=float(scale),reprojection=float(reproj))


def validate(b,d,a,gen,held,steps):
    assert len(gen)==25 and not set(gen)&set(held)
    files=[b/"source.png"]+[b/"A"/f"{j:02}.png" for j in gen[1:]]
    meta=json.loads((b/"video/complete.json").read_text())
    assert hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()==meta["sha256_inputs"]
    assert meta["seed"]==123
    cams=np.load(b/"video/cameras.npz")
    assert all(np.array_equal(cams[key],a[key][gen]) for key in ("K","T","timestamps"))
    rng=np.random.default_rng(123)
    seq=np.concatenate([rng.permutation(gen[1:]) for _ in range((steps+23)//24)])[:steps].tolist()
    with (d/"B/trace.csv").open() as f:assert [int(r["frame"]) for r in csv.DictReader(f)]==seq[:120]
    return seq


def fit(n,g,mode=None,insert=False,method=None,video_loss=None):
    k,b,d,a,gen,held=paths(n)
    o=R/k
    out=o/g
    out.mkdir(exist_ok=True,parents=True)
    if (out/"stats.json").exists(): return
    if mode is None: mode,insert={"F":("detail",False),"C":("limit",False),
                 "G":("detail",True),"J":("raw",True)}[g]
    seq=validate(b,d,a,gen,held,120)
    K,T=a["K"],a["T"]
    torch.cuda.empty_cache()
    t=start(g,12000)
    raw=torch.load(b/"layers.pt",weights_only=True,map_location="cuda")
    stats=seed(b,d,a,gen,o,raw,mode) if insert else dict(added=0)
    raw["opacity"]=torch.logit(raw["opacity"],eps=1e-6)
    raw["scaling"]=raw["scaling"].clamp_min(1e-8).log()
    adam=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=settings["lr"][name])
                           for name,x in raw.items()],eps=1e-8)
    src=image(b/"source.png")
    targets={i:torch.from_numpy(transfer(b,i,mode)).cuda().permute(2,0,1) for i in gen[1:]}
    with (out/"trace.csv").open("w") as log:
        print("step,frame,source,aux",file=log)
        for step,i in enumerate(seq,1):
            if step%12==0 and torch.cuda.mem_get_info()[0]<44000*2**20:
                torch.cuda.synchronize()
                time.sleep(.3)
            adam.zero_grad(set_to_none=True)
            pc=decode(raw)
            main=residual(render(pc,K[0],T[0]),src).mean()
            pred=render(pc,K[i],T[i])
            aux=(video_loss or residual)(pred,targets[i]).mean()
            loss=main+.5*aux
            assert torch.isfinite(loss)
            loss.backward()
            adam.step()
            print(step,i,main.item(),aux.item(),sep=",",file=log)
    with torch.no_grad():
        pc=decode(raw)
        assert all(torch.isfinite(x).all() for x in pc.values())
        for i in gen:
            save(render(pc,K[i],T[i]),out/f"{i:02}.png")
        torch.save({key:x.cpu() for key,x in pc.items()},out/"final.pt")
    report(t,out/"stats.json",scene=k,group=g,mode=mode,steps=len(seq),**stats,
           program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           variant=hashlib.sha256(method.read_bytes()).hexdigest() if method else None)


@torch.no_grad()
def export(n,g,final=False):
    k,b,d,a,gen,held=paths(n)
    out=d/g if g in ["B","S","T"] else R/k/g
    if g in ["B","S","T"]:
        dest=R/k/g
        dest.mkdir(exist_ok=True,parents=True)
    else:dest=out
    start(g,12000)
    pc=torch.load(out/"final.pt",weights_only=True,map_location="cuda")
    for i in (held if final else gen):
        save(render(pc,a["K"][i],a["T"][i]),dest/f"{i:02}.png")
    if g=="B":assert (dest/f"{gen[-1]:02}.png").read_bytes()==(out/f"{gen[-1]:02}.png").read_bytes()


if __name__=="__main__":
    for n in range(3):
        for g in sys.argv[2:]:
            if sys.argv[1]=="fit":fit(n,g)
            else:
                assert sys.argv[1] in ["export","held"]
                export(n,g,sys.argv[1]=="held")
