"""One source photograph and one fixed point-conditioned video. No evaluation imports."""
import hashlib,json,sys,time,csv
from pathlib import Path
import numpy as np
import torch,cv2
from structure_fit import render,decode,image,residual,settings,report,start,save,rgb
from prepare import root
from gate import project, temporal, error
from extend_inputs import pcdir
from facade_data import paths as dev_paths
from facade_data import tracks as dev_tracks

cv2.setNumThreads(2)
DEV=[0,1,3,4,5,7,8]
def paths(n,test):
    if test:
        import final_tracks as ft
        assert n in list(map(int,(ft.reports/"chosen.txt").read_text().split()))
        return ft.paths(n)
    return dev_paths(n)

def folder(b):
    return b/"single"

def check(b,a,gen,held):
    p=pcdir(b)
    meta=json.loads((p/"video/complete.json").read_text())
    assert meta["seed"]==123 and meta["scene"]==b.name
    assert not set(gen)&set(held) and len(set(gen))==25 and len(held)==3
    assert (p/"source.png").read_bytes()==(b/"source.png").read_bytes()
    inputs=[p/"source.png"]+[p/"A"/f"{j:02}.png" for j in gen[1:]]
    assert meta["sha256_inputs"]==hashlib.sha256(b"".join(x.read_bytes() for x in inputs)).hexdigest()
    cam=np.load(p/"video/cameras.npz")
    assert cam["indices"].tolist()==gen
    assert all(np.array_equal(cam[t],a[t][gen]) for t in ("K","T","timestamps"))
    assert meta["options"]["ddim_steps"]==50
    return meta

def prior(A,v,n):
    # Continue the mean colour near the visible frontier over horizontal openings.
    x=np.broadcast_to(np.arange(A.shape[1]),v.shape)
    if n[:,:256].sum()>n[:,256:].sum():x=511-x
    end=np.where(v,x,0).max(1).reshape(-1,1)
    strip=(x>=end-40)&(x<end-4)&v
    mean=(A*strip[...,None]).sum(1)/np.maximum(strip.sum(1)[:,None],1)
    delta=mean[:,None,:]-A
    w=np.clip((x-end)/40,0,1)*np.minimum(strip.sum(1)[:,None]/18,1)
    w*=np.exp(-(np.abs(delta).mean(2)/.20)**2)
    return np.clip(A+.80*n[...,None]*cv2.GaussianBlur((w[...,None]*delta).astype("f"),(0,0),14),0,1)

def prepare(n,test):
    k,b,d,a,gen,held=paths(n,test)
    meta=check(b,a,gen,held)
    out=folder(b)/"maps"
    out.mkdir(exist_ok=True,parents=True)
    if (out/"info.json").exists():return
    tic=time.monotonic()
    src=rgb(b/"source.png")
    z=np.load(b/"depth_layers.npy")[0]
    v={i:rgb(pcdir(b)/"video"/f"{i:02}.png") for i in gen[1:]}
    for j,i in enumerate(gen[1:],1):
        A=rgb(b/"A"/f"{i:02}.png")
        ref,seen,edge=project(src,z,a["K"][0],a["K"][i],a["T"][i])
        mask=np.load(d/f"{i:02}.npz")
        new,vis=mask["new"],mask["visible"]
        assert np.array_equal(vis,seen&~edge) and np.array_equal(new,~seen&~edge)
        check0=np.exp(-error(v[i],ref)/.08)
        check1=np.mean([temporal(v[i],v[gen[l]]) for l in (j-1,j+1) if 0<l<len(gen)],axis=0)
        base=prior(A,vis,new)
        distance=cv2.GaussianBlur(np.abs(base-v[i]).mean(2),(0,0),6)
        check1*=np.exp(-(distance/.22)**2)
        np.savez(out/f"{i:02}.npz",base=base.astype("f"),src=check0.astype("f"),nei=check1.astype("f"))
    (out/"info.json").write_text(json.dumps(dict(scene=k,seconds=time.monotonic()-tic,
        sha256=meta["sha256_inputs"],video_hash=hashlib.sha256(b"".join((pcdir(b)/"video"/f"{i:02}.png").read_bytes() for i in gen[1:])).hexdigest())))
    print("maps",k,flush=True)

def supervise(group,lam,arrays):
    A,V,base,vis,new,src,nei=arrays
    if group=="B":return V
    if group=="Self":return A
    if group=="Prior":return base
    if group=="NoBase":base=A
    if group in ("C","NoSrc"):src=1.
    if group in ("C","NoNei"):nei=1.
    # Pixel confidence controls the interpolation of frozen pseudo-targets.
    w=.08*vis*src+lam*new*nei
    return base+w*(V-base)

def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device="cuda").permute(2,0,1)

def run(n,test,groups):
    k,b,d,a,gen,held=paths(n,test)
    meta=check(b,a,gen,held)
    out=folder(b)
    assert (out/"maps/info.json").is_file()
    seq=np.random.default_rng(123)
    seq=np.concatenate([seq.permutation(gen[1:]) for _ in range(5)]).tolist()
    t=start("setup",10500)
    K,T=a["K"],a["T"]
    inputs={}
    for i in gen[1:]:
        fn=f"{i:02}"
        m=np.load(d/(fn+".npz"))
        with np.load(out/"maps"/(fn+".npz")) as z:
            inputs[i]=(image(b/"A"/(fn+".png")),image(pcdir(b)/"video"/(fn+".png")),
                       tensor(z["base"]),*[torch.as_tensor(x,device="cuda")[None] for x in
                         (m["visible"],m["new"],z["src"],z["nei"])])
    src=image(b/"source.png")
    setup_seconds=time.monotonic()-t
    for tag in groups:
        group,level=tag.split("_")
        lam=int(level)/100
        dest=out/tag
        dest.mkdir(exist_ok=True)
        if (dest/"stats.json").exists():continue
        t=start(tag,9000)
        ys={i:supervise(group,lam,x) for i,x in inputs.items()}
        pc=torch.load(b/"layers.pt",weights_only=True,map_location="cuda")
        xyz=pc["xyz"].detach().clone()
        pc["opacity"]=torch.logit(pc["opacity"],eps=1e-6)
        pc["scaling"]=pc["scaling"].clamp_min(1e-8).log()
        opt=torch.optim.Adam([dict(params=[x.requires_grad_(True)],lr=settings["lr"][name])
                              for name,x in pc.items()],eps=1.e-8)
        with (dest/"trace.csv").open("w") as log:
            print("step,frame,source,aux",file=log)
            for step,i in enumerate(seq,1):
                opt.zero_grad(set_to_none=True)
                model=decode(pc)
                main=residual(render(model,K[0],T[0]),src).mean()
                aux=residual(render(model,K[i],T[i]),ys[i]).mean()
                loss=main+.5*aux
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                with torch.no_grad():pc["xyz"].lerp_(xyz,.07)
                print(step,i,main.item(),aux.item(),sep=",",file=log)
        with torch.no_grad():
            model=decode(pc)
            assert all(torch.isfinite(x).all() for x in model.values())
            for i in [0,gen[-1]]+held:
                save(render(model,K[i],T[i]),dest/f"{i:02}.png")
            save(ys[gen[-1]],dest/"target.png")
            torch.save({key:x.cpu() for key,x in model.items()},dest/"final.pt")
        report(t,dest/"stats.json",scene=k,group=tag,seed=123,added=0,steps=len(seq),
               count=len(xyz),shared_input_seconds=setup_seconds,sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               inputs=meta["sha256_inputs"])

if __name__=="__main__":
    op,split,nums,*groups=sys.argv[1:]
    for n in map(int,nums.split(",")):
        if op=="prepare":prepare(n,split=="test")
        elif op=="fit":run(n,split=="test",groups)
        else:raise ValueError(op)
