"""Secondary controlled experiment: one insertion, same colour and geometry for all arms."""
import sys,hashlib,json,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from structure_front import old_depth
import single_fit as f
from final_tracks import paths,reports,root,freeze

def spec():
    return dict(primary="unchanged, see lock.json",secondary="capacity, exploratory",
        contrasts=["DenseD vs D","DenseD vs DenseB","DenseD vs DenseC","DenseD vs DensePrior"],
        added="one point per admissible new terminal pixel at the rendered depth",
        colour="initial Flash3D terminal image",alpha=.35,radius=.68,seed=123,
        sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

def indices():
    return list(map(int,(reports/"chosen.txt").read_text().split()))

def arms():
    level=(reports/"level.txt").read_text().strip()
    return [g+"_"+level for g in ["B","C","Prior","D"]]

@torch.no_grad()
def insert(pc,b,d,a,i):
    K,T=a["K"][i],a["T"][i]
    front=np.load(b/"depth_layers.npy")[0]
    z=old_depth(pc,K,T)
    y,x=np.where(np.load(d/f"{i:02}.npz")["new"] & (z>.12) & np.isfinite(z))
    Z=z[y,x]
    rays=np.stack([x+.5,y+.5,np.ones(len(x))],1)@np.linalg.inv(K).T
    xyz=(rays*Z[:,None]-T[:3,3])@T[:3,:3]
    h=xyz@a["K"][0].T
    u,v=(h[:,:2]/np.maximum(h[:,2:],.001)).T
    outside=(u< -2)|(u>514)|(v< -2)|(v>322)
    behind=xyz[:,2]>1.05*front[np.floor(v).astype(int).clip(0,319),np.floor(u).astype(int).clip(0,511)]
    keep=(outside|behind)&(xyz[:,2]>.08)
    y,x,Z,xyz=y[keep],x[keep],Z[keep],xyz[keep]
    size=spec()["radius"]*Z/np.sqrt(K[0,0]*K[1,1])
    N=len(y)
    color=f.rgb(b/"A"/f"{i:02}.png")[y,x]
    extra=dict(xyz=xyz,opacity=np.full((N,1),spec()["alpha"]),scaling=np.repeat(size[:,None],3,axis=1),
        rotation=np.tile([1.,0,0,0],(N,1)),features_dc=((color-.5)/.28209479177387814)[:,None,:],
        features_rest=np.zeros((N,3,3)))
    for key,val in pc.items():
        pc[key]=torch.cat([val,torch.as_tensor(extra[key],device=val.device,dtype=val.dtype)],dim=0)
    return x,y,Z

def fit(n):
    assert json.loads((reports/"capacity_lock.json").read_text())==spec()
    k,b,d,a,gen,held=paths(n)
    assert all((f.folder(b)/tag/"stats.json").exists() for tag in arms())
    out=f.folder(b)
    t=f.start("insertion",10500)
    pc=torch.load(b/"layers.pt",weights_only=True,map_location="cuda")
    x,y,z=insert(pc,b,d,a,gen[-1])
    track=out/"placement.npz"
    if not track.exists():np.savez_compressed(track,x=x,y=y,z=z)
    with np.load(track) as cached:
        for key,value in dict(x=x,y=y,z=z).items():assert np.allclose(cached[key],value)
    f.report(t,out/"placement.json",scene=k,added=len(x),count=len(pc["xyz"]),sha=spec()["sha"])
    original=torch.load
    target=f.supervise
    def same(file,*args,**kw):
        if isinstance(file,Path) and file==b/"layers.pt":return {k:v.clone() for k,v in pc.items()}
        return original(file,*args,**kw)
    def supervise(which,*args):
        assert which.startswith("Dense")
        return target(which[5:],*args)
    with patch.object(torch,"load",same),patch.object(f,"supervise",supervise):
        f.run(n,True,["Dense"+t for t in arms()])
    for g in arms():
        fn=out/("Dense"+g)/"stats.json"
        info=json.loads(fn.read_text())
        assert info["count"]==442368+len(x)
        info.update(added=len(x),capacity_sha=spec()["sha"])
        fn.write_text(json.dumps(info,indent=2))

if __name__=="__main__":
    if sys.argv[1]=="lock":
        assert not (root/"data/evaluation/single15").exists()
        freeze(reports/"capacity_lock.json",json.dumps(spec(),indent=2)+"\n")
        print(spec())
    else:
        n=int(sys.argv[1])
        assert n in indices()
        fit(n)
