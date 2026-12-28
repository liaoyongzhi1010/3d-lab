"""Check direct initialization with the frozen target, without high-frequency transfer."""
import sys,json,hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from single_key import spec, colours, rep, f
groups={"KTarget":"D"}
def info():
    return dict(sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),key=spec(),
        initials="D_target",targets=groups,comparison="no separate high-frequency transfer")
def fit(n,test):
    assert json.loads((rep/"target_lock.json").read_text())==info()
    k,b,d,a,gen,held=f.paths(n,test)
    folder=f.folder(b)
    assert (folder/"KHalf_60/stats.json").exists()
    with np.load(folder/"key.npz") as z:
        x,y,xyz,r=[z[key] for key in ["x","y","xyz","r"]]
    count=len(x)
    i=gen[-1]
    with np.load(folder/"maps"/f"{i:02}.npz") as maps:
        base=maps["base"]
        video=f.rgb(f.pcdir(b)/"video"/f"{i:02}.png")
        init=(base+.6*maps["nei"][...,None]*(video-base))[y,x]
    extra=dict(xyz=xyz,opacity=np.full((count,1),spec()["alpha"]),scaling=np.full((count,3),r),
               rotation=np.tile([1.,0,0,0],(count,1)),
               features_dc=((init-.5)/.28209479177387814)[:,None,:],features_rest=np.zeros((count,3,3)))
    load,supervise,report=torch.load,f.supervise,f.report
    def both(file,*args,**kw):
        pc=load(file,*args,**kw)
        if isinstance(file,Path) and file==b/"layers.pt":
            return {k:torch.cat([v,torch.as_tensor(extra[k],device=v.device,dtype=v.dtype)],dim=0) for k,v in pc.items()}
        return pc
    def swap(tag,*args):return supervise(groups[tag],*args)
    def log(t,path,**kw):
        kw.update(added=count,target_sha=info()["sha"])
        report(t,path,**kw)
    with patch.object(torch,"load",both),patch.object(f,"supervise",swap),patch.object(f,"report",log):
        f.run(n,test,[g+"_60" for g in groups])
    for g,orig in groups.items():
        assert (folder/(g+"_60")/"target.png").read_bytes()==(folder/(orig+"_60")/"target.png").read_bytes()
if __name__=="__main__":
    if sys.argv[1]=="lock":
        assert not (f.root/"data/evaluation/single15").exists()
        (rep/"target_lock.json").open("x").write(json.dumps(info(),indent=2)+"\n")
    elif sys.argv[1]=="score":
        from single_score import prepare_eval,ev,dump,load,summarize
        idx=list(map(int,(rep/"chosen.txt").read_text().split()))
        assert (rep/"held_key_deltas.csv").exists()
        targets=["A","B_60","D_60","KBase_60","KHalf_60","KTarget_60"]
        costs=prepare_eval(True,idx,targets[1:])
        dump(rep/"target_cost.csv",costs)
        ev.score("held_target",targets)
        refs=load(rep/"held_key_scenes.csv")
        for r in load(rep/"held_target_scenes.csv"):
            if r["group"]!="KTarget_60":assert r in refs
        summarize("held_target","KTarget_60")
    else:fit(int(sys.argv[2]),sys.argv[1]=="test")
