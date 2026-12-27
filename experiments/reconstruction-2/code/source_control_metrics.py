"""Separate off-line evaluation, the validation subcommand uses only validation trajectory references."""
import sys,csv,json,os
import torch, lpips
import numpy as np
from skimage.metrics import structural_similarity
from region500_metrics import cuts, dump, read, avg, tensor, load
from region500 import ROOT
from geo_tta import p,digest
from pathlib import Path
OUT=p.root/"results/source-control-v1"
REPORTS=OUT/"reports"
MET=["psnr","ssim","lpips"]


@torch.no_grad()
def evaluate(split,groups):
    torch.set_num_threads(3)
    net=lpips.LPIPS(net="alex",version="0.1",verbose=False).eval()
    spatial=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).eval()
    rows,cost=[],[]
    dest=REPORTS/split
    dest.mkdir(parents=True,exist_ok=True)
    for k,*_ in p.cfg[split]:
        base=p.root/"results"/p.cfg["version"]/k
        dirs={"A":base/"A",**{g:OUT/k/g for g in groups}}
        if split=="test":
            dirs.update(B=base/"B",D=base/"D")
        cfg=load(base/"B/trace.csv")
        for g in groups:
            s=json.loads((dirs[g]/"stats.json").read_text())
            assert s["final"]==digest(dirs[g]/"layers.pt") and s["initial"]==digest(base/"layers.pt")
            assert [x["frame"] for x in cfg]==[x["frame"] for x in load(dirs[g]/"trace.csv")]
            cost.append(s)
        views=p.gen[1:] if split=="validation" else [0]+p.held
        for i in views:
            name=f"{i:02}.png"
            gt=read(p.data/"evaluation"/k/name if i else base/"source.png")
            masks={"full":np.ones(gt.shape[:2],bool)}
            if i and split=="test":
                a=np.load(ROOT/k/f"{i:02}.npz")
                masks.update(visible=a["seen"]&~a["edge"],new=~a["seen"]&~a["edge"],edge=a["edge"])
            for g,d in dirs.items():
                im=read(d/name)
                x,y=tensor(im),tensor(gt)
                lp=net(x,y).item()
                mp=spatial(x,y)[0,0].numpy() if len(masks)>1 else None
                s,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,
                                   sigma=1.5,use_sample_covariance=False,full=True)
                for region,mask in masks.items():
                    if not mask.any():continue
                    rows.append(dict(scene=k,frame=i,view="source" if not i else ("held" if split=="test" else "trajectory"),
                         region=region,group=g,pixels=int(mask.sum()),
                         psnr=float(10*np.log10(255**2/((im[mask].astype(float)-gt[mask])**2).mean())),
                         ssim=float(s if region=="full" else ss[mask].mean()),lpips=lp if region=="full" else float(mp[mask].mean())))
        print(k,"verified",flush=True)
    means=[dict(**key,views=len(rs),**avg(rs)) for key,rs in cuts(rows,["scene","view","region","group"])]
    macro=[dict(**key,scenes=len(rs),frames=sum(x["views"] for x in rs),**avg(rs)) for key,rs in cuts(means,["view","region","group"])]
    dump(dest/"macro.csv",macro)
    dump(dest/"scenes.csv",means)
    dump(dest/"views.csv",rows)
    dump(dest/"cost.csv",cost)
    if split=="test":
        pairing=[]
        rng=np.random.default_rng(123)
        for key,rs in cuts(means,["view","region"]):
            d={(r["scene"],r["group"]):r for r in rs}
            for g in groups:
                for ref in ["A","S","T","B","D"]:
                    if ref==g: continue
                    cases=[k for k,*_ in p.cfg["test"] if (k,g) in d and (k,ref) in d]
                    if not cases:continue
                    idx=rng.integers(len(cases),size=(10000,len(cases)))
                    for f in MET:
                        diff=np.array([d[c,g][f]-d[c,ref][f] for c in cases])
                        lo,hi=np.quantile(diff[idx].mean(1),[.025,.975])
                        pairing.append(dict(**key,pair=g+"-"+ref,metric=f,n=len(diff),delta=float(diff.mean()),
                           low=float(lo),high=float(hi),wins=int(np.sum(diff<0 if f=="lpips" else diff>0))))
        dump(dest/"paired.csv",pairing)


if __name__=="__main__":
    evaluate(sys.argv[1],sys.argv[2:])
