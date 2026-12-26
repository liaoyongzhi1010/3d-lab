"""Frozen pairwise evaluation, reuse previous reference metrics after checking inputs."""
from geo_dense import out,folders,variants
from geo_tta_metrics import refdir,read,cases,paths,p
from pathlib import Path
import csv,json,hashlib,shutil
import numpy as np,torch,lpips
from skimage.metrics import structural_similarity
variants=(*variants,'all24')
reports=out/"reports"
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def dump(name,rows):
    with (reports/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
@torch.no_grad()
def evaluate():
    reports.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    prior=p.root/"results/geo-tta-v1/reports"
    net=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).cpu().eval()
    def ten(img):return torch.tensor(img.copy()).permute(2,0,1).float()[None]/127.5-1
    rows=[]
    summary=[]
    timings=[]
    for c in cases:
        k,d,r=folders(c)
        held,end=cases[c][3:5]
        meta=json.loads((d/"gates/timing.json").read_text())
        info=json.loads((r/"seed.json").read_text())
        shutil.copyfile(r/"seed.json",reports/(c+"-seed.json"))
        for m in ("geo",)+variants:
            folder=d/"geo" if m=="geo" else r/m/"geo"
            stat=json.loads((folder/"stats.json").read_text())
            if m not in ("geo","all24"):
                check=json.loads((folder/"verified.json").read_text())
                assert check["matched_schedule"] and digest(folder/"final.pt")==check["sha256"]
                shutil.copyfile(folder/"verified.json",reports/(c+"-"+m+".json"))
            timings.append(dict(case=c,scene=k,model=m,seed=meta["seed"],valid_frames=24 if m=="all24" else sum(row["used"] for row in meta["areas"]),
                updates=stat["updates"],gaussians=stat["gaussians"],insert_s=round(info["seconds"],3) if "dense" in m else 0,
                fit_and_render_s=round(stat["seconds"],3),alloc_MiB=round(stat["peak_alloc_MiB"],3),reserved_MiB=stat["peak_reserved_MiB"]))
        for split,ids in [("source",[0]),("endpoint",[end]),("holdout",held)]:
            for i in ids:
                f=f"{i:02}.png"
                gt=read(d/"source.png" if i==0 else refdir(c)/f)
                masks=dict(full=np.ones(gt.shape[:2],bool))
                if i:
                    g=np.load(d/"gates"/f"{i:02}.npz")
                    masks.update({u:g[u] for u in ["visible","new","edge"]})
                    assert (g["geo"].sum()>0)==(split=="endpoint")
                models=["A","geo",*variants]+(["video"] if split=="endpoint" else [])
                for m in models:
                    im=read((r/m/"geo" if m in variants else d/m)/f)
                    assert gt.shape==im.shape==(320,512,3)
                    dist=net(ten(im),ten(gt))[0,0].numpy()
                    _,ss=structural_similarity(gt,im,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
                    for region,mask in masks.items():
                        diff=im[mask].astype(float)-gt[mask]
                        assert len(diff)>0
                        rows.append(dict(case=c,scene=k,split=split,frame=i,region=region,model=m,pixels=int(mask.sum()),
                            mae=round(float(np.abs(diff).mean()),6),psnr=round(float(10*np.log10(255**2/(diff**2).mean())),6),
                            ssim=round(float(ss[mask].mean()),6),spatial_lpips=round(float(dist[mask].mean()),6)))
        for region in ["visible","new","full","edge"]:
            for m in ["A","geo",*variants]:
                sub=[r for r in rows if r["case"]==c and r["split"]=="holdout" and r["region"]==region and r["model"]==m]
                assert [r["frame"] for r in sub]==held
                avg={s:round(float(np.mean([r[s] for r in sub])),6) for s in ["mae","psnr","ssim","spatial_lpips"]}
                summary.append(dict(case=c,scene=k,region=region,model=m,n_views=len(held),**avg))
    for row in csv.DictReader((prior/"holdout.csv").open()):
        if row["model"] not in ["A","geo"]:continue
        now=next(v for v in summary if all(row[k]==v[k] for k in ["model","case","region"]))
        assert all(abs(float(row[k])-now[k])<1e-5 for k in ["psnr","mae","ssim","spatial_lpips"])
    dump("per_view.csv",rows)
    dump("holdout.csv",summary)
    dump("cost.csv",timings)
    dump("source.csv",[r for r in rows if r["split"]=="source"])
    dump("endpoint.csv",[r for r in rows if r["split"]=="endpoint"])
    print("validated",len(rows),"rows",flush=True)
if __name__=="__main__":evaluate()
