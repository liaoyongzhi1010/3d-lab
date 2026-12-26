"""Only run after both scene fits have been frozen. Evaluation photos never feed the optimizer."""
from geo_tta import cases,paths,p,out,digest
import csv,json,numpy as np,torch,lpips
from PIL import Image
from skimage.metrics import structural_similarity
reports=out/"reports"
def read(f):return np.asarray(Image.open(f).convert("RGB"))
def refdir(c):
    k,b,v,d=paths(c)
    return p.data/"evaluation"/b.parent.name/k if c=="open" else p.data/"evaluation"/k
def refs():
    for c in cases:
        k,b,v,d=paths(c)
        assert digest(d/"geo/final.pt")==json.loads((d/"geo/check.json").read_text())["final_sha256"]
    k,b,v,d=paths("open")
    a=np.load(d/"poses.npz")
    e=next(e for e in torch.load(p.data/"test2.torch",map_location="cpu",weights_only=True) if e["key"]==k)
    assert np.array_equal(np.array(p.frame(e,0)),read(b/"source.png"))
    for i in a["holdout"]:
        assert i not in a["trajectory"] and e["timestamps"][i].item()==a["timestamps"][i]
        img=p.frame(e,i)
        f=refdir("open")/f"{i:02}.png"
        if not f.exists():img.save(f)
        else:assert np.array_equal(read(f),np.asarray(img))
def dump(name,rows):
    with (reports/name).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
@torch.no_grad()
def evaluate():
    reports.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    refs()
    net=lpips.LPIPS(net="alex",version="0.1",spatial=True,verbose=False).cpu().eval()
    def ten(img):return torch.tensor(img.copy()).permute(2,0,1).float()[None]/127.5-1
    rows=[]
    summary=[]
    timings=[]
    for c in cases:
        k,b,v,d=paths(c)
        held,end=cases[c][3:5]
        a=np.load(d/"poses.npz")
        meta=json.loads((d/"gates/timing.json").read_text())
        stat=json.loads((d/"geo/stats.json").read_text())
        timings.append(dict(case=c,scene=k,video=v.parent.name,seed=meta["seed"],valid_frames=sum(row["used"] for row in meta["areas"]),
                updates=stat["updates"],gaussians=stat["gaussians"],mask_s=round(meta["seconds"],3),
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
                models=["A","source_only","geo"] if split!="endpoint" else ["A","video","source_only","geo"]
                for m in models:
                    im=read(d/m/f)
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
            for m in ["A","source_only","geo"]:
                sub=[r for r in rows if r["case"]==c and r["split"]=="holdout" and r["region"]==region and r["model"]==m]
                assert [r["frame"] for r in sub]==held
                avg={s:round(float(np.mean([r[s] for r in sub])),6) for s in ["mae","psnr","ssim","spatial_lpips"]}
                summary.append(dict(case=c,scene=k,region=region,model=m,n_views=len(held),**avg))
        assert all(not (d/"video"/f"{i:02}.png").exists() for i in held)
    dump("per_view.csv",rows)
    dump("holdout.csv",summary)
    dump("cost.csv",timings)
    dump("source.csv",[r for r in rows if r["split"]=="source"])
    dump("endpoint.csv",[r for r in rows if r["split"]=="endpoint"])
if __name__=="__main__":evaluate()
