"""Summarize matched, complete scenes only. Refuse to silently drop any requested scene."""
import sys,json,csv
from pathlib import Path
from collections import defaultdict
from statistics import mean

methods=["A","B","C","D","fixed_source","fixed_neighbor"]
names=["PSNR","SSIM","LPIPS"]
cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/pilot.json").read_text())
def load(p):
    with p.open() as f:return list(csv.DictReader(f))
def dump(p,rows):
    with p.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def stats(p):
    return json.loads(p.read_text())
def summarize(src,out,split):
    out.mkdir(exist_ok=True,parents=True)
    keys=[r[0] for r in cfg[split]]
    if split=="validation" and out.name=="hall":keys=keys[:1]
    values={};views=[];costs=[];cal=[]
    for k in keys:
        p=src/k
        rows=load(p/"views.csv")
        assert len(rows)==len(methods)*(1+len(cfg["holdout"]))
        views.extend(rows)
        init=stats(p/"A.json")
        video=stats(p/"video/complete.json")
        gate=stats(p/"gates/timing.json")
        for g in methods:
            for part in ("source","holdout"):
                cur=[r for r in rows if r["group"]==g and r["view"]==part]
                assert sorted(int(r["index"]) for r in cur)==([0] if part=="source" else cfg["holdout"])
                values[k,g,part]={m:mean(float(r[m]) for r in cur) for m in names}
            opt=stats(p/g/"stats.json") if g!="A" else {}
            # Actual shared preprocessing cost is counted for every optimized group.
            vt=video["seconds"] if g!="A" else 0
            gt=gate["seconds"] if g!="A" else 0
            costs.append(dict(scene=k,group=g,init_s=init["seconds"],init_MiB=init["peak_alloc_MiB"],
                          video_s=vt,video_MiB=video["peak_alloc_MiB"] if vt else 0,
                          maps_s=gt,maps_MiB=0,optim_s=opt.get("seconds",0),optim_MiB=opt.get("peak_alloc_MiB",0),
                          total_s=init["seconds"]+vt+gt+opt.get("seconds",0),
                          steps=opt.get("updates",0),n=init["gaussians"],scale=init["scale"]))
        if split=="validation":
            c=load(p/"calibration.csv")
            for region in ["seen","new"]:
                for area in ["all","interior"]:
                    part=[row for row in c if row["region"]==region and row["area"]==area]
                    lo,hi=[[float(row["mae"]) for row in part if row["bin"]==b] for b in ("low","high")]
                    assert len(lo)==len(hi)
                    cal.append(dict(scene=k,region=region,area=area,frames=len(lo),
                                    low_mae=mean(lo) if lo else "", high_mae=mean(hi) if hi else ""))
    dump(out/"views.csv",views)
    dump(out/"scenes.csv",[dict(scene=k,group=g,view=t,**v) for (k,g,t),v in values.items()])
    dump(out/"cost.csv",costs)
    if cal:dump(out/"reliability.csv",cal)
    delta=[]
    for g in ("A","B","C","fixed_source","fixed_neighbor"):
        for t in ("source","holdout"):
            for k in keys:
                delta.append(dict(scene=k,contrast="D-"+g,view=t,**{m:values[k,"D",t][m]-values[k,g,t][m] for m in names}))
    dump(out/"paired.csv",delta)
    avg=[dict(n=len(keys),group=g,view=t,**{m:mean(values[k,g,t][m] for k in keys) for m in names}) for g in methods for t in ("source","holdout")]
    dump(out/"means.csv",avg)
    for row in avg:
        if row["view"]=="holdout":print(row)
if __name__=="__main__":summarize(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
