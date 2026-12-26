"""Validation trajectory only. No held-out RGB or model selection."""
from gate import *
from prepare import data
import csv
def compare(base,out):
    rows=[]
    for k,*_ in cfg["validation"]:
        d=base/k
        a=np.load(d/"video/cameras.npz")
        src=read(d/"source.png")
        z=np.load(d/"depth_layers.npy")[0]
        for n,i in enumerate(gen[1:],1):
            K,T=a["K"][n],a["T"][n]
            angle=np.degrees(np.arccos(np.clip((np.trace(T[:3,:3])-1)*.5,-1,1)))
            _,seen,edge=project(src,z,a["K"][0],K,T)
            gt=read(data/"evaluation"/k/f"{i:02}.png")
            init=read(d/"A"/f"{i:02}.png")
            vid=read(d/"video"/f"{i:02}.png")
            for name,mask in [("visible",seen),("uncovered",~seen),("uncovered_interior",~seen & ~edge)]:
                if mask.sum()==0:continue
                mae=lambda x:np.abs(x-gt)[mask].mean()
                rows.append(dict(scene=k,frame=i,rotation_deg=angle,translation_over_median_z=np.linalg.norm(T[:3,3])/np.median(z),area=name,fraction=mask.mean(),flash_mae=mae(init),video_mae=mae(vid)))
    with open(out,"w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)
    for k,*_ in cfg["validation"]:
        for view in ("visible","uncovered","uncovered_interior"):
            for window in (gen[1:],gen[-8:],gen[-1:]):
                rr=[r for r in rows if r["scene"]==k and r["frame"] in window and r["area"]==view]
                if rr:print(k,view,len(rr),np.round([np.mean([r[s] for r in rr]) for s in ["fraction","flash_mae","video_mae"]],5),"rot",round(rr[-1]["rotation_deg"],2),"t/z",round(rr[-1]["translation_over_median_z"],3))
if __name__=="__main__":compare(Path(sys.argv[1]),sys.argv[2])
