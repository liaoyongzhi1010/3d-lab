"""Evaluate only AFTER freezing masks. GT is never imported by score.py."""
import csv, json, os, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import rankdata, spearmanr

R=Path(os.environ["R"])
protocol=Path(__file__).with_name("protocol.json")
p=json.loads(protocol.read_text())
root=R/"results"/p["camera_trajectory"]/p["scene"]
out=root/"priqa-v1"
meta=json.loads((out/"score.json").read_text())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
assert meta["protocol"]==sha(protocol) and meta["frozen"]==sha(out/"frozen.npz")
z=np.load(out/"frozen.npz")
A,V,keep=z["A"],z["V"],z["keep"]
assert np.array_equal((V>=np.median(V)) & (V>A),keep)
assert np.array_equal(np.array(Image.open(out/"mask.png"))>0,keep)
def rgb(f):
    img=np.asarray(Image.open(f).convert("RGB"))
    assert img.shape==(320,512,3)
    return img
a,v=root/"A/70.png",root/"video/70.png"
assert sha(a)==meta["inputs"]["A"] and sha(v)==meta["inputs"]["V"]
a,v=rgb(a),rgb(v)
g=np.load(root/"gates/70.npz")
edge,seen=g["edge"],g["seen"]
regions=dict(all=np.ones_like(keep),visible=seen&~edge,new=~seen&~edge,boundary=edge)
for i,(x,y,r,b) in enumerate(p["boxes_xyxy_inclusive"]):
    box=np.zeros_like(keep)
    box[y:b+1,x:r+1]=True
    regions["box"+str(i+1)]=box
gtfile=R/"data/evaluation"/p["camera_trajectory"]/p["scene"]/"70.png"
gt=rgb(gtfile)
ea=np.abs(a.astype(int)-gt).sum(-1)/3
ev=np.abs(v.astype(int)-gt).sum(-1)/3
gain=ea-ev
def metrics():
    rows=[]
    for name,m in regions.items():
        for rule,mask in dict(all=regions["all"],keep=keep,matched=z["matched"],high=z["high"],better=z["better"],rejected=~keep).items():
            q=m&mask
            d=gain[q]
            avg=lambda u:float(np.mean(u)) if u.size else None
            row=dict(scene=p["scene"],frame=p["frame"],region=name,rule=rule,n=int(q.sum()),
                     coverage=q.sum()/m.sum(),mae_A=avg(ea[q]),mae_V=avg(ev[q]),
                     gain=avg(d),video_win=avg(d>0),tie=avg(d==0))
            rows.append(row)
    dump("regions.csv",rows)
    rows=[]
    for name,m in regions.items():
        n=m&(gain!=0)
        t=gain[n]>0
        u=t.sum()
        auc=(rankdata((V-A)[n])[t].sum()-u*(u+1)/2)/(u*(len(t)-u)) if 0<u<len(t) else None
        rho=lambda x,y:float(spearmanr(x[m],y[m]).statistic)
        rows.append(dict(scene=p["scene"],frame=p["frame"],region=name,rho_A=rho(A,-ea),
                        rho_V=rho(V,-ev),rho_delta=rho(V-A,gain),auc=auc))
    dump("rank.csv",rows)
    (out/"diagnostic.json").write_text(json.dumps(dict(gt=sha(gtfile),gates=sha(root/"gates/70.npz"),
                      frozen=meta["frozen"],same_camera=True),indent=2))
def dump(filename,rows):
    with (out/filename).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})
if __name__=="__main__":
    metrics()
