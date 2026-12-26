"""Compare generated RGB with the initial prediction offline, using validation trajectory GT only."""
from gate import *
from prepare import scenes,data
import csv

def compare(d,out):
    k=d.name
    assert scenes[k][0]=="validation"
    source=read(d/"source.png")
    depth=np.load(d/"depth_layers.npy")[0]
    a=np.load(d/"video/cameras.npz")
    frames=[source]+[read(d/"video"/f"{i:02}.png") for i in gen[1:]]
    rows=[]
    for n,i in enumerate(gen[1:],1):
        y=frames[n]
        ref,seen,edge=project(source,depth,a["K"][0],a["K"][n],a["T"][n])
        obs=np.exp(-error(ref,y)/.08)
        new=.6*np.mean([temporal(y,frames[m]) for m in (n-1,n+1) if 1<=m<len(gen)],0)
        w=np.where(edge,.2,1.)*np.where(seen,obs,new)
        gt=read(data/"evaluation"/k/f"{i:02}.png")
        e0=np.abs(gt-read(d/"A"/f"{i:02}.png")).mean(2)
        ev=np.abs(gt-y).mean(2)
        for r,mask in [("seen",seen),("new",~seen)]:
            q=w[mask]
            if len(q)<100:continue
            lo,hi=np.quantile(q,[.2,.8])
            if hi<=lo:continue
            for label,m in [("low",mask&(w<=lo)),("high",mask&(w>=hi))]:
                rows.append([k,i,r,label,m.sum(),e0[m].mean(),ev[m].mean(),(e0[m]-ev[m]).mean(),(ev[m]<e0[m]).mean(),w[m].sum()/w.sum()])
    with out.open("w") as f:
        c=csv.writer(f,lineterminator="\n")
        c.writerow(["scene","index","area","bin","n","init_mae","video_mae","gain","better_fraction","weight_share"])
        c.writerows(rows)
    for a in ["seen","new"]:
        for b in ["low","high"]:
            u=[r[5:] for r in rows if r[2:4]==[a,b]]
            if u:print(k,a,b,len(u),np.mean(u,axis=0))
if __name__=="__main__":compare(Path(sys.argv[1]),Path(sys.argv[2]))
