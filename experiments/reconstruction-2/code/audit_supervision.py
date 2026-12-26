"""Validation diagnostics only. Never use target pixels to build a score, mask or loss."""
from gate import project, temporal, error, read, gen, cfg, root
from pathlib import Path
import sys, csv, numpy as np

def weights(x, fraction):
    flat = x.ravel()
    n = int(round(flat.size*fraction))
    v = np.partition(flat, flat.size-n)[flat.size-n]
    above, ties = x>v, x==v
    return above.astype(float) + ties*((n-above.sum())/ties.sum())

def metrics(w, ea, ev):
    avg=lambda y:np.sum(w*y)/w.sum()
    return [avg(ea),avg(ev),avg(ea-ev),avg(ev<ea),avg(ev>ea)]

def audit(base,out):
    rows=[]
    for key,*_ in cfg["validation"]:
        d=base/key
        cams=np.load(d/"poses.npz")
        assert cams["trajectory"].tolist()==gen and not set(gen)&set(cams["holdout"])
        z=np.load(d/"depth_layers.npy")[0]
        src=read(d/"source.png")
        v={i:read(d/"video"/f"{i:02}.png") for i in gen[1:]}
        init={i:read(d/"A"/f"{i:02}.png") for i in gen[1:]}
        for j,i in enumerate(gen[1:],1):
            name=f"{i:02}.png"
            a=init[i]
            y=v[i]
            warp,seen,edge=project(src,z,cams["K"][0],cams["K"][i],cams["T"][i])
            flow=np.mean([temporal(y,v[gen[n]]) for n in [j-1,j+1] if 0<n<len(gen)],axis=0)
            flow_a=np.mean([temporal(a,init[gen[n]]) for n in [j-1,j+1] if 0<n<len(gen)],axis=0)
            phase=np.where(edge,.2,1.)
            scores={"all":np.ones(seen.shape),"temporal":flow,"relative_flow":flow-flow_a,
                    "disagreement":error(a,y),
                    "existing_D":phase*np.where(seen,np.exp(-error(warp,y)/.08),.6*flow)}
            # Evaluation starts below. Use the real RGB at generated cameras only on validation.
            gt=read(root/"data/evaluation"/key/name)
            def mae(x):
                return np.abs(np.rint(x*255)-np.rint(gt*255)).mean(2,dtype=float)
            ea,ev=mae(a),mae(y)
            for region,mask in [("all",np.ones_like(seen)),("visible",seen & ~edge),("new",~seen & ~edge)]:
                if mask.sum()<100:continue
                for method,s in scores.items():
                    for rate in ([1] if method=="all" else [.1,.2,.5]):
                        w=weights(s[mask],rate)
                        label=method if rate in [1,.2] else method+"_"+str(int(rate*100))
                        rows.append([key,i,region,label,int(mask.sum()),int(round(w.sum())),*metrics(w,ea[mask],ev[mask])])
        print(key,"done",flush=True)
    with (out/"validation.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["scene","frame","area","ranking","available","effective_selected","flash_MAE","video_MAE","gain","video_better","flash_better"])
        w.writerows(rows)
    with (out/"averages.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["area","ranking","scene","n_views","flash_MAE","video_MAE","gain","video_better","flash_better"])
        for area in ["all","visible","new"]:
            for method in dict.fromkeys(r[3] for r in rows):
                means=[]
                for scene,*_ in cfg["validation"]:
                    vals=[r[6:] for r in rows if r[0]==scene and r[2:4]==[area,method]]
                    if not vals:continue
                    means.append(np.mean(vals,0))
                    w.writerow([area,method,scene,len(vals),*means[-1]])
                w.writerow([area,method,"macro","",*np.mean(means,0)])
if __name__=="__main__":audit(*map(Path,sys.argv[1:]))
