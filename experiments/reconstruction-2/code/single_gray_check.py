"""Development-only sensitivity of flow scores and targets to grayscale conversion."""
import numpy as np
import cv2
from unittest.mock import patch
from single_fit import DEV, paths, rgb, folder, pcdir, root, temporal
from region500_metrics import dump,cuts
def main():
    rows=[]
    for n in DEV:
        k,b,d,a,gen,held=paths(n,False)
        out=folder(b)
        frames={i:rgb(pcdir(b)/"video"/f"{i:02}.png") for i in gen[1:]}
        for j,i in enumerate(gen[1:],1):
            def flow():
                return np.mean([temporal(frames[i],frames[gen[l]]) for l in (j-1,j+1) if 0<l<len(gen)],axis=0)
            v=frames[i]
            with np.load(out/"maps"/f"{i:02}.npz") as saved:
                base=saved["base"]
                color=np.exp(-(cv2.GaussianBlur(abs(base-v).mean(2),(0,0),6)/.22)**2)
                fixed=saved["nei"]
                assert np.allclose(flow()*color,fixed,atol=1e-5)
                with patch.object(cv2,"COLOR_BGR2GRAY",cv2.COLOR_RGB2GRAY):
                    correct=flow()*color
            new=np.load(d/f"{i:02}.npz")["new"]
            if not new.any():continue
            diff=abs(correct[new]-fixed[new])
            rgb_delta=.60*diff*abs(v[new]-base[new]).mean(1)
            rows.append(dict(scene=k,frame=i,pixels=len(diff),confidence_abs_sum=float(diff.sum()),
                             target_abs_sum=float(rgb_delta.sum()),max_rgb=float(rgb_delta.max())))
    scenes=[]
    for key,rs in cuts(rows,["scene"]):
        total=sum(r["pixels"] for r in rs)
        scenes.append(dict(**key,frames=len(rs),pixels=total,score_mae=sum(r["confidence_abs_sum"] for r in rs)/total,
            target_mae=sum(r["target_abs_sum"] for r in rs)/total,max_rgb=max(r["max_rgb"] for r in rs)))
    rep=root/"results/single15/reports"
    dump(rep/"gray_views.csv",rows)
    dump(rep/"gray_scenes.csv",scenes)
    print(len(scenes),len(rows),np.mean([r["score_mae"] for r in scenes]),np.mean([r["target_mae"] for r in scenes]),
          max(r["max_rgb"] for r in scenes))
if __name__=="__main__":main()
