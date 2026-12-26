"""Offline paired metrics on fixed front-depth masks. No change to model or camera."""
import csv,sys
from pathlib import Path
import numpy as np
from PIL import Image
from gate import project,read

def measure(base,soft,output,fit=None):
    a=np.load(base/"poses.npz")
    src=read(base/"source.png")
    z=np.load(base.parent/"21e794f71e31becb"/"depth_layers.npy")[0]
    rows=[]
    def pixels(path):
        return np.float64(Image.open(path).convert("RGB"))
    for i in [int(a["trajectory"][-1])]+a["holdout"].tolist():
        _,seen,edge=project(src,z,a["K"][0],a["K"][i],a["T"][i])
        fn=f"{i:02}.png"
        target=pixels(base/"GT"/fn)
        groups={"Flash3D":base/"A","unmasked_fit":base/"local"}
        if i==a["trajectory"][-1]:
            m=np.load(base/"gates"/f"{i:02}.npz")
            assert np.array_equal(m["seen"],seen) and np.array_equal(m["edge"],edge)
            groups["soft50_video"]=soft/"video"
        if fit is not None:
            groups["soft50_fit"]=fit/"local"
        kind="held" if i in a["holdout"] else "endpoint"
        for region,mask in [("visible",seen & ~edge),("new",~seen & ~edge)]:
            for group,path in groups.items():
                err=np.abs(pixels(path/fn)-target)[mask]
                mae=err.mean()
                psnr=-10*np.log10(np.mean((err/255)**2))
                rows.append([kind,i,region,group,int(mask.sum()),mae,psnr])
    for region in ["visible","new"]:
        for group in ["Flash3D","unmasked_fit","soft50_fit"]:
            subset=[r[5:] for r in rows if r[0]=="held" and r[2:4]==[region,group]]
            if subset:
                assert len(subset)==len(a["holdout"])
                rows.append(["held_mean","",region,group,"",*np.mean(subset,axis=0)])
    with output.open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["view","frame","region","method","pixels","MAE255","PSNR"])
        w.writerows(rows)
if __name__=="__main__":
    measure(*(Path(x) for x in sys.argv[1:]))
