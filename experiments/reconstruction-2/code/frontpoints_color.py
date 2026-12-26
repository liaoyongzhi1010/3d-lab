"""Exploratory color-only control. Estimate RGB offsets without reading target photos."""
from pathlib import Path
import sys,json,csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from frontpoints import cases,p
from frontpoints_dev import pool,version
from gate import read,project
out=p.root/"results/frontpoints-validation"
tracks=dict(cases,open=(version,pool[1][0]))
def files(case):
    ver,k=tracks[case]
    b=p.root/"results"/ver/k
    d=p.root/"results"/(ver+"-frontpoints-v1")/k
    assert (d/"video/complete.json").exists()
    a=np.load(b/"poses.npz")
    i=int(a["trajectory"][-1])
    rgb=f"{i:02}.png"
    assert i not in a["holdout"]
    return b,d,a,i,rgb
def estimate(case):
    b,d,a,i,rgb=files(case)
    warp,s,e=project(read(b/"source.png"),np.load(b/"depth_layers.npy")[0],a["K"][0],a["K"][i],a["T"][i])
    anchor=warp[:,:,::-1]*255
    masks=dict(new=(~s)&(~e),visible=s&(~e))
    assert masks["visible"].sum()>100
    cols={}
    for key,folder in [("original",b),("points",d)]:
        img=np.array(Image.open(folder/"video"/rgb).convert("RGB"))
        shift=np.median((anchor-img)[masks["visible"]],axis=0)
        corrected=np.rint(img+shift).clip(0,255).astype("uint8")
        cols[key]=img
        cols[key+"_corrected"]=corrected
        cols[key+"_offset"]=shift
    path=out/"color"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path/(case+".npz"),**masks,**cols)
    print(case,cols["points_offset"],flush=True)

def evaluate():
    rows=[]
    for case,(ver,k) in tracks.items():
        z=np.load(out/"color"/(case+".npz"))
        b,d,a,i,rgb=files(case)
        ref=p.root/"data/evaluation"
        if case in ["open","hard"]:ref=ref/ver
        gt=np.array(Image.open(ref/k/rgb).convert("RGB")).astype(float)
        for key in ["original","points"]:
            for area in ["new","visible"]:
                m=z[area]
                def mae(variant):return round(float(np.abs(z[variant][m]-gt[m]).mean()),4)
                rows.append([case,i,key,area,*np.round(z[key+"_offset"],3),mae(key),mae(key+"_corrected")])
    with (out/"color.csv").open("w") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["case","frame","method","region","add_R","add_G","add_B","before","after"])
        w.writerows(rows)
if __name__=="__main__":
    if sys.argv[1]=="evaluate":evaluate()
    else:
        for name in sys.argv[1:]:estimate(name)
