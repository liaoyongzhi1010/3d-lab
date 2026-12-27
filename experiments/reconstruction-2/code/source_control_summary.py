"""No new fitting. Pair the same requested views and include all scenes at each frame index."""
from region500_metrics import load, dump, avg, cuts, TEST, p
from region500_panels import canvas, image, RED, TEAL
from PIL import Image, ImageDraw
import numpy as np
import json

OUT=p.root/"results/source-control-v1"
reports=OUT/"reports/test"
previous=p.root/"results/region500-v1/reports/test"


def summarize():
    rows=load(reports/"views.csv")
    ref=load(previous/"views.csv")
    valid={(r["scene"],r["frame"],r["region"],r["group"]):r for r in ref}
    for r in rows:
        if r["group"] not in ("A","B","D"):
            continue
        old=valid[r["scene"],r["frame"],r["region"],r["group"]+("120" if r["group"]!="A" else "")]
        assert max(abs(float(r[s])-float(old[s])) for s in ("psnr","ssim","lpips")) < 2e-6
    x=[dict(frame=r["frame"],group=r["group"],psnr=r["psnr"],ssim=r["ssim"],lpips=r["lpips"])
       for r in rows+[z for z in ref if z["group"] in ["P500","V500","B500","P120"]] if r["view"]=="held" and r["region"]=="full"]
    groups=[]
    for key,part in cuts(x,["frame","group"]):
        assert len(part)==12
        groups.append(dict(**key,n=len(part),**avg(part)))
    dump(reports/"frame_offset.csv",groups)
    cost=[]
    for key,part in cuts(load(reports/"cost.csv"),["group"]):
        cost.append(dict(**key,n=len(part),seconds=np.mean([float(x["seconds"]) for x in part]),
                      peak=max(float(x["peak_MiB"]) for x in part)))
    dump(reports/"timing.csv",cost)


def panels():
    page,draw,text=canvas(1728,991)
    text(16,18,"真实留出视角    第 26 帧",29)
    text(950,22,"120 步    首帧与初始渲染对照均不使用视频像素",22)
    for col,s in enumerate(["Flash3D","仅首帧","保留初始渲染","视频块均值","限制视频残差","同机位实拍"]):
        text(16+col*284,73,s,23)
    for row,c in enumerate(TEST[7:9]):
        b=p.root/"results"/p.cfg["version"]/c
        dirs=[b/"A",OUT/c/"S",OUT/c/"T",OUT/c/"L",OUT/c/"R",p.data/"evaluation"/c]
        a=np.load(p.root/"results/region500-v1"/c/"26.npz")
        mask=~a["seen"]&~a["edge"]
        top,left=max(((y,x) for y in range(0,201,10) for x in range(0,353,8)),
                     key=lambda t:mask[t[0]:t[0]+120,t[1]:t[1]+160].sum())
        y=115+row*434
        text(16,y,f"测试序号 0{row+8}    {c}",21,TEAL)
        for j,folder in enumerate(dirs):
            im=image(folder/"26.png")
            x=16+284*j
            crop=im.crop((left,top,left+160,top+120)).resize((272,204),Image.Resampling.BICUBIC)
            ImageDraw.Draw(im).rectangle((left,top,left+159,top+119),outline=RED,width=4)
            page.paste(im.resize((272,170),Image.Resampling.LANCZOS),(x,y+33))
            page.paste(crop,(x,y+212))
            draw.rectangle((x,y+212,x+271,y+415),outline=RED,width=2)
    page.save(reports/"control.jpg",quality=92,subsampling=0)


if __name__=="__main__":
    summarize()
    panels()
