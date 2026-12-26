"""All fixed test scenes in roster order. Choose a box from A's error only, offline."""
import sys,json,csv
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import cv2, numpy as np
cfg=json.loads((Path(__file__).resolve().parents[1]/"configs/pilot.json").read_text())
def font(n):return ImageFont.truetype("/System/Library/Fonts/STHeiti Medium.ttc",n)
def draw_panel(base,n):
    page=Image.new("RGB",(1880,1164),"#f2f5f7")
    dr=ImageDraw.Draw(page)
    def title(x,y,s,f=19):dr.text((x,y),s,font=font(f),fill="#132e44")
    title(16,14,f"真实留出 26   /   测试场景 {n+1:02d}–{n+4:02d}    ·    红框为 A 组局部平均绝对误差最高的 96×96 窗口",23)
    for c,label in enumerate(["同机位实拍","A   Flash3D","B   整帧等权","C   固定分区","D   可信度门控"]):
        title(16+c*372,65,label)
    for r,(k,*_) in enumerate(cfg["test"][n:n+4]):
        images=[Image.open(base/k/g/"26.png").convert("RGB") for g in ["","A","B","C","D"]]
        err=np.abs(np.float32(images[0])-np.float32(images[1])).mean(2)
        q=cv2.boxFilter(err,-1,(96,96))[48:-47,48:-47]
        y,x=map(int,np.unravel_index(q.argmax(),q.shape))
        metrics={m["group"]:float(m["LPIPS"]) for m in csv.DictReader((base/k/"views.csv").open()) if m["index"]=="26"}
        for c,im in enumerate(images):
            ImageDraw.Draw(im).rectangle((x,y,x+95,y+95),outline="#fc1d37",width=4)
            xx=16+c*372;yy=98+r*265
            page.paste(im.resize((360,225),Image.Resampling.LANCZOS),(xx,yy))
            title(xx,yy+230,k if c==0 else f"LPIPS   {metrics[' ABCD'[c]]:.4f}",16)
    page.save(base/f"test_{n+1:02d}_{n+4:02d}.jpg",quality=94,subsampling=0)
if __name__=="__main__":draw_panel(Path(sys.argv[1]),int(sys.argv[2]))
